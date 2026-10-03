"""Autoregressive A2 experiment runner; model, cache and output IO outside timing."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import time

from .common import dump_json, environment_metadata, seed_everything
from .runtime import configure_cache_reads, load_frozen, load_model, sample_to_graph
from .timing import RequestTimer


def quant_stats(model):
    base = model.model.icae.get_base_model().model
    kv = getattr(base, "quant_kv_attention_stats", {})
    gemm = getattr(getattr(model, "scheme_b_int_gemm_quantizer", None), "stats", {})
    return {"fallback": int(kv.get("fallback_count", 0)) + int(kv.get("fallback_count_pv", 0)) + int(gemm.get("fallback_count", 0)),
            "int_gemm_calls": int(gemm.get("int_gemm_call_count", 0)),
            "quant_kv_calls": int(kv.get("quant_kv_attention_call_count", 0))}


def run(cfg, *, backend, precision, execution="native", limit=0, lengths=None,
        max_new_tokens=None, warmup=2, repeats=3, output_dir=None, cache_storage="disk"):
    from .backends import backend_options
    # Fail invalid backends before assets, CUDA initialization or any output write.
    backend_options(backend, precision, execution, cfg.get("kv_policy", "target_1hop"))
    controlled = lengths is not None
    lengths = list(lengths) if controlled else [cfg.get("max_new_tokens", 128) if max_new_tokens is None else max_new_tokens]
    if not lengths or any(isinstance(n, bool) or n < 1 for n in lengths) or len(set(lengths)) != len(lengths):
        raise ValueError("Each output length must be unique and positive")
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be positive, warmup nonnegative")
    samples, frozen_metadata, manifest_hash = load_frozen(cfg, limit)
    out = Path(output_dir or Path(cfg["output_dir"]) / f'{backend}_{precision}_{"scan" if controlled else "natural"}_{time.time_ns()}')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite previous results: {out}")
    seed_everything(cfg.get("seed", 42))
    model, assets = load_model(cfg, backend, precision, execution)
    import torch
    from .reporting import evaluate_text_prediction, write_reports
    cache = configure_cache_reads(model, samples, cache_storage)
    out.mkdir(parents=True, exist_ok=True)
    run_metadata = {"config": cfg, "backend": backend, "precision": precision, "execution": execution,
        "model_identity": assets, "frozen_data": frozen_metadata, "manifest_hash": manifest_hash,
        "samples_in_run": [s["sample_id"] for s in samples], "cache": cache,
        "warmup": {"requests": warmup, "policy": "first frozen request, independently for each length; excluded from results"},
        "repeats": repeats, "seed": cfg.get("seed", 42), "environment": environment_metadata(),
        "timing_boundary": "start before in-memory graph reconstruction/H2D; end after generated IDs and text are available + CUDA sync; excludes model/dataset file IO, offline states, DRAM preload, warmup, metrics/PPL and result writes",
        "quantization_scope": "suffix Transformer only; decoder and GNN BF16; M4KV2 refers to persistent encoder memory/text KV, never decoder autoregressive KV",
        "performance_interpretation": "software fake quantization GPU wall time is a quality-reproduction cost, not native INT8 or PIM performance" if execution == "software" else "measured GPU execution; partial INT8 kernels only where supported",
        "simulator_status": "unavailable until explicit result import", "complete": False}
    dump_json(out / "run_metadata.json", run_metadata)
    rows = []
    tokenizer = model.get_tokenizer()
    identity_fields = {"run_id": str(out.resolve()), "checkpoint": str(cfg["checkpoint"]), "checkpoint_sha256": assets["checkpoint_sha256"],
        "model_sha256": assets["model_sha256"], "tokenizer": str(cfg["model_dir"]),
        "tokenizer_fingerprint": assets["tokenizer_identity"]["sha256"], "manifest_hash": manifest_hash,
        "precision": precision, "backend": backend, "batch": 1, "source": "measured", "seed": cfg.get("seed", 42),
        "precision_execution": "software_fake_quant_bf16_kernels" if execution == "software" else ("native_bf16" if precision == "BF16-Full" else "native_suffix_int8_with_bf16_decoder_gnn"),
        "kv_policy": cfg.get("kv_policy", "target_1hop") if precision == "M4KV2" else "all",
        "cache_storage": cache["storage"], "git_commit": run_metadata["environment"]["git_commit"],
        "warmup": warmup, "repeats": repeats}
    try:
        with torch.inference_mode(), (out / "requests.partial.jsonl").open("w") as partial:
            for length in lengths:
                for _ in range(warmup):
                    with redirect_stdout(io.StringIO()):
                        model.generate(sample_to_graph(samples[0], "cuda"), max_length=length,
                                       return_details=True, force_length=controlled)
                torch.cuda.synchronize()
                for rep in range(repeats):
                    for sample in samples:
                        before = quant_stats(model)
                        timer = RequestTimer(model)
                        log_buffer = io.StringIO()
                        try:
                            with redirect_stdout(log_buffer):
                                timer.start()
                                graph = sample_to_graph(sample, "cuda")
                                generated = model.generate(graph, max_length=length,
                                    return_details=True, force_length=controlled, timing=timer)
                                timing = timer.finish()
                        except Exception:
                            timer.abort()
                            raise
                        after = quant_stats(model)
                        if after["fallback"] != before["fallback"]:
                            raise RuntimeError("Quantization fallback occurred; result refused")
                        if precision != "BF16-Full" and execution == "native" and after["int_gemm_calls"] == before["int_gemm_calls"]:
                            raise RuntimeError("Native suffix INT8 requested but no integer GEMM executed")
                        count = generated["generated_tokens"][0]
                        if controlled and count != length:
                            raise RuntimeError(f"Length scan requested {length} real steps but generated {count}")
                        prediction = generated["texts"][0]
                        quality = {} if controlled else evaluate_text_prediction(cfg["task"], prediction,
                            sample["reference"], reference_label=sample.get("reference_label"))
                        row = dict(identity_fields, sample_id=sample["sample_id"], input_hash=sample["input_hash"],
                            subgraph_hash=sample["subgraph_hash"], task=sample["task"], dataset=sample["dataset"], split=sample["split"],
                            target_node_id=sample.get("target_node_id"), output_node_index=sample["output_node_index"],
                            influence_start_local=sample["influence_start_local"],
                            generation_mode="controlled" if controlled else "natural", requested_new_tokens=length,
                            generated_tokens=count, generated_token_ids=generated["token_ids"][0],
                            includes_eos=not controlled, content_tokens=generated["content_tokens"][0],
                            reference_tokens=sample["reference_token_length"], reference_includes_eos=False,
                            stop_reason=generated["stop_reasons"][0], truncated=generated["truncated"][0],
                            prediction=prediction, reference=sample["reference"], reference_label=sample.get("reference_label"),
                            quality=quality, rep=rep, **timing)
                        row["peak_gpu_memory_bytes"] = row["peak_gpu_allocated_bytes"]
                        row["kernel_counters"] = {k: after[k] - before[k] for k in after}
                        rows.append(row)
                        partial.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        partial.flush()
                        # Logging and serialization stay outside the request boundary.
                        if log_buffer.tell():
                            with (out / "model.log").open("a") as logs:
                                logs.write(log_buffer.getvalue())
                        print(f'{cfg["task"]} {backend}/{precision} L<={length} rep={rep} {sample["sample_id"]}: {count} tokens, {row["stop_reason"]}, {timing["latency_ms"]["request_total"]:.2f} ms', flush=True)
            if not controlled and cfg["task"] in {"cora", "wikics"}:
                # Dedicated teacher-forced pass after ALL autoregressive timing.
                nll_by_sample = {}
                for sample in samples:
                    scored = model.score_reference(sample_to_graph(sample, "cuda"), reference_texts=[sample["reference"]])
                    nll_by_sample[sample["sample_id"]] = {"nll_sum": scored["total_nll"], "nll_tokens": scored["token_count"]}
                    if scored["token_count"] != sample["reference_token_length"]:
                        raise RuntimeError("PPL suffix-token count differs from frozen tokenizer count")
                for row in rows:
                    row["quality"].update(nll_by_sample[row["sample_id"]])
        run_metadata["complete"] = True
        write_reports(rows, out, run_metadata)
        dump_json(out / "run_metadata.json", run_metadata)
        (out / "requests.partial.jsonl").unlink()
        print(f"Completed A2 results: {out}")
        return rows
    except Exception as exc:
        run_metadata["error"] = f"{type(exc).__name__}: {exc}"
        dump_json(out / "run_metadata.json", run_metadata)
        raise
