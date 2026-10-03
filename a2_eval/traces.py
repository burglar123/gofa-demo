"""Separate untimed pass through the existing GOFA formal trace exporter."""
from __future__ import annotations

import json
from pathlib import Path

from .common import dump_json, seed_everything
from .runtime import configure_cache_reads, load_frozen, load_model, sample_to_graph


def export_traces(cfg, output_dir, limit=0, execution="native", cache_storage="disk"):
    import torch
    samples, metadata, manifest_hash = load_frozen(cfg, limit)
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite trace directory: {out}")
    seed_everything(cfg.get("seed", 42))
    model, assets = load_model(cfg, "GPU-L", "M4KV2", execution, trace_dir=out)
    cache = configure_cache_reads(model, samples, cache_storage)
    paths = {}
    with torch.inference_mode():
        for index, sample in enumerate(samples):
            model.gofa_query_trace_exporter.set_context(task_name=sample["task"], dataset_name=sample["dataset"],
                split=sample["split"], runtime_query_index=index)
            graph = sample_to_graph(sample, "cuda")
            model.encode(graph.x.tolist() + graph.edge_attr.tolist(), graph=graph, partial_grad=True)
            trace_path = out / f"query_{index:06d}.json"
            trace = json.loads(trace_path.read_text())
            trace["a2_request_identity"] = {"sample_id": sample["sample_id"], "input_hash": sample["input_hash"],
                "subgraph_hash": sample["subgraph_hash"], "manifest_hash": manifest_hash,
                "model_sha256": assets["model_sha256"], "checkpoint_sha256": assets["checkpoint_sha256"],
                "tokenizer_fingerprint": assets["tokenizer_identity"]["sha256"], "precision": "M4KV2",
                "kv_policy": cfg.get("kv_policy", "target_1hop"),
                "precision_execution": "software_fake_quant_bf16_kernels" if execution == "software" else "native_suffix_int8_with_bf16_decoder_gnn"}
            dump_json(trace_path, trace)
            paths[sample["sample_id"]] = str(trace_path.resolve())
    torch.cuda.synchronize()
    dump_json(out / "a2_trace_map.json", paths)
    dump_json(out / "a2_trace_metadata.json", {"manifest_hash": manifest_hash, "model_identity": assets,
        "cache": cache, "task": cfg["task"], "precision": "M4KV2", "execution": execution,
        "kv_policy": cfg.get("kv_policy", "target_1hop"), "performance_timing": False,
        "simulator_available": False, "decoder_mapping": "unchanged_GPU", "frozen_metadata": metadata})
    return paths
