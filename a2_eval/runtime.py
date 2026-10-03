"""Local-only model loading, immutable request reconstruction and cache guards."""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from .backends import backend_options
from .common import canonical_hash, dump_json, file_hash, offline_mode, tokenizer_identity


def asset_identity(cfg):
    model_dir = Path(cfg["model_dir"])
    checkpoint = Path(cfg["checkpoint"])
    compressor = Path(cfg["checkpoint_dir"]) / "mistral_7b_ft_icae.safetensors"
    for path in (model_dir / "config.json", checkpoint, compressor):
        if not path.is_file():
            raise FileNotFoundError(f"Required local model file missing: {path}. Evaluation never downloads; use models first.")
    files = sorted(p for p in model_dir.iterdir() if p.is_file() and (p.suffix in {".json", ".safetensors", ".bin", ".model"}))
    if not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise FileNotFoundError(f"Base model weights missing in {model_dir}")
    base = {p.name: file_hash(p) for p in files}
    result = {"base_files": base, "base_sha256": canonical_hash(base), "checkpoint_sha256": file_hash(checkpoint),
              "compressor_sha256": file_hash(compressor), "tokenizer_identity": tokenizer_identity(model_dir)}
    result["architecture"] = {"mem_size": cfg.get("mem_size", 128), "num_layers": cfg.get("num_layers", 6),
        "encoder_max_length": cfg.get("encoder_max_length", 512), "dec_lora": cfg.get("dec_lora", True),
        "attn_implementation": cfg.get("attn_implementation", "eager"), "fuse_type": "interleave", "dtype": "bfloat16"}
    result["model_sha256"] = canonical_hash(result)
    return result


def cache_identity(cfg, assets):
    # Complete content digests invalidate caches even if paths, sizes and mtimes
    # were preserved while replacing a model/tokenizer/checkpoint file.
    return canonical_hash({"schema": "a2-prefix-only-v1", "model": assets["model_sha256"],
        "encoder_max_length": cfg.get("encoder_max_length", 512), "mem_size": cfg.get("mem_size", 128),
        "num_layers": cfg.get("num_layers", 6), "attn_implementation": cfg.get("attn_implementation", "eager"),
        "fuse_type": "interleave", "dtype": "bfloat16"})


def sample_to_graph(sample, device):
    import numpy as np
    import torch
    from .data import validate_sample
    validate_sample(sample)
    nodes, edges = sample["node_texts"], sample["edge_texts"]
    output = int(sample["output_node_index"])
    start = int(sample["influence_start_local"])
    if sample["task"] in {"cora", "wikics"} and output != start:
        raise ValueError("Completion output and selective-load influence start differ")
    # Keep identity feature maps. GOFA's model maps graph nodes using node_map;
    # this preserves exact per-node texts and avoids dedup target aliasing.
    g = SimpleNamespace(x=np.asarray(nodes, dtype=str), edge_attr=np.asarray(edges, dtype=str),
        node_map=torch.arange(len(nodes), device=device), edge_map=torch.arange(len(edges), device=device),
        edge_index=torch.tensor(sample["edge_index"], dtype=torch.long, device=device).reshape(2, -1),
        question=np.asarray([sample["question"]], dtype=str), answer=np.asarray([sample["reference"]], dtype=str),
        question_map=torch.tensor([0], device=device), answer_map=torch.tensor([0], device=device),
        question_index=torch.tensor([output], device=device), target_index=torch.tensor([start], device=device),
        node_ids=list(sample["node_global_ids"]),
        num_nodes=len(nodes), num_node_feat=len(nodes), num_graphs=1)
    return g


def load_frozen(cfg, limit=0):
    from .data import load_samples
    path = Path(cfg["samples"])
    samples = load_samples(path)
    manifest = json.loads(Path(str(path) + ".manifest.json").read_text())
    identity = tokenizer_identity(cfg["model_dir"])
    if manifest.get("tokenizer_identity") != identity:
        raise ValueError("Frozen-sample tokenizer identity does not match configured local model tokenizer")
    for key in ("seed", "split"):
        if key in cfg and cfg[key] != manifest.get(key):
            raise ValueError(f"Config {key} differs from frozen manifest; use the original freeze settings")
    for key in ("hop", "max_nodes_per_hop", "left_keep_length"):
        if key in cfg and cfg[key] != manifest.get("sampling", {}).get(key):
            raise ValueError(f"Config {key} differs from frozen sampling metadata")
    if any(s["task"] != cfg["task"] for s in samples):
        raise ValueError("Frozen task differs from config")
    if limit < 0 or limit > len(samples):
        raise ValueError(f"Requested {limit} samples, frozen dataset contains {len(samples)}")
    return samples[:limit] if limit else samples, manifest, file_hash(path)


def validate_gnn_checkpoint(model, path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError("GOFA partial checkpoint must be a state dict, not an arbitrary trainer checkpoint")
    expected = model.model.icae.get_base_model().model.g_layers.state_dict()
    normalized = {}
    for key, value in state.items():
        key = key.removeprefix("llm_model.")
        if key in normalized and not torch.equal(normalized[key], value):
            raise ValueError(f"Conflicting duplicate checkpoint keys after wrapper normalization: {key}")
        normalized[key] = value
    full_keys = model.state_dict()
    allowed = set(expected) | {k for k in full_keys if ".g_layers." in k or ("lora" in k.lower() and ".default." in k)}
    unexpected = sorted(set(normalized) - allowed)
    if unexpected:
        raise ValueError(f"Expected a GOFA partial GNN/decoder-LoRA checkpoint; unsupported keys: {unexpected[:8]}. Base/compressor overrides are refused to prevent stale quantized weights.")
    strict_gnn = {}
    missing = []
    for key, value in expected.items():
        valid_keys = [key] + [k for k in full_keys if k.endswith(".g_layers." + key)]
        candidates = [normalized[k] for k in valid_keys if k in normalized]
        candidates = [v for v in candidates if hasattr(v, "shape") and v.shape == value.shape]
        if not candidates:
            missing.append(key)
        elif any(not torch.equal(candidates[0], v) for v in candidates[1:]):
            raise ValueError(f"Conflicting raw and fully qualified GNN tensors: {key}")
        else:
            strict_gnn[key] = candidates[0]
    if missing:
        raise ValueError(f"Incomplete/incompatible GNN checkpoint ({len(missing)} tensors): {missing[:8]}")
    return strict_gnn


def validate_compressor(model, path):
    from safetensors import safe_open
    expected = {k: v.shape for k, v in model.model.state_dict().items()
                if "encadapt" in k or k == "memory_token_embed.weight"}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = {k.replace("default", "encadapt"): k for k in handle.keys()}
        missing = [k for k, shape in expected.items() if k not in keys or tuple(handle.get_slice(keys[k]).get_shape()) != tuple(shape)]
    if missing:
        raise ValueError(f"Incomplete/incompatible ICAE compressor ({len(missing)} tensors): {missing[:8]}")


def load_model(cfg, backend, precision, execution="native", *, build_cache=False, trace_dir=None):
    opts = backend_options(backend, precision, execution, cfg.get("kv_policy", "target_1hop"))
    offline_mode()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A2 model inference/cache building requires CUDA. Run doctor/data/tests on Mac, GPU experiments on H100.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires CUDA BF16 support")
    if execution == "native" and precision != "BF16-Full" and not hasattr(torch, "_int_mm"):
        raise RuntimeError("Requested native INT GEMM but torch._int_mm is absent")
    assets = asset_identity(cfg)
    from modules.gofa import GOFAMistral, GOFAMistralConfig, ModelArguments, TrainingArguments
    common = dict(model_name_or_path=str(Path(cfg["model_dir"]).resolve()), checkpoint_dir=str(Path(cfg["checkpoint_dir"]).resolve()),
                  dec_lora=bool(cfg.get("dec_lora", True)), attn_implementation=cfg.get("attn_implementation", "eager"),
                  mem_size=cfg.get("mem_size", 128), encoder_cache_dir=str(Path(cfg["cache_dir"]) / "full"),
                  encoder_cache_tag=cache_identity(cfg, assets), a2_event_timing=True, profile_stage_times=False)
    common.update(opts)
    common["scheme_b_quant"]["cache_dir"] = str(Path(cfg["cache_dir"]) / "m4k2v2")
    if build_cache:
        common["encoder_cache_manifest"] = {"enabled": True,
            "output_path": str(Path(cfg["cache_dir"]) / f'{cfg["task"]}_cache_manifest.json'),
            "append": True, "log_interval": 1000000}
    if trace_dir:
        common["gofa_query_trace"] = {"enabled": True, "output_dir": str(trace_dir), "max_queries": 0,
            "include_token_ids": True, "include_text_preview": True, "strict": True}
        common["workload_profile"] = {"name": "a2_frozen", "seed": cfg.get("seed", 42),
            "samples_per_split": 100, "hops": cfg.get("hop", 3), "max_nodes_per_hop": cfg.get("max_nodes_per_hop", 10)}
    model_args = ModelArguments(**common)
    train_args = TrainingArguments(bf16=True, fixed_mem_size=model_args.mem_size,
        model_max_length=cfg.get("encoder_max_length", 512))
    gofa_args = GOFAMistralConfig(num_layers=cfg.get("num_layers", 6), mem_token=model_args.mem_size,
        dropout=0.0, llama_dtype=torch.bfloat16, gnn_type="index", fuse_type="interleave")
    model = GOFAMistral((model_args, train_args, gofa_args))
    validate_compressor(model, Path(cfg["checkpoint_dir"]) / "mistral_7b_ft_icae.safetensors")
    strict_gnn = validate_gnn_checkpoint(model, cfg["checkpoint"])
    model.load_pretrained(cfg["checkpoint"])
    model.model.icae.get_base_model().model.g_layers.load_state_dict(strict_gnn, strict=True)
    model.to(device=torch.device("cuda"), dtype=torch.bfloat16)
    assets["runtime_parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
    model.eval()
    if model.training or any(m.training for m in model.modules()):
        raise RuntimeError("Model was not fully switched to eval mode")
    # GOFA's legacy loader does not use strict=True for ICAE; check shape/key
    # identity via the existing state load, and preserve its original adapters.
    return model, assets


def persistent_items(model, samples):
    """Exactly the tokenized items GOFA will request, excluding output/target.

    Prefix targets always take the online path, even if their full text was
    cached as a neighbour of another request. No target-key lookup is issued.
    """
    items = {}
    coverage = []
    for sample in samples:
        texts = sample["node_texts"] + sample["edge_texts"]
        ids = model.get_tokenizer()(texts, truncation=True,
            max_length=model.model.training_args.model_max_length, padding=False, return_attention_mask=False)["input_ids"]
        target = sample["output_node_index"]
        keys = []
        for idx, token_ids in enumerate(ids):
            if idx == target:
                continue
            token_ids = token_ids + model.mem_tokens
            key = model._encoder_cache_key(token_ids)
            items[key] = token_ids
            keys.append(key)
        coverage.append({"sample_id": sample["sample_id"], "cache_keys": keys,
                         "online_output_node": target, "input_hash": sample["input_hash"]})
    return items, coverage


def configure_cache_reads(model, samples, storage="disk"):
    """Preflight every required state; then forbid misses and any cache writes.

    For host_dram, only requested CPU payloads are resident, preloaded before
    warmup/timing. No disk lookup is hidden behind that label.
    """
    if storage not in {"disk", "host_dram"}:
        raise ValueError("cache storage must be disk or host_dram")
    if not model.encoder_cache_enabled:
        return {"storage": "none", "covered_samples": len(samples), "preload_seconds": 0}
    items, coverage = persistent_items(model, samples)
    started = time.perf_counter()
    resident = {}
    sizes = 0
    is_quant = model.scheme_b_quant_enabled
    original = model._load_encoder_quant_memory_kv_base_payload if is_quant else model._load_encoder_memory_kv_cache_item
    for key, ids in items.items():
        value = original(ids, strict=True) if is_quant else original(ids)
        if value[0] is None:
            raise RuntimeError(f"A2 cache missing/incompatible for {key}; run explicit cache command for this frozen request set first")
        path = Path(model._encoder_quant_cache_path(key) if is_quant else model._encoder_cache_path(key))
        sizes += path.stat().st_size
        if storage == "host_dram":
            resident[key] = value
    def read(ids, strict=True):
        key = model._encoder_cache_key(ids)
        if key not in items:
            raise RuntimeError(f"Unprepared cache item requested: {key}")
        value = resident[key] if storage == "host_dram" else (original(ids, strict=True) if is_quant else original(ids))
        if value[0] is None:
            raise RuntimeError(f"Cache disappeared during run: {key}")
        return value
    if is_quant:
        model._load_encoder_quant_memory_kv_base_payload = read
    else:
        model._load_encoder_memory_kv_cache_item = read
    def forbid_save(*args, **kwargs):
        raise RuntimeError("Online evaluation attempted a cache write; offline cache coverage is incomplete")
    model._save_encoder_memory_kv_cache_item = forbid_save
    return {"storage": "host_dram_unpinned" if storage == "host_dram" else "filesystem_torch_load_os_page_cache_uncontrolled",
            "covered_samples": len(samples), "unique_persistent_items": len(items), "serialized_bytes": sizes,
            "coverage": coverage, "preload_seconds": time.perf_counter() - started,
            "preflight_reads_disk": True, "disk_cache_state": "may be warmed by preflight; not a cold-disk benchmark",
            "cache_namespace": model.encoder_cache_namespace}
