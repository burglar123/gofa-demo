"""Explicit, request-scoped offline caching via GOFA memory/text-KV methods."""
from __future__ import annotations

import time
from pathlib import Path

from .common import dump_json, environment_metadata
from .runtime import load_frozen, load_model, persistent_items, sample_to_graph


def build_cache(cfg, limit=0, quantize=False):
    import torch
    samples, manifest, manifest_hash = load_frozen(cfg, limit)
    model, assets = load_model(cfg, "GPU-R", "BF16-Full")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for index, sample in enumerate(samples):
            graph = sample_to_graph(sample, "cuda")
            model.encode(graph.x.tolist() + graph.edge_attr.tolist(), graph=graph, partial_grad=True)
            if (index + 1) % 10 == 0 or index == 0:
                print(f"Offline requested-subgraph cache: {index+1}/{len(samples)}", flush=True)
    torch.cuda.synchronize()
    build_seconds = time.perf_counter() - start
    items, coverage = persistent_items(model, samples)
    full_bytes = sum(Path(model._encoder_cache_path(key)).stat().st_size for key in items)
    info = {"schema": "a2_cache_coverage_v1", "task": cfg["task"], "manifest_hash": manifest_hash,
            "cache_namespace": model.encoder_cache_namespace, "model_identity": assets,
            "coverage": coverage, "unique_persistent_items": len(items), "full_cache_bytes": full_bytes,
            "scope": "Only persistent items in these frozen requests; output target/prompt always online",
            "build_seconds": build_seconds, "storage": "filesystem", "model_loading_included": False,
            "environment": environment_metadata()}
    if quantize:
        from modules.gofa.cache_quant import quantize_scheme_b_cache_item
        start_quant = time.perf_counter()
        quant_bytes = 0
        for key in items:
            full_path = Path(model._encoder_cache_path(key))
            payload = torch.load(full_path, map_location="cpu", weights_only=False)
            base, _ = quantize_scheme_b_cache_item(payload, base_bits=4, delta_bits=4,
                memory_base_bits=4, key_base_bits=2, value_base_bits=2,
                memory_delta_bits=4, key_delta_bits=2, value_delta_bits=2,
                static_tier="low", fake_quant=True)
            base.update({"cache_key": key, "seq_len": payload["seq_len"],
                         "source_cache_relpath": model._encoder_cache_relpath(key)})
            # Canonical M4KV2 loads base only: no delta files required or used.
            dest = Path(cfg["cache_dir"]) / "m4k2v2" / model._encoder_cache_relpath(key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".tmp")
            torch.save(base, temp)
            temp.replace(dest)
            quant_bytes += dest.stat().st_size
        info.update({"quantize_seconds": time.perf_counter() - start_quant, "quant_cache_bytes": quant_bytes,
                     "quantization": "Existing GOFA symmetric per-channel base M4K2V2, base-only, no static delta tiers",
                     "storage_representation": "Existing fake_quant=True format stores low-bit integer values in int8 containers + scales; logical 2/4-bit traffic differs from physical filesystem/DRAM bytes"})
    info["cache_items"] = [{"cache_key": key, "relpath": model._encoder_cache_relpath(key)} for key in sorted(items)]
    dest = Path(cfg["cache_dir"]) / f'{cfg["task"]}_coverage_{limit or "all"}.json'
    dump_json(dest, info)
    print(f"Offline cache coverage and cost: {dest}")
    return info
