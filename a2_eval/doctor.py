"""Environment checks without loading/downloading model weights."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

from .common import environment_metadata


def diagnose(cfg=None, require_cuda=False):
    report = environment_metadata()
    failures = []
    imports = ("torch", "transformers", "peft", "torch_geometric", "torch_sparse", "torch_scatter", "TAGLAS", "sentencepiece", "rouge_score", "modules.gofa.gofa")
    for name in imports:
        try:
            importlib.import_module(name)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    try:
        import torch
        report["torch_cuda_version"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if require_cuda and not torch.cuda.is_available():
            failures.append("CUDA required but not available")
        if torch.cuda.is_available():
            report["device_name"] = torch.cuda.get_device_name(0)
            report["compute_capability"] = list(torch.cuda.get_device_capability(0))
            report["bf16_supported"] = torch.cuda.is_bf16_supported()
            if require_cuda and not report["bf16_supported"]:
                failures.append("BF16 support is required")
            # Real tiny INT8 CUDA instruction/API probe; no model experiment.
            a = torch.ones((32, 32), dtype=torch.int8, device="cuda")
            try:
                result = torch._int_mm(a, a)
                torch.cuda.synchronize()
                report["int_mm_probe"] = bool((result == 32).all().item())
                if not report["int_mm_probe"]:
                    failures.append("torch._int_mm returned incorrect probe result")
            except Exception as exc:
                report["int_mm_probe"] = str(exc)
                failures.append(f"Native INT GEMM unavailable: {exc}")
    except ImportError:
        pass
    if cfg:
        paths = {"base_config": Path(cfg["model_dir"]) / "config.json",
                 "compressor": Path(cfg["checkpoint_dir"]) / "mistral_7b_ft_icae.safetensors",
                 "checkpoint": Path(cfg["checkpoint"]), "frozen_samples": Path(cfg["samples"])}
        report["files"] = {key: {"path": str(path), "exists": path.is_file()} for key, path in paths.items()}
    report["failures"] = failures
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return not failures
