"""Dependency-light identities, config and output helpers (safe to run on a Mac)."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_identity(path):
    root = Path(path).expanduser().resolve()
    names = ("tokenizer.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt")
    files = {name: file_hash(root / name) for name in names if (root / name).is_file()}
    if not files or not any(name in files for name in ("tokenizer.model", "tokenizer.json", "vocab.json")):
        raise FileNotFoundError(f"No local tokenizer files in {root}; run the explicit models command first")
    return {"sha256": canonical_hash(files), "files": files}


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    def expand(value):
        if isinstance(value, str):
            result = os.path.expandvars(os.path.expanduser(value))
            if "${" in result:
                raise ValueError(f"Unresolved environment variable in config: {value}")
            return result
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        return value
    cfg = expand(cfg)
    if cfg.get("task") not in {"scene_graph", "cora", "wikics"}:
        raise ValueError("A2 task must be scene_graph, cora or wikics")
    if cfg.get("batch", 1) != 1:
        raise ValueError("A2 requires batch=1; no silent batch conversion")
    return cfg


def command_output(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}"


def environment_metadata():
    packages = {}
    for name in ("torch", "transformers", "peft", "torch-geometric", "torch-scatter", "torch-sparse", "pyg-lib", "numpy", "safetensors", "sentencepiece", "huggingface-hub", "torchmetrics", "rouge-score", "matplotlib", "datasets", "pyarrow", "rdkit"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"git_commit": command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
            "git_status": command_output(["git", "-C", str(ROOT), "status", "--short"]),
            "python": sys.version, "platform": platform.platform(), "dependencies": packages,
            "nvidia_smi": command_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,power.limit,clocks.current.sm,clocks.current.memory", "--format=csv"]),
            "taglas_commit": command_output(["git", "-C", str(ROOT / "TAGLAS"), "rev-parse", "HEAD"])}


def seed_everything(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False


def offline_mode():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
