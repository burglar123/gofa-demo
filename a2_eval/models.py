"""Opt-in model download. Runtime never calls this module."""
from __future__ import annotations

import os
from pathlib import Path

from .common import dump_json


def download_models(cfg, revision="main", gofa_revision="main", icae_revision="main", tokenizer_only=False):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(name, None)
    api = HfApi()
    sources = {"base": ("mistralai/Mistral-7B-Instruct-v0.2", revision),
               "compressor": ("sggetao/icae", icae_revision),
               "gofa": ("WFRaain/GOFA", gofa_revision)}
    if tokenizer_only:
        sources = {"base": sources["base"]}
    resolved = {key: {"repo": repo, "revision": api.model_info(repo, revision=rev).sha} for key, (repo, rev) in sources.items()}
    snapshot_download(resolved["base"]["repo"], revision=resolved["base"]["revision"],
        local_dir=cfg["model_dir"], allow_patterns=(["config.json", "tokenizer*", "special_tokens_map.json", "added_tokens.json"]
            if tokenizer_only else ["*.json", "*.safetensors", "tokenizer.model"]))
    if tokenizer_only:
        dump_json(Path(cfg["checkpoint_dir"]) / "a2_tokenizer_source.json", resolved)
        return resolved
    compressor = "mistral_7b_ft_icae.safetensors"
    hf_hub_download(resolved["compressor"]["repo"], compressor, revision=resolved["compressor"]["revision"], local_dir=cfg["checkpoint_dir"])
    checkpoint_path = Path(cfg["checkpoint"])
    # Ask the official Hub listing for the exact requested filename, no guessed mirrors.
    filename = checkpoint_path.name
    if filename not in api.list_repo_files(resolved["gofa"]["repo"], revision=resolved["gofa"]["revision"]):
        raise FileNotFoundError(f"{filename} is not published in https://huggingface.co/WFRaain/GOFA/tree/{resolved['gofa']['revision']}; use your existing trained checkpoint")
    hf_hub_download(resolved["gofa"]["repo"], filename, revision=resolved["gofa"]["revision"], local_dir=str(checkpoint_path.parent))
    resolved["checkpoint_filename"] = filename
    dump_json(Path(cfg["checkpoint_dir"]) / "a2_model_sources.json", resolved)
    return resolved
