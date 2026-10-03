"""Freeze official TAGLAS text graphs once, independently of inference.

No torch / transformers dependency is imported by validation or JSON loading.
Source text, reference text and encoder text have deliberately separate fields.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import subprocess
from unittest.mock import patch

SCHEMA_VERSION = 1
TASKS = ("scene_graph", "cora", "wikics")
TAGLAS_SOURCE = "https://github.com/JiaruiFeng/TAGLAS"
TAGLAS_VERIFIED_COMMIT = "e30dca89cd89a238ba3b935121d516bee7c27548"
HF_REPO = "WFRaain/TAG_datasets"
# From TAGLAS datasets/{scene_graph,cora,wikics}.py at the commit above.
SOURCE_FILES = {
    "scene_graph": [("scenegraph", "sceneGraphs.zip"), ("scenegraph", "questions.csv"),
                    ("scenegraph", "scene_graph_split.pt")],
    "cora": [("Cora", "cora.pt"), ("Cora", "cora_node.json")],
    "wikics": [("wikics", "data.json"), ("wikics", "metadata.json"), ("wikics", "wikics.json")],
}
RAW_FILES = {"scene_graph": ["train_sceneGraphs.json", "questions.csv", "scene_graph_split.pt"],
             "cora": ["cora.pt", "cora_node.json"], "wikics": ["data.json", "metadata.json", "wikics.json"]}


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision(directory):
    if not (Path(directory) / ".git").exists():
        return None
    try:
        return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def official_sources(task, data_root):
    if task not in TASKS:
        raise ValueError(f"Unsupported A2 task: {task}")
    root = Path(data_root) / task
    sources = []
    for subfolder, filename in SOURCE_FILES[task]:
        sources.append({"url": f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{subfolder}/{filename}",
                        "filename": filename,
                        "place_at": str(root / (filename if filename.endswith(".zip") else "raw/" + filename))})
    return {"task": task, "loader": f"TAGLAS.get_dataset({task!r})",
            "source_code": f"{TAGLAS_SOURCE}/blob/{TAGLAS_VERIFIED_COMMIT}/datasets/{task}.py",
            "files": sources, "raw_files_required": [str(root / "raw" / f) for f in RAW_FILES[task]],
            "processed_files": [str(root / "processed" / f) for f in ("processed.pkl", "side_data.pkl")],
            "archive_instruction": (f"Extract sceneGraphs.zip into {root / 'raw'}; train_sceneGraphs.json must be directly inside raw/."
                                    if task == "scene_graph" else None)}


def input_payload(sample):
    """Only fields allowed to influence model input; references never enter here."""
    return {key: sample[key] for key in ("node_texts", "edge_texts", "edge_index", "question",
            "output_node_index", "influence_start_local", "node_global_ids", "edge_global_ids")}


def subgraph_payload(sample):
    return {key: sample[key] for key in ("node_global_ids", "edge_global_ids", "edge_index",
                                       "output_node_index", "influence_start_local")}


def finalize_sample(sample):
    sample["schema_version"] = SCHEMA_VERSION
    sample["subgraph_hash"] = stable_hash(subgraph_payload(sample))
    sample["input_hash"] = stable_hash(input_payload(sample))
    validate_sample(sample)
    return sample


def validate_sample(sample):
    if sample.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported frozen sample schema")
    if sample.get("task") not in TASKS:
        raise ValueError("Unsupported frozen task")
    nodes, edges = sample["node_texts"], sample["edge_texts"]
    if not nodes or not all(isinstance(x, str) for x in nodes + edges):
        raise ValueError("Raw node/edge text is required; vector features are not accepted")
    edge_index = sample["edge_index"]
    if len(edge_index) != 2 or any(len(row) != len(edges) for row in edge_index):
        raise ValueError("Edge text and edge_index sizes disagree")
    if any(not 0 <= v < len(nodes) for row in edge_index for v in row):
        raise ValueError("Subgraph edge index out of bounds")
    if len(sample["node_global_ids"]) != len(nodes) or len(sample["edge_global_ids"]) != len(edges):
        raise ValueError("Missing global graph element identities")
    if sample["output_node_index"] != sample["influence_start_local"]:
        raise ValueError("Output node and influence-selection start must be identical")
    if not 0 <= sample["output_node_index"] < len(nodes):
        raise ValueError("Output node index out of bounds")
    if not isinstance(sample["reference"], str) or not sample["reference"].strip():
        raise ValueError("Reference text is missing")
    if sample["task"] != "scene_graph":
        target = sample["target_local_index"]
        if target != sample["output_node_index"]:
            raise ValueError("Completion output must be the target node")
        if sample["node_global_ids"][target] != sample["target_node_id"]:
            raise ValueError("Global target ID does not map to the completion node")
        expected = sample["target_node_decoration"] + sample["visible_prefix"]
        if nodes[target] != expected:
            raise ValueError("Target encoding contains content other than its visible prefix")
        if sample.get("cache_forbidden_node_ids") != [sample["target_node_id"]]:
            raise ValueError("Target must be excluded from persistent full-text caches")
        if sample["reference"] != sample["reference_suffix"]:
            raise ValueError("Completion reference must be the frozen suffix")
        prefix_words = sample["visible_prefix"].split(" ") if sample["split_position"] else []
        if len(prefix_words) != sample["split_position"]:
            raise ValueError("Visible prefix and word split position disagree")
        reconstructed = (sample["visible_prefix"] + " " if sample["split_position"] else "") + sample["reference_suffix"]
        if stable_hash(reconstructed) != sample["source_text_hash"]:
            raise ValueError("Prefix/suffix reconstruction does not match official source text")
    if sample.get("input_hash") != stable_hash(input_payload(sample)):
        raise ValueError("Frozen model input hash mismatch")
    if sample.get("subgraph_hash") != stable_hash(subgraph_payload(sample)):
        raise ValueError("Frozen subgraph hash mismatch")
    return sample


def manifest_path(path):
    return Path(str(path) + ".manifest.json")


def load_samples(path, verify_manifest=True):
    path = Path(path)
    metadata_path = manifest_path(path)
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if verify_manifest and metadata is None:
        raise ValueError(f"Missing frozen corpus manifest: {metadata_path}")
    if verify_manifest and metadata["samples_sha256"] != file_hash(path):
        raise ValueError("Frozen corpus was modified; prepare a new manifest instead of editing samples")
    samples = [validate_sample(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
    if len({s["sample_id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate sample IDs")
    if verify_manifest and len(samples) != metadata["sample_count"]:
        raise ValueError("Frozen corpus sample count mismatch")
    return samples


def _tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=False)


def _distribution(values):
    import math
    if not values:
        return {"count": 0, "min": None, "mean": None, "median": None, "p90": None, "max": None}
    values = sorted(values)
    mid = len(values) // 2
    return {"count": len(values), "min": values[0], "mean": sum(values) / len(values),
            "median": values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2,
            "p90": values[max(0, math.ceil(len(values) * .9) - 1)], "max": values[-1]}


def inspect_dataset(path, tokenizer=None):
    samples = load_samples(path)
    manifest = json.loads(manifest_path(path).read_text())
    token_lengths = [s.get("reference_token_length") for s in samples]
    if tokenizer is not None:
        from a2_eval.common import tokenizer_identity
        if manifest["tokenizer_identity"] != tokenizer_identity(tokenizer):
            raise ValueError("Tokenizer differs from the one used to freeze this corpus")
        tok = _tokenizer(tokenizer)
        token_lengths = [len(tok.encode(s["reference"], add_special_tokens=False)) for s in samples]
    if any(x is None for x in token_lengths):
        raise ValueError("Reference token lengths are absent; tokenizer is required")
    return {"sample_count": len(samples), "task": manifest["task"], "split": manifest["split"],
            "text_present": all(all(isinstance(x, str) for x in s["node_texts"]) for s in samples),
            "subgraph_nodes": _distribution([len(s["node_texts"]) for s in samples]),
            "subgraph_edges": _distribution([len(s["edge_texts"]) for s in samples]),
            "reference_tokens_excluding_special_tokens": _distribution(token_lengths),
            "source_graph": manifest.get("source_graph"), "filtering": manifest["filtering"],
            "samples_sha256": manifest["samples_sha256"], "tokenizer_identity": manifest["tokenizer_identity"]}


@contextmanager
def _seeded(seed):
    import numpy as np
    import torch
    py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)


def _request_seed(seed, sample_id):
    return int(stable_hash([seed, sample_id])[:8], 16)


def _dataset(task, root, allow_download):
    import TAGLAS
    from TAGLAS.interfaces import DATASET_TO_CLASS_DICT, DATASET_INFOR_DICT
    cls = DATASET_TO_CLASS_DICT[DATASET_INFOR_DICT[task]["dataset"]]
    processed = Path(root) / task / "processed"
    ready = all((processed / f).is_file() for f in ("processed.pkl", "side_data.pkl"))
    original_download = cls.download

    def download_if_permitted(self):
        if ready:
            return  # PyG checks raw files even when processed files can be reused.
        if not allow_download:
            raise FileNotFoundError("TAGLAS files missing and download disabled. Run sources for exact locations:\n" +
                                    json.dumps(official_sources(task, root), indent=2))
        return original_download(self)

    with patch.object(cls, "download", download_if_permitted):
        return TAGLAS.get_dataset(task, root=str(root))


def _common_sample(task, split, source_index, graph, global_nodes, global_edges, original_target_indices):
    return {"sample_id": f"{task}:{split}:{source_index}", "task": task, "dataset": task, "split": split,
            "source_index": source_index, "node_texts": [str(x) for x in graph.x],
            "edge_texts": [str(x) for x in graph.edge_attr], "edge_index": graph.edge_index.tolist(),
            "node_global_ids": global_nodes, "edge_global_ids": global_edges,
            "output_node_index": int(graph.question_index.item()),
            "influence_start_local": int(graph.question_index.item()),
            "original_target_indices": original_target_indices, "question": str(graph.question[0]),
            "reference": str(graph.answer[0]), "reference_label": str(graph.label[0]),
            "visible_prefix": None, "split_position": None, "target_node_id": None,
            "target_local_index": None, "cache_forbidden_node_ids": []}


def _freeze_scene(dataset, positions, split, seed, limit, skips):
    from TAGLAS.tasks import GQATask
    from tasks.build_prompt import default_prompt
    from tasks.task_base import build_GOFA_task_graph
    indices = dataset.get_GQA_indexs_labels(split)[0].tolist()
    # Official QA task builds question/answer maps and textual graph; no synthetic QA.
    task = GQATask(dataset=dataset, split=split, sample_size=positions,
                   save_data=False, from_saved=False, num_workers=0)
    for position, raw in zip(positions, task):
        source_index = int(indices[position])
        node_count = len(raw.node_map)
        reason = "empty_graph" if node_count == 0 else "gofa_node_id_limit" if node_count > 676 else None
        if not str(raw.answer[0]).strip() or not str(raw.label[0]).strip():
            reason = "empty_reference"
        if reason:
            skips.append({"source_index": source_index, "reason": reason})
            continue
        target_indices = raw.target_index.tolist()
        global_nodes = [f"scene_graph:record:{source_index}:node:{i}" for i in range(node_count)]
        global_edges = [f"scene_graph:record:{source_index}:edge:{i}" for i in range(raw.edge_index.shape[1])]
        original_question = str(raw.question[0])
        with _seeded(_request_seed(seed, f"scene_graph:{split}:{source_index}")):
            raw = default_prompt(raw, task)
            graph = build_GOFA_task_graph(raw, add_prompt_graph=True, is_pretrain=False)
        global_nodes += [f"scene_graph:record:{source_index}:prompt"]
        global_edges += [f"scene_graph:record:{source_index}:prompt_edge:{i}"
                         for i in range(graph.edge_index.shape[1] - len(global_edges))]
        sample = _common_sample("scene_graph", split, source_index, graph, global_nodes, global_edges, target_indices)
        sample["original_question"] = original_question
        sample["prompt_definition"] = "GOFA default_prompt(graph_description + official question), build_GOFA_task_graph"
        yield sample


def _freeze_completion(dataset, task_name, positions, split, seed, hop, max_nodes_per_hop, left_keep_length, skips):
    import numpy as np
    import torch
    from TAGLAS.data import TAGData
    from TAGLAS.tasks.process import subgraph_process
    from TAGLAS.utils.graph import edge_index_to_sparse_csr
    from tasks.pretrain_task_base import CompleteSentence
    from tasks.task_base import build_GOFA_task_graph

    data = dataset._data
    if not all(isinstance(x, str) for x in data.x):
        raise ValueError("TAGLAS raw node text is missing; vector features cannot replace it")
    # Exactly GOFA's cut_sentence() on all text entries in their stored order.
    splitter = CompleteSentence(left_keep_length=left_keep_length)
    with _seeded(seed):
        cuts = [splitter.cut_sentence(text) for text in data.x]
    indices = dataset.get_NP_indexs_labels(split)[0].tolist()
    node_count = len(data.node_map)
    global_edge_ids = torch.arange(data.edge_index.shape[1])
    sparse = edge_index_to_sparse_csr(data.edge_index, global_edge_ids, num_nodes=node_count)
    for position in positions:
        source_index = int(indices[position])
        feature_index = int(data.node_map[source_index])
        prefix, suffix = cuts[feature_index]
        if not suffix.strip():
            skips.append({"source_index": source_index, "reason": "empty_reference_suffix"})
            continue
        with _seeded(_request_seed(seed, f"{task_name}:{split}:{source_index}")):
            edge_index, nodes, edge_ids, mapping = subgraph_process(
                torch.tensor([source_index]), sparse, torch.arange(node_count), global_edge_ids,
                hop=hop, max_nodes_per_hop=max_nodes_per_hop, to_sparse=True)
            if len(nodes) < 2:
                skips.append({"source_index": source_index, "reason": "fewer_than_two_sampled_nodes"})
                continue  # GOFA otherwise substitutes dummy QA; never include dummy samples here.
            if len(nodes) > 676:
                skips.append({"source_index": source_index, "reason": "gofa_node_id_limit"})
                continue
            target = int(mapping.item())
            node_texts = [str(data.x[int(data.node_map[n])]) for n in nodes]
            node_texts[target] = prefix
            edge_texts = [str(data.edge_attr[int(data.edge_map[e])]) for e in edge_ids]
            question = f"Please complete the sentence of the node [NODE_INDEX {target}]"
            raw = TAGData(x=np.array(node_texts, dtype=object), node_map=torch.arange(len(nodes)),
                          edge_index=edge_index, edge_map=torch.arange(len(edge_texts)),
                          edge_attr=np.array(edge_texts, dtype=object), target_index=[[target]],
                          question=np.array([question], dtype=object), answer=np.array([suffix], dtype=object),
                          label=np.array([suffix], dtype=object))
            graph = build_GOFA_task_graph(raw, is_pretrain=True, add_prompt_graph=False)
        sample = _common_sample(task_name, split, source_index, graph, nodes.tolist(), edge_ids.tolist(), [target])
        # Preserve the exact official source reference even if it happened to contain a NODE_INDEX placeholder.
        sample["reference"] = sample["reference_label"] = suffix
        decoration = f"This is node {graph.node_ids[target]}."
        split_position = len(data.x[feature_index].split(" ")) - len(suffix.split(" "))
        sample.update({"target_node_id": source_index, "target_local_index": target,
                       "visible_prefix": prefix, "reference_suffix": suffix, "split_position": split_position,
                       "split_unit": "space_delimited_words", "target_node_decoration": decoration,
                       "source_text_hash": stable_hash(data.x[feature_index]),
                       "cache_forbidden_node_ids": [source_index],
                       "prompt_definition": "GOFA CompleteSentence; build_GOFA_task_graph(is_pretrain=True, add_prompt_graph=False)"})
        yield sample


def prepare_dataset(config, allow_download=False, overwrite=False):
    """Config keys match `prepare --help`; writes JSONL and provenance sidecar."""
    config = vars(config) if isinstance(config, argparse.Namespace) else dict(config)
    task = config["task"]
    if task not in TASKS:
        raise ValueError(f"Unsupported A2 task {task}")
    output = Path(config["output"])
    if (output.exists() or manifest_path(output).exists()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite frozen corpus {output}; use a new path or --overwrite")
    split, seed, limit = config.get("split", "test"), int(config.get("seed", 42)), int(config.get("limit", 0))
    if split not in ("train", "val", "test") or limit < 0:
        raise ValueError("Choose an official train/val/test split and nonnegative limit (0 means all)")
    left_keep_length = int(config.get("left_keep_length", 64))
    hop, max_nodes = int(config.get("hop", 3)), int(config.get("max_nodes_per_hop", 5))
    if left_keep_length < 0 or hop < 1 or max_nodes == 0 or max_nodes < -1:
        raise ValueError("Invalid split/sampling parameters")
    from a2_eval.common import tokenizer_identity
    tokenizer_id = tokenizer_identity(config["tokenizer"])
    tok = _tokenizer(config["tokenizer"])
    with _seeded(seed):
        dataset = _dataset(task, config["data_root"], allow_download)
    split_indices = (dataset.get_GQA_indexs_labels(split)[0] if task == "scene_graph"
                     else dataset.get_NP_indexs_labels(split)[0])
    positions = list(range(len(split_indices)))
    random.Random(seed).shuffle(positions)
    skips = []
    # SceneGraphs official task materializes samples; restrict the requested candidate set first.
    # Every candidate is reported, and skipped entries are never selected based on generated output.
    selected_positions = positions[:limit] if limit else positions
    if task == "scene_graph":
        iterator = _freeze_scene(dataset, selected_positions, split, seed, limit, skips)
        source_graph = {"qa_records": len(dataset), "split_qa_records": len(positions)}
    else:
        iterator = _freeze_completion(dataset, task, selected_positions, split, seed, hop, max_nodes,
                                      left_keep_length, skips)
        source_graph = {"nodes": len(dataset._data.node_map), "edges": dataset._data.edge_index.shape[1]}
    samples = []
    for sample in iterator:
        sample["reference_token_length"] = len(tok.encode(sample["reference"], add_special_tokens=False))
        sample["reference_length_includes_eos"] = False
        samples.append(finalize_sample(sample))
    if not samples:
        raise ValueError("No usable samples in the selected official split: " + json.dumps(skips[:10]))
    import TAGLAS
    taglas_dir = Path(TAGLAS.__file__).resolve().parent
    source_paths = [Path(p) for p in dataset.raw_paths + dataset.processed_paths if Path(p).is_file()]
    provenance = {"repository": TAGLAS_SOURCE, "loader_commit": _git_revision(taglas_dir),
                  "verified_against_commit": TAGLAS_VERIFIED_COMMIT,
                  "source_files": [{"name": str(p.relative_to(Path(dataset.root))), "bytes": p.stat().st_size,
                                    "sha256": file_hash(p)} for p in source_paths],
                  "official_sources": official_sources(task, config["data_root"])}
    provenance["dataset_version"] = stable_hash(provenance["source_files"])
    rules = ["Require actual raw text and nonempty official reference", "Never filter by model predictions or output length",
             "Exclude graphs exceeding GOFA's 676 sampled node-ID limit"]
    if task != "scene_graph":
        rules += ["Exclude subgraphs with fewer than two nodes (GOFA's dummy-sample branch)",
                  "Use CompleteSentence.cut_sentence on all texts with a fixed seed; no additional sentence targets",
                  "Target encoder text is visible prefix plus the original GOFA node-ID decoration",
                  "Target full-text states are forbidden from persistent caches; neighbors retain original text"]
    metadata = {"schema_version": SCHEMA_VERSION, "task": task, "dataset": task, "split": split,
                "seed": seed, "sample_count": len(samples), "tokenizer_identity": tokenizer_id,
                "tokenizer_implementation": "AutoTokenizer(use_fast=False); references add_special_tokens=False",
                "split_indices_hash": stable_hash(split_indices.tolist()), "source_graph": source_graph,
                "sampling": {"sampler": "TAGLAS.tasks.process.subgraph_process, sparse", "hop": hop,
                             "max_nodes_per_hop": max_nodes, "left_keep_length": left_keep_length,
                             "order": "random.Random(seed).shuffle(official split positions)",
                             "request_seeds": "sha256([seed, sample_id])[:8]", "frozen": True},
                "filtering": {"rules": rules, "split_total": len(positions), "candidates": len(selected_positions),
                              "not_selected_by_limit": len(positions) - len(selected_positions),
                              "accepted": len(samples), "skipped": len(skips),
                              "skip_reasons": dict(Counter(s["reason"] for s in skips)), "skip_records": skips},
                "provenance": provenance, "gofa_commit": _git_revision(Path(__file__).resolve().parents[1]),
                "model_states_precomputed": False, "storage_layer": "filesystem_jsonl_dataset_not_model_state_cache"}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(output)
    metadata["samples_sha256"] = file_hash(output)
    manifest_path(output).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    return inspect_dataset(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Download/reuse official data and freeze exact text requests")
    prepare.add_argument("--task", choices=TASKS, required=True)
    prepare.add_argument("--data-root", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--tokenizer", required=True, help="Existing local tokenizer directory; never downloaded")
    prepare.add_argument("--split", choices=("train", "val", "test"), default="test")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--limit", type=int, default=0, help="Maximum candidates, 0 = official complete split")
    prepare.add_argument("--hop", type=int, default=3)
    prepare.add_argument("--max-nodes-per-hop", type=int, default=5)
    prepare.add_argument("--left-keep-length", type=int, default=64)
    prepare.add_argument("--allow-download", action="store_true")
    prepare.add_argument("--overwrite", action="store_true")
    inspect = sub.add_parser("inspect", help="Verify immutable manifest and report actual reference token lengths")
    inspect.add_argument("--input", required=True)
    inspect.add_argument("--tokenizer")
    sources = sub.add_parser("sources", help="Show official download links, filenames and placement")
    sources.add_argument("--task", choices=TASKS, required=True)
    sources.add_argument("--data-root", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_dataset(args, allow_download=args.allow_download, overwrite=args.overwrite)
    elif args.command == "inspect":
        result = inspect_dataset(args.input, args.tokenizer)
    else:
        result = official_sources(args.task, args.data_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
