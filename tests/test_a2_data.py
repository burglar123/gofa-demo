"""Small invariant tests; no dataset download, checkpoint or GPU required."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import unittest

from a2_eval.data import (finalize_sample, input_payload, load_samples, manifest_path,
                          stable_hash, file_hash, validate_sample, official_sources)


def sample_fixture(prefix="Visible prefix", suffix="SECRET suffix", task="wikics"):
    position = len(prefix.split(" ")) if prefix else 0
    return finalize_sample({
        "sample_id": f"{task}:test:11", "task": task, "dataset": task, "split": "test",
        "node_texts": ["This is node [NODEID.A]." + prefix, "neighbor original text"],
        "edge_texts": ["Page link", "Page link"], "edge_index": [[0, 1], [1, 0]],
        "node_global_ids": [11, 29], "edge_global_ids": [4, 5], "question": "Please complete the sentence of the node [NODEID.A]",
        "output_node_index": 0, "influence_start_local": 0, "target_node_id": 11,
        "target_local_index": 0, "visible_prefix": prefix, "split_position": position,
        "reference": suffix, "reference_label": suffix, "reference_suffix": suffix,
        "source_text_hash": stable_hash((prefix + " " if prefix else "") + suffix),
        "target_node_decoration": "This is node [NODEID.A].", "cache_forbidden_node_ids": [11],
        "reference_token_length": 2,
    })


class FrozenDataTest(unittest.TestCase):
    def test_suffix_absent_from_input_and_fulltext_cache_forbidden(self):
        sample = sample_fixture()
        self.assertNotIn("SECRET", json.dumps(input_payload(sample)))
        self.assertEqual(sample["cache_forbidden_node_ids"], [11])
        sample["node_texts"][0] += " SECRET suffix"
        # Recomputing an input digest must not bypass the explicit prefix invariant.
        sample["input_hash"] = stable_hash(input_payload(sample))
        with self.assertRaisesRegex(ValueError, "visible prefix"):
            validate_sample(sample)

    def test_empty_prefix_is_allowed_by_official_split(self):
        sample = sample_fixture(prefix="")
        self.assertEqual(sample["split_position"], 0)
        self.assertEqual(sample["node_texts"][0], "This is node [NODEID.A].")

    def test_text_version_changes_input_identity(self):
        sample = sample_fixture()
        changed = deepcopy(sample)
        changed["node_texts"][1] = "new neighbor text"
        self.assertNotEqual(stable_hash(input_payload(changed)), sample["input_hash"])
        with self.assertRaisesRegex(ValueError, "input hash"):
            validate_sample(changed)

    def test_output_and_influence_must_match(self):
        sample = sample_fixture()
        sample["influence_start_local"] = 1
        with self.assertRaisesRegex(ValueError, "influence-selection"):
            validate_sample(sample)

    def test_target_global_mapping_must_match(self):
        sample = sample_fixture()
        sample["target_node_id"] = 99
        with self.assertRaisesRegex(ValueError, "Global target ID"):
            validate_sample(sample)

    def test_corpus_and_subgraph_are_frozen_across_configs(self):
        sample = sample_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text(json.dumps(sample) + "\n")
            manifest_path(path).write_text(json.dumps({"sample_count": 1, "samples_sha256": file_hash(path)}))
            first, second = load_samples(path), load_samples(path)
            self.assertEqual(first, second)
            self.assertEqual(first[0]["subgraph_hash"], second[0]["subgraph_hash"])
            altered = deepcopy(sample)
            altered["reference"] = "modified reference"
            path.write_text(json.dumps(altered) + "\n")
            with self.assertRaisesRegex(ValueError, "Frozen corpus was modified"):
                load_samples(path)

    def test_missing_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text(json.dumps(sample_fixture()) + "\n")
            with self.assertRaisesRegex(ValueError, "Missing frozen corpus"):
                load_samples(path)

    def test_reference_mutation_fails_source_hash(self):
        sample = sample_fixture()
        sample["reference"] = sample["reference_suffix"] = "modified suffix"
        with self.assertRaisesRegex(ValueError, "reconstruction"):
            validate_sample(sample)

    def test_official_download_locations(self):
        result = official_sources("scene_graph", "/srv/tag")
        self.assertEqual(result["files"][0]["filename"], "sceneGraphs.zip")
        self.assertTrue(result["files"][0]["url"].endswith("scenegraph/sceneGraphs.zip"))
        self.assertIn("/srv/tag/scene_graph/raw/train_sceneGraphs.json", result["raw_files_required"])
        self.assertEqual(official_sources("wikics", "/srv/tag")["files"][1]["filename"], "metadata.json")

    def test_actual_gofa_split_rule(self):
        # Execute the actual repository method without importing its GPU training dependencies.
        path = Path(__file__).resolve().parents[1] / "tasks/pretrain_task_base.py"
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "CompleteSentence")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "cut_sentence")
        module = ast.Module(body=[method], type_ignores=[])
        namespace = {"randint": random.Random(42).randint}
        exec(compile(module, str(path), "exec"), namespace)
        splitter = type("Splitter", (), {"left_keep_length": 64})()
        source = " ".join(f"word{i}" for i in range(201))
        prefix, suffix = namespace["cut_sentence"](splitter, source)
        self.assertLessEqual(len(prefix.split(" ")) if prefix else 0, 64)
        self.assertEqual((prefix + " " if prefix else "") + suffix, source)
        short_prefix, short_suffix = namespace["cut_sentence"](splitter, "single")
        self.assertEqual((short_prefix, short_suffix), ("single", ""))

try:
    import torch
    import numpy as np
except ImportError:
    torch = np = None


@unittest.skipIf(torch is None, "Optional torch/numpy CPU conversion test")
class FrozenConversionTest(unittest.TestCase):
    """Run actual GOFA prompt/cut code with a two-node TAGLAS loader fixture."""
    def test_completion_calls_gofa_and_preserves_neighbor_text(self):
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch
        from a2_eval.data import _freeze_completion

        modules = {name: ModuleType(name) for name in (
            "TAGLAS", "TAGLAS.data", "TAGLAS.tasks", "TAGLAS.tasks.process", "TAGLAS.utils", "TAGLAS.utils.graph")}
        modules["TAGLAS"].get_task = lambda *a, **kw: None
        modules["TAGLAS.data"].TAGData = SimpleNamespace
        modules["TAGLAS.tasks"].BaseTask = object
        modules["TAGLAS.tasks.process"].value_to_tensor = torch.as_tensor
        calls = []
        def sampler(index, sparse, node_map, edge_map, **kwargs):
            calls.append((index.tolist(), kwargs))
            return torch.tensor([[0, 1], [1, 0]]), torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([0])
        modules["TAGLAS.tasks.process"].subgraph_process = sampler
        modules["TAGLAS.utils.graph"].edge_index_to_sparse_csr = lambda *a, **kw: object()
        source = " ".join("word" + str(i) for i in range(140))
        dataset = SimpleNamespace(_data=SimpleNamespace(
            x=[source, "neighbor text stays intact"], node_map=torch.tensor([0, 1]),
            edge_index=torch.tensor([[0, 1], [1, 0]]), edge_map=torch.tensor([0, 0]), edge_attr=["page link"]),
            get_NP_indexs_labels=lambda split: (torch.tensor([0]), None, None))
        with patch.dict("sys.modules", modules):
            samples = list(_freeze_completion(dataset, "wikics", [0], "test", 42, 3, 5, 64, []))
        sample = finalize_sample(samples[0])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], {"hop": 3, "max_nodes_per_hop": 5, "to_sparse": True})
        self.assertTrue(sample["node_texts"][1].endswith("neighbor text stays intact"))
        self.assertEqual(sample["output_node_index"], sample["target_local_index"])
        self.assertNotIn(sample["reference"], json.dumps(input_payload(sample)))
        self.assertIn("[NODEID.", sample["question"])

    def test_scene_preserves_official_qa_and_adds_prompt_node(self):
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch
        from a2_eval.data import _freeze_scene
        modules = {name: ModuleType(name) for name in ("TAGLAS", "TAGLAS.tasks")}
        modules["TAGLAS"].get_task = lambda *a, **kw: None
        dataset = SimpleNamespace(graph_description="Official graph description. ",
                                  get_GQA_indexs_labels=lambda split: (torch.tensor([17]), None, None))
        class FixtureGQA:
            def __init__(self, **kwargs):
                self.dataset = kwargs["dataset"]
            def __iter__(self):
                yield SimpleNamespace(node_map=torch.tensor([2, 7]),
                    edge_index=torch.tensor([[0], [1]]), edge_map=torch.tensor([0]),
                    edge_attr=np.array(["relation"], dtype=object),
                    x=np.array(["official object a", "official object b"], dtype=object),
                    question=np.array(["Official question?"], dtype=object),
                    answer=np.array(["Official full answer."], dtype=object),
                    label=np.array(["short answer"], dtype=object), target_index=torch.tensor([0, 1]))
        modules["TAGLAS.tasks"].GQATask = FixtureGQA
        with patch.dict("sys.modules", modules):
            sample = finalize_sample(next(_freeze_scene(dataset, [0], "test", 42, 0, [])))
        self.assertEqual(sample["reference"], "Official full answer.")
        self.assertEqual(sample["reference_label"], "short answer")
        self.assertEqual(sample["question"], "Official graph description. Official question?")
        self.assertEqual(sample["node_texts"][sample["output_node_index"]], sample["question"])
        self.assertEqual(sample["output_node_index"], 2)
        self.assertEqual(sample["influence_start_local"], 2)
        self.assertEqual(len(sample["node_global_ids"]), 3)
        self.assertEqual(len(sample["edge_global_ids"]), 5)


if __name__ == "__main__":
    unittest.main()
