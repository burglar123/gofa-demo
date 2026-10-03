"""Optional upstream integration: no downloaded dataset, checkpoint or GPU.

Run with A2_TAGLAS_SOURCE=/path/to/TAGLAS python -m unittest
 tests.test_a2_taglas_official. The unused C++ graph extensions are replaced by
 fail-if-called stubs; SceneGraph loader, TAGData and GQATask are upstream code.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("A2_TAGLAS_SOURCE", ROOT / "TAGLAS"))
READY = (SOURCE / "datasets/scene_graph.py").is_file() and all(
    importlib.util.find_spec(name) is not None for name in ("torch", "torch_geometric", "pandas", "transformers"))

SCRIPT = r'''
import os, sys, types, json, tempfile
from pathlib import Path
from typing import Optional, Callable
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"  # Only our own tiny fixture files.
source, root = map(Path, sys.argv[1:])
sys.path.insert(0, str(root))
import torch, numpy, pandas, torch_geometric
# Skip the upstream top-level registry's unrelated dataset imports. Every
# executed loader/task/data implementation below is the actual source file.
for name in ["TAGLAS", "TAGLAS.datasets"]:
    m = types.ModuleType(name)
    m.__path__ = [str(source / ("" if name == "TAGLAS" else "datasets"))]
    m.__file__ = str(source / "__init__.py")
    sys.modules[name] = m
sys.modules["TAGLAS"].get_task = lambda *a, **kw: None
for name in ["torch_sparse", "torch_scatter"]:
    sys.modules[name] = types.ModuleType(name)
class SparseTensor:
    pass
def unused(*a, **kw):
    raise AssertionError("SceneGraph unexpectedly invoked sparse/scatter extension")
sys.modules["torch_sparse"].SparseTensor = SparseTensor
sys.modules["torch_sparse"].coalesce = unused
sys.modules["torch_scatter"].scatter_add = unused
from TAGLAS.datasets.scene_graph import SceneGraph
from TAGLAS.data import TAGDataset
from TAGLAS.tasks import GQATask
# Execute the exact upstream factory without importing unrelated datasets.
import ast
factory_ast = next(n for n in ast.parse((source / "interfaces.py").read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == "get_dataset")
registry = types.ModuleType("TAGLAS.interfaces")
registry.DATASET_TO_CLASS_DICT = {"scene_graph": SceneGraph}
registry.DATASET_INFOR_DICT = {"scene_graph": {"dataset": "scene_graph"}}
registry.Optional, registry.Callable, registry.TAGDataset = Optional, Callable, TAGDataset
exec(compile(ast.Module(body=[factory_ast], type_ignores=[]), str(source / "interfaces.py"), "exec"), registry.__dict__)
sys.modules["TAGLAS.interfaces"] = registry
sys.modules["TAGLAS"].get_dataset = registry.get_dataset
from a2_eval.data import _freeze_scene, finalize_sample, prepare_dataset, load_samples
from a2_eval.runtime import sample_to_graph, load_frozen
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    raw = tmp / "scene_graph" / "raw"
    raw.mkdir(parents=True)
    obj = lambda name: {"name": name, "attributes": [], "x": 0, "y": 1, "w": 2, "h": 3, "relations": []}
    g1 = {"objects": {"1": obj("cat"), "2": obj("table")}}
    g1["objects"]["1"]["relations"] = [{"object": "2", "name": "on"}]
    g2 = {"objects": {"1": obj("dog"), "2": obj("floor")}}
    g2["objects"]["1"]["relations"] = [{"object": "2", "name": "on"}]
    (raw / "train_sceneGraphs.json").write_text(json.dumps({"1": g1, "2": g2}))
    pandas.DataFrame([
        {"image_id": 2, "question": "What animal?", "answer": "dog", "full_answer": "A dog."},
        {"image_id": 1, "question": "Where is cat?", "answer": "table", "full_answer": "On a table."},
        {"image_id": 2, "question": "Where is dog?", "answer": "floor", "full_answer": "On a floor."},
    ]).to_csv(raw / "questions.csv", index=False)
    torch.save({"train": [], "val": [], "test": [1, 2]}, raw / "scene_graph_split.pt")
    dataset = SceneGraph(root=str(tmp))
    task = GQATask(dataset, split="test", sample_size=[2, 0], save_data=False, from_saved=False, num_workers=0)
    assert [str(task[i].question[0]) for i in range(len(task))] == ["Where is cat?", "What animal?"]
    assert len(task[0].edge_attr) == len(task[0].edge_map)
    assert len(task[0].x) == len(task[0].node_map)
    samples = [finalize_sample(s) for s in _freeze_scene(dataset, [2, 0], "test", 42, 0, [])]
    assert [s["source_index"] for s in samples] == [2, 0]
    assert [s["reference_label"] for s in samples] == ["table", "dog"]
    assert samples[0]["reference"] == "On a table."
    for sample in samples:
        assert sample["question"] == dataset.graph_description + sample["original_question"]
        graph = sample_to_graph(sample, "cpu")
        assert graph.x[graph.question_index.item()] == sample["question"]
        assert graph.edge_map.tolist() == list(range(len(sample["edge_texts"])))
        assert graph.node_map.tolist() == list(range(len(sample["node_texts"])))
    tokenizer_path = tmp / "tokenizer"
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "A": 1, "dog": 2, ".": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(tokenizer_path)
    output = tmp / "frozen.jsonl"
    result = prepare_dataset({"task": "scene_graph", "data_root": str(tmp), "output": str(output),
                              "tokenizer": str(tokenizer_path), "seed": 42, "split": "test", "limit": 2})
    assert result["sample_count"] == 2
    frozen = load_samples(output)
    assert [s["source_index"] for s in frozen] == [1, 0]
    assert [s["reference_label"] for s in frozen] == ["floor", "dog"]
    runtime, manifest, corpus_hash = load_frozen({"task": "scene_graph", "samples": str(output),
                                                "model_dir": str(tokenizer_path), "seed": 42})
    assert frozen == runtime and manifest["samples_sha256"] == corpus_hash
print("Official SceneGraph loader + QA maps + frozen prepare/runtime integration PASS")
'''


@unittest.skipUnless(READY, "Set A2_TAGLAS_SOURCE and install CPU data dependencies for official-source integration")
class OfficialTAGLASIntegration(unittest.TestCase):
    def test_scene_graph_official_loader_and_freeze(self):
        result = subprocess.run([sys.executable, "-c", SCRIPT, str(SOURCE.resolve()), str(ROOT)],
                                text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("integration PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
