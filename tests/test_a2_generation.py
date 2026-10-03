"""A2 invariants; tiny CPU decoder executes actual production GOFA methods.

The AST harness avoids loading a seven-billion-parameter model or importing GPU
graph extensions. It copies no implementation: methods are compiled from gofa.py.
"""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from modules.gofa.generation_eval import (
    summarize_generation_ids, suffix_logit_positions, validate_generation_options,
)

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


class TokenAccountingTest(unittest.TestCase):
    def test_natural_eos_and_cap(self):
        eos = summarize_generation_ids([2, 7], 2, 8)
        self.assertEqual(eos["token_ids"], [2])
        self.assertEqual(eos["generated_tokens"], 1)
        self.assertEqual(eos["content_tokens"], 0)
        self.assertFalse(eos["truncated"])
        self.assertTrue(summarize_generation_ids([5, 7], 2, 2)["truncated"])
        self.assertFalse(summarize_generation_ids([5, 2], 2, 2)["truncated"])

    def test_controlled_length_cannot_hide_early_stop(self):
        for ids in ([7], [7, 2]):
            with self.assertRaises(ValueError):
                summarize_generation_ids(ids, 2, 2, True)
        self.assertEqual(summarize_generation_ids([7, 7], 2, 2, True)["stop_reason"], "controlled_length")
        for length in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                validate_generation_options(length)

    def test_causal_suffix_positions_exclude_prefix_padding_and_eos(self):
        # Four memory/prompt positions and two suffix IDs produce two labels.
        self.assertEqual(list(suffix_logit_positions(4, 2)), [3, 4])
        self.assertEqual(list(suffix_logit_positions(4, 0)), [])


def production_harness():
    path = Path(__file__).resolve().parents[1] / "modules/gofa/gofa.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GOFAMistral")
    names = {"_encode_generation_graph", "_prepare_inference_inputs", "_select_decoder_adapter", "infer", "score_reference"}
    functions = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    harness = ast.ClassDef(name="Harness", bases=[], keywords=[], body=functions, decorator_list=[])
    code = ast.fix_missing_locations(ast.Module(body=[harness], type_ignores=[]))
    namespace = {
        "torch": torch, "np": np, "summarize_generation_ids": summarize_generation_ids,
        "suffix_logit_positions": suffix_logit_positions, "validate_generation_options": validate_generation_options,
    }
    exec(compile(code, str(path), "exec"), namespace)
    return namespace["Harness"]()


class TinyTokenizer:
    eos_token_id = 2
    pad_token_id = 10

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[] if text == "" else [7, 8] for text in texts]}

    def pad(self, value, **kwargs):
        width = max(map(len, value["input_ids"]))
        return {
            key: torch.tensor([[self.pad_token_id if key == "input_ids" else 0] * (width - len(row)) + row
                               for row in rows])
            for key, rows in value.items()
        }

    def batch_decode(self, ids, skip_special_tokens=False):
        return [" ".join(str(int(value)) for value in row if not skip_special_tokens or int(value) != 2) for row in ids]


class TinyDecoder:
    def __init__(self, eos=True, scoring=False):
        self.calls = []
        self.eos = eos
        self.scoring = scoring
        self.cache = None

    def set_adapter(self, name):
        pass

    def enable_adapter_layers(self):
        pass

    def disable_adapter_layers(self):
        pass

    def get_base_model(self):
        return SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda ids: torch.zeros((*ids.shape, 4))))

    def __call__(self, inputs_embeds, attention_mask, past_key_values=None, use_cache=False):
        if use_cache:
            assert past_key_values is self.cache
            self.cache = object()
        self.calls.append({"input_length": inputs_embeds.size(1), "mask_length": attention_mask.size(1), "cache": use_cache})
        logits = torch.zeros((1, inputs_embeds.size(1), 11))
        if self.scoring:
            # Only causal suffix positions 1 and 2 should contribute to NLL.
            logits[:, :, 0] = 20
            logits[:, 1, :] = 0
            logits[:, 1, 7] = 10
            logits[:, 2, :] = 0
            logits[:, 2, 8] = 10
            # Added memory/PAD logit must not enter text-vocabulary softmax.
            logits[:, :, 10] = 100
        else:
            logits[:, :, 7] = 1
            logits[:, :, 2] = 2 if self.eos else -1
        return SimpleNamespace(logits=logits, past_key_values=self.cache)


@unittest.skipIf(torch is None, "Optional tiny-CPU tests require torch and numpy")
class ProductionGenerationTest(unittest.TestCase):
    def make_model(self, **kwargs):
        model = production_harness()
        tokenizer = TinyTokenizer()
        model.model = SimpleNamespace(
            tokenizer=tokenizer, left_tokenizer=tokenizer, icae=TinyDecoder(**kwargs),
            memory_token_embed=SimpleNamespace(weight=torch.zeros(2, 4)), vocab_size=11,
            ft_token_id=13, tokens_to_embeddings=lambda ids: torch.zeros((*ids.shape, 4)),
        )
        model.mem_size = 2
        model.dec_lora = False
        model.training = False
        model.gofa_per_query_latency_exporter = None
        model._stage_timer_start = lambda device: None
        model._stage_timer_add_decoder = lambda *args: None
        model._maybe_log_stage_profile = lambda: None
        return model

    def test_actual_natural_loop_stops_on_first_eos(self):
        model = self.make_model()
        result = model.infer(torch.zeros((1, 2, 4)), max_length=8, return_details=True)
        self.assertEqual(result["token_ids"], [[2]])
        self.assertEqual(result["generated_tokens"], [1])
        self.assertEqual(result["stop_reasons"], ["eos"])
        self.assertEqual(len(model.model.icae.calls), 1)

    def test_actual_controlled_loop_performs_L_steps_updates_cache(self):
        model = self.make_model()
        marks = []
        result = model.infer(torch.zeros((1, 2, 4)), max_length=8, return_details=True,
                             force_length=True, timing=SimpleNamespace(mark=marks.append))
        self.assertEqual(result["token_ids"], [[7] * 8])
        self.assertEqual([row["input_length"] for row in model.model.icae.calls], [2] + [1] * 7)
        self.assertEqual([row["mask_length"] for row in model.model.icae.calls], list(range(2, 10)))
        self.assertTrue(all(row["cache"] for row in model.model.icae.calls))
        self.assertEqual(marks.count("first_token_ready"), 1)
        self.assertIn("decoder_token_7_end", marks)

    def test_actual_natural_cap_reports_truncation(self):
        model = self.make_model(eos=False)
        result = model.infer(torch.zeros((1, 2, 4)), max_length=3, return_details=True)
        self.assertEqual(result["generated_tokens"], [3])
        self.assertEqual(result["truncated"], [True])

    def test_actual_PPL_excludes_memory_prefix_EOS_and_encoder_reference(self):
        model = self.make_model(scoring=True)
        encoded = []

        def encode(texts, **kwargs):
            encoded.extend(texts)
            return torch.zeros((2, 2, 4))

        model.encode = encode
        graph = SimpleNamespace(
            x=np.array(["visible prefix", "unchanged neighbor"]), edge_attr=None,
            node_map=torch.tensor([0, 1]), question=np.array(["Please complete the sentence of the node X"]),
            question_map=torch.tensor([0]), question_index=torch.tensor([0]),
        )
        result = model.score_reference(graph, ["secret tail"])
        self.assertEqual(encoded, ["visible prefix", "unchanged neighbor"])
        self.assertEqual(result["token_count"], 2)
        self.assertEqual(result["per_sample"][0]["reference_token_ids"], [7, 8])
        self.assertFalse(result["includes_eos"])
        self.assertAlmostEqual(result["total_nll"], 2 * math.log(1 + 9 * math.exp(-10)), places=5)
        self.assertEqual(model.model.icae.calls, [{"input_length": 4, "mask_length": 4, "cache": False}])

    def test_online_target_extraction_events_cover_both_return_paths(self):
        path = Path(__file__).resolve().parents[1] / "modules/gofa/gofa_modeling.py"
        cls = next(node for node in ast.parse(path.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == "GOFAMistralModel")
        method = next(node for node in cls.body
                      if isinstance(node, ast.FunctionDef) and node.name == "build_memory_text_kv_cache_item")
        for argument in method.args.args + ([method.args.kwarg] if method.args.kwarg else []):
            argument.annotation = None
        method.returns = None
        code = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
        namespace = {"torch": torch}
        exec(compile(code, str(path), "exec"), namespace)
        for text_length in (0, 2):
            marks = []
            model = SimpleNamespace(
                gofa_config=SimpleNamespace(mem_token=2), config=SimpleNamespace(output_attentions=False, num_hidden_layers=0),
                layers=[], gnn_start_layer=0,
                _per_query_detail_event_start=lambda name, tensor: marks.append(("start", name)) or 0,
                _per_query_detail_event_end=lambda token, tensor: marks.append(("end", token)),
            )
            result = namespace["build_memory_text_kv_cache_item"](model, torch.zeros(text_length + 2, 4), text_length)
            self.assertEqual(tuple(result["memory_state"].shape), (2, 4))
            self.assertEqual(marks, [("start", "prefix_transformer"), ("end", 0)])


if __name__ == "__main__":
    unittest.main()
