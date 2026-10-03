"""CPU checks for A2 integration, using small state dictionaries and fake caches."""
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from a2_eval.backends import backend_options
from a2_eval.common import canonical_hash
from a2_eval.data import finalize_sample
from a2_eval.runtime import (asset_identity, cache_identity, configure_cache_reads, persistent_items,
                             sample_to_graph, validate_compressor, validate_gnn_checkpoint)

try:
    import torch
    import numpy
except ImportError:
    torch = None


def scene_sample():
    return finalize_sample({
        "sample_id": "scene_graph:test:4", "task": "scene_graph", "dataset": "scene_graph", "split": "test",
        "node_texts": ["red object", "original question"], "edge_texts": ["has relationship"],
        "edge_index": [[0], [1]], "node_global_ids": ["scene_graph:record:4:node:0", "scene_graph:record:4:prompt"],
        "edge_global_ids": ["scene_graph:record:4:prompt_edge:0"], "question": "original question",
        "reference": "official answer", "output_node_index": 1, "influence_start_local": 1,
    })


class FakeCache:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.encoder_cache_enabled = True
        self.scheme_b_quant_enabled = False
        self.encoder_cache_namespace = "test-model-version"
        self.model = SimpleNamespace(training_args=SimpleNamespace(model_max_length=512))
        self.mem_tokens = [32001, 32002]
        self.read_count = 0

    def get_tokenizer(self):
        return lambda texts, **kwargs: {"input_ids": [list(text.encode()) for text in texts]}

    def _encoder_cache_key(self, ids):
        return canonical_hash(ids)

    def _encoder_cache_path(self, key):
        return str(self.directory / (key + ".pt"))

    def _load_encoder_memory_kv_cache_item(self, ids):
        self.read_count += 1
        key = self._encoder_cache_key(ids)
        return ({"payload": key} if Path(self._encoder_cache_path(key)).exists() else None), key


class CacheRuntimeTest(unittest.TestCase):
    def test_prepare_and_inspect_cli_preserve_configured_paths_and_sampling(self):
        from a2_eval.__main__ import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"task": "wikics", "data_root": str(root / "custom-data"),
                      "model_dir": str(root / "custom-tokenizer"), "samples": str(root / "requests.jsonl"),
                      "seed": 19, "split": "test", "hop": 2, "max_nodes_per_hop": 7,
                      "left_keep_length": 32}
            path = root / "config.json"
            path.write_text(json.dumps(config))
            with patch("a2_eval.data.prepare_dataset", return_value={}) as prepare, redirect_stdout(io.StringIO()):
                main(["prepare", "--config", str(path), "--limit", "2"])
            options, allow_download, overwrite = prepare.call_args.args
            self.assertEqual(options, dict(config, output=config["samples"], tokenizer=config["model_dir"], limit=2))
            self.assertFalse(allow_download)
            self.assertFalse(overwrite)
            with patch("a2_eval.data.inspect_dataset", return_value={}) as inspect, redirect_stdout(io.StringIO()):
                main(["inspect", "--config", str(path)])
            inspect.assert_called_once_with(config["samples"], config["model_dir"])

    def make_cache(self, directory):
        model = FakeCache(directory)
        samples = [scene_sample()]
        items, coverage = persistent_items(model, samples)
        for key in items:
            Path(model._encoder_cache_path(key)).write_bytes(b"small synthetic cache")
        return model, samples, items

    def test_output_node_key_excluded_even_when_global_ids_are_strings(self):
        with tempfile.TemporaryDirectory() as directory:
            model, samples, items = self.make_cache(directory)
            target_ids = list(samples[0]["node_texts"][1].encode()) + model.mem_tokens
            self.assertNotIn(model._encoder_cache_key(target_ids), items)
            self.assertEqual(len(items), 2)  # Only persistent neighbor + edge.
            configure_cache_reads(model, samples, "host_dram")
            with self.assertRaisesRegex(RuntimeError, "Unprepared cache item"):
                model._load_encoder_memory_kv_cache_item(target_ids)
            with self.assertRaisesRegex(RuntimeError, "cache write"):
                model._save_encoder_memory_kv_cache_item("anything", [], {})

    def test_host_dram_reuses_preloaded_payload_without_disk_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            model, samples, items = self.make_cache(directory)
            report = configure_cache_reads(model, samples, "host_dram")
            reads = model.read_count
            for ids in items.values():
                model._load_encoder_memory_kv_cache_item(ids)
            self.assertEqual(model.read_count, reads)
            self.assertEqual(report["storage"], "host_dram_unpinned")

    def test_disk_is_labeled_and_missing_cache_fails_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            model, samples, items = self.make_cache(directory)
            report = configure_cache_reads(model, samples, "disk")
            reads = model.read_count
            model._load_encoder_memory_kv_cache_item(next(iter(items.values())))
            self.assertEqual(model.read_count, reads + 1)
            self.assertIn("filesystem", report["storage"])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "cache missing"):
                configure_cache_reads(FakeCache(directory), [scene_sample()], "disk")

    def test_changed_neighbor_text_has_a_new_persistent_cache_key(self):
        with tempfile.TemporaryDirectory() as directory:
            model, samples, original = self.make_cache(directory)
            changed = scene_sample()
            changed["node_texts"][0] = "blue object"
            changed = finalize_sample(changed)
            updated, _ = persistent_items(model, [changed])
            self.assertNotEqual(set(original), set(updated))
            self.assertEqual(len(set(original) & set(updated)), 1)  # unchanged edge

    def test_content_hash_invalidates_model_compressor_checkpoint_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "model"
            base.mkdir()
            (base / "config.json").write_text("{}")
            (base / "tokenizer.model").write_bytes(b"tokenizer-a")
            (base / "model.safetensors").write_bytes(b"model-a")
            (root / "gnn.pth").write_bytes(b"gnn-a")
            (root / "mistral_7b_ft_icae.safetensors").write_bytes(b"compressor-a")
            cfg = {"model_dir": str(base), "checkpoint": str(root / "gnn.pth"), "checkpoint_dir": str(root)}
            previous = cache_identity(cfg, asset_identity(cfg))
            for path in (base / "model.safetensors", root / "mistral_7b_ft_icae.safetensors",
                         root / "gnn.pth", base / "tokenizer.model"):
                stat = path.stat()
                value = path.read_bytes()
                path.write_bytes(value[:-1] + b"b")  # Same size and restore mtime.
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                updated = cache_identity(cfg, asset_identity(cfg))
                self.assertNotEqual(previous, updated, str(path))
                previous = updated

    def test_backend_requests_cannot_silently_fall_back_or_mislabel_software(self):
        for args in (("GLIM", "M4KV2"), ("HEAT", "BF16-Full"), ("GPU-G", "W8A8-Full")):
            with self.assertRaises(NotImplementedError):
                backend_options(*args)
        with self.assertRaises(ValueError):
            backend_options("GPU-G", "BF16-Full", "software")
        native = backend_options("GPU-L", "M4KV2", "native")
        self.assertFalse(native["scheme_b_int_gemm"]["fallback_to_fake_quant"])
        self.assertFalse(native["scheme_b_quant_kv_attention"]["fallback_to_fp_attention"])
        software = backend_options("GPU-L", "M4KV2", "software")
        self.assertFalse(software["scheme_b_int_gemm"]["enabled"])
        self.assertFalse(software["scheme_b_quant_kv_attention"]["enabled"])
        self.assertTrue(software["scheme_b_weight_quant"]["fake_quant"])
        self.assertTrue(software["scheme_b_activation_quant"]["fake_quant"])


@unittest.skipIf(torch is None, "Optional CPU tensor checks require torch/numpy")
class TensorRuntimeTest(unittest.TestCase):
    def test_scene_global_ids_survive_graph_reconstruction(self):
        sample = scene_sample()
        graph = sample_to_graph(sample, "cpu")
        self.assertEqual(list(graph.node_ids), sample["node_global_ids"])
        self.assertEqual(graph.question_index.tolist(), [1])
        self.assertEqual(graph.target_index.tolist(), [1])
        self.assertEqual(graph.x.tolist(), sample["node_texts"])

    def gnn_model(self):
        layer = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
        base = SimpleNamespace(g_layers=layer)
        prefix = "model.icae.base_model.model.model.g_layers."
        return SimpleNamespace(
            model=SimpleNamespace(icae=SimpleNamespace(get_base_model=lambda: SimpleNamespace(model=base))),
            state_dict=lambda: {prefix + key: value for key, value in layer.state_dict().items()},
        )

    def test_validated_gnn_mapping_covers_raw_and_exact_full_keys(self):
        model = self.gnn_model()
        prefix = "model.icae.base_model.model.model.g_layers."
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.pth"
            for key in ("0.weight", prefix + "0.weight", "llm_model." + prefix + "0.weight"):
                torch.save({key: torch.ones(2, 2)}, path)
                strict = validate_gnn_checkpoint(model, path)
                self.assertTrue(torch.equal(strict["0.weight"], torch.ones(2, 2)))

    def test_unknown_gnn_prefix_and_conflicting_weights_fail(self):
        model = self.gnn_model()
        prefix = "model.icae.base_model.model.model.g_layers."
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.pth"
            torch.save({"unknown.g_layers.0.weight": torch.ones(2, 2)}, path)
            with self.assertRaises(ValueError):
                validate_gnn_checkpoint(model, path)
            torch.save({"0.weight": torch.ones(2, 2), prefix + "0.weight": torch.zeros(2, 2)}, path)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                validate_gnn_checkpoint(model, path)

    def test_partial_checkpoint_cannot_override_snapshotted_base_weights(self):
        model = self.gnn_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.pth"
            torch.save({"0.weight": torch.ones(2, 2), "model.icae.base_model.model.lm_head.weight": torch.ones(2, 2)}, path)
            with self.assertRaisesRegex(ValueError, "unsupported keys"):
                validate_gnn_checkpoint(model, path)
            torch.save({"0.weight": torch.ones(2, 2), "llm_model.0.weight": torch.zeros(2, 2)}, path)
            with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
                validate_gnn_checkpoint(model, path)

    def test_compressor_requires_all_adapter_and_memory_tensors_with_exact_shapes(self):
        try:
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("Compressor checks require safetensors")
        key = "icae.base_model.model.layers.0.q_proj.lora_A.encadapt.weight"
        expected = {key: torch.zeros(2, 4), "memory_token_embed.weight": torch.zeros(5, 4)}
        model = SimpleNamespace(model=SimpleNamespace(state_dict=lambda: expected))
        complete = {key.replace("encadapt", "default"): torch.ones(2, 4), "memory_token_embed.weight": torch.ones(5, 4)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.safetensors"
            save_file(complete, path)
            validate_compressor(model, path)
            save_file({key.replace("encadapt", "default"): torch.ones(2, 4)}, path)
            with self.assertRaisesRegex(ValueError, "memory_token_embed"):
                validate_compressor(model, path)
            broken = dict(complete)
            broken[key.replace("encadapt", "default")] = torch.ones(3, 4)
            save_file(broken, path)
            with self.assertRaisesRegex(ValueError, "lora_A.encadapt"):
                validate_compressor(model, path)

    def tiny_real_model(self):
        try:
            from transformers import MistralConfig
            from modules.gofa.gofa import GOFAMistralConfig
            from modules.gofa.gofa_modeling import GOFAMistralForCausalLM
        except ImportError as exc:
            self.skipTest(f"Tiny model checks require GOFA runtime dependencies: {exc}")
        config = MistralConfig(vocab_size=20, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                              num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                              attention_dropout=0.0)
        config._attn_implementation = "eager"
        gofa = GOFAMistralConfig(dim=8, num_layers=1, mem_token=2, head=2, dropout=0.0, llama_dtype=torch.float32)
        model = GOFAMistralForCausalLM(config, gofa).eval()
        return model

    def test_real_tiny_decoder_dynamic_cache_matches_full_causal_logits(self):
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(123)
            model = self.tiny_real_model()
            tokens = [3, 4, 5]
            output = model(inputs_embeds=model.get_input_embeddings()(torch.tensor([tokens])),
                           attention_mask=torch.ones(1, len(tokens)), use_cache=True)
            self.assertEqual(output.past_key_values.get_seq_length(), 3)
            for next_id in (6, 7, 8):
                tokens.append(next_id)
                output = model(inputs_embeds=model.get_input_embeddings()(torch.tensor([[next_id]])),
                               attention_mask=torch.ones(1, len(tokens)), past_key_values=output.past_key_values,
                               use_cache=True)
                full = model(inputs_embeds=model.get_input_embeddings()(torch.tensor([tokens])),
                             attention_mask=torch.ones(1, len(tokens)), use_cache=False)
                self.assertEqual(output.past_key_values.get_seq_length(), len(tokens))
                self.assertEqual(tuple(output.logits.shape), (1, 1, 20))
                torch.testing.assert_close(output.logits[:, -1], full.logits[:, -1], atol=1e-6, rtol=1e-5)

    def test_real_tiny_graph_full_and_memory_KV_paths_match(self):
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(123)
            model = self.tiny_real_model()
            # Nonzero gates ensure the test executes actual graph message updates.
            model.model.g_layers[0].attn_gate.fill_(0.25)
            model.model.g_layers[0].ff_gate.fill_(0.3)
            graph = SimpleNamespace(num_node_feat=2, node_map=torch.tensor([0, 1]), edge_map=torch.tensor([0, 0]),
                                    edge_index=torch.tensor([[0, 1], [1, 0]]))
            embeddings = model.get_input_embeddings()(torch.tensor([[3, 4, 18, 19], [5, 6, 18, 19], [7, 8, 18, 19]]))
            mask = torch.tensor([[False, False, True, True]] * 3)
            full = model(inputs_embeds=embeddings, graph=graph, mem_mask=mask, partial_grad=True, map_node=True,
                         output_hidden_states=True, use_cache=False).hidden_states[-1]
            boundary = model.model.forward_llm_prefix(inputs_embeds=embeddings, return_dict=True).last_hidden_state
            items = [model.model.build_memory_text_kv_cache_item(boundary[i], text_len=2, partial_grad=True)
                     for i in range(3)]
            cached, _ = model.model.forward_memory_with_text_kv(
                memory_states=torch.stack([item["memory_state"] for item in items]), text_kv_items=items,
                graph=graph, map_node=True,
            )
            torch.testing.assert_close(full[mask].reshape(3, 2, 8), cached, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
