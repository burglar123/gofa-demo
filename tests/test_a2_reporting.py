"""Small CPU tests of A2 statistical invariants and simulator provenance."""

import copy
import hashlib
import json
import math
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from a2_eval.reporting import (
    collapse_repetitions, controlled_speedups, evaluate_text_prediction,
    plot_reports, summarize_records, write_reports,
)
from a2_eval.simulator import (
    TRACE_IDENTITY_FIELDS, export_simulator_trace, import_simulator_results, result_template, simulator_trace_id,
)


def record(sample_id="a", **changes):
    row = {
        "sample_id": sample_id, "input_hash": "input-" + sample_id, "subgraph_hash": "graph-" + sample_id,
        "task": "wikics", "dataset": "wikics", "split": "test", "manifest_hash": "manifest",
        "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64, "tokenizer_fingerprint": "tokenizer", "precision": "BF16-Full",
        "precision_execution": "native_bf16", "backend": "GPU-G", "batch": 1,
        "generation_mode": "natural", "requested_new_tokens": 128, "generated_tokens": 10,
        "reference_tokens": 3, "includes_eos": True, "stop_reason": "eos", "truncated": False,
        "prediction": "an example", "reference": "the example", "quality": {"rouge_l": 0.5, "nll_sum": 6.0, "nll_tokens": 3},
        "latency_ms": {"request_total": 100.0, "ttft": 10.0, "state_load_total": None, "state_load_exposed": None},
        "source": "measured", "rep": 0, "run_id": "test", "kv_policy": "target_1hop", "cache_storage": "none",
    }
    row.update(changes)
    return row


def controlled(sample_id="a", length=8, backend="GPU-G", total=100, **changes):
    return record(sample_id, backend=backend, generation_mode="controlled", requested_new_tokens=length,
                  generated_tokens=length, stop_reason="controlled_length", truncated=False, quality={},
                  latency_ms={"request_total": total}, **changes)


class A2ReportingTests(unittest.TestCase):
    def test_ppl_token_weighting_quality_not_repeated(self):
        first = record()
        repeat = record(rep=1, latency_ms={"request_total": 120.0})
        second = record("b", generated_tokens=40, reference_tokens=1,
                        quality={"nll_sum": 4.0, "nll_tokens": 1, "rouge_l": 1.0})
        summary = summarize_records([first, repeat, second])[0]
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["timing_row_count"], 3)
        self.assertEqual(summary["nll_sum"], 10)
        self.assertEqual(summary["nll_tokens"], 4)
        self.assertAlmostEqual(summary["ppl"], math.exp(2.5))
        self.assertEqual(summary["generated_tokens_mean"], 25)
        self.assertEqual(summary["generated_tokens_median"], 25)
        self.assertEqual(summary["generated_tokens_p90"], 37)
        self.assertEqual(summary["latency_request_total_ms_mean"], 105)
        self.assertEqual(summary["rouge_l"], 0.75)
        self.assertIsNone(summary["latency_state_load_exposed_ms_mean"])

    def test_incomplete_timing_repeats_do_not_turn_missing_into_zero(self):
        row = collapse_repetitions([record(), record(rep=1, latency_ms={})])[0]
        self.assertIsNone(row["latency_ms"]["request_total"])

    def test_repetitions_reject_changed_output_or_duplicate_rep(self):
        with self.assertRaisesRegex(ValueError, "differs in generated_tokens"):
            summarize_records([record(), record(rep=1, generated_tokens=11)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize_records([record(), record()])

    def test_controlled_generation_quality_and_exact_work(self):
        with self.assertRaisesRegex(ValueError, "exactly"):
            summarize_records([record(generation_mode="controlled")])
        with self.assertRaisesRegex(ValueError, "cannot supply"):
            summarize_records([record(generation_mode="controlled", generated_tokens=128)])
        self.assertIsNone(summarize_records([controlled()])[0]["ppl"])

    def test_partition_cannot_sum_overlapping_spans(self):
        with self.assertRaisesRegex(ValueError, "sum"):
            summarize_records([record(stage_partition={"encoder": 80, "overlapping_copy": 60})])
        summary = summarize_records([record(latency_ms={"request_total": 100, "transformer": 80, "state_load_total": 60})])[0]
        self.assertEqual(summary["latency_request_total_ms_mean"], 100)

    def test_same_workload_speedups_exclude_natural_and_missing_heat(self):
        rows = [record()]
        for length in (8, 32):
            rows.extend([controlled(length=length), controlled(length=length, backend="GPU-L", total=50)])
        points, omissions = controlled_speedups(rows)
        self.assertEqual(len(points), 2)
        self.assertTrue(all(point["speedup"] == 2 for point in points))
        self.assertTrue(any(item["baseline"] == "HEAT" for item in omissions))

    def test_changed_sweep_population_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "population changed"):
            controlled_speedups([controlled(length=8), controlled("b", length=32)])

    def test_changed_checkpoint_never_compared(self):
        points, _ = controlled_speedups([controlled(), controlled(backend="GPU-L", checkpoint_sha256="b" * 64)])
        self.assertEqual(points, [])

    def test_official_scene_evaluator_receives_short_label(self):
        observed = {}
        class Metric:
            def update(self, predictions, targets):
                observed.update(predictions=predictions, targets=targets)
            def compute(self):
                return 1.0
        def get_evaluator(name, task_type):
            observed.update(name=name, task_type=task_type)
            return "text_accuracy", Metric()
        with patch.dict("sys.modules", {"TAGLAS": types.SimpleNamespace(get_evaluator=get_evaluator)}):
            result = evaluate_text_prediction("scene_graph", "On the left", "The object is on the left.", reference_label="left")
        self.assertEqual(result["qa_score"], 1.0)
        self.assertEqual(observed["targets"], ["left"])
        self.assertEqual(observed["task_type"], "QA")
        with self.assertRaisesRegex(ValueError, "short reference_label"):
            evaluate_text_prediction("scene_graph", "left", "full answer")

    def test_rouge_and_report_plots_small_cpu(self):
        self.assertEqual(evaluate_text_prediction("wikics", "same words", "same words")["rouge_l"], 1.0)
        self.assertEqual(evaluate_text_prediction("cora", "", "words")["rouge_l"], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            write_reports([record()], tmp, {"git_commit": "test"})
            availability = json.loads((Path(tmp) / "simulation_availability.json").read_text())
            self.assertFalse(availability["HEAT"]["available"])
            self.assertIn('"state_load_exposed": null', (Path(tmp) / "requests.jsonl").read_text())
            files = plot_reports([record()], tmp)
            self.assertTrue(any(path.endswith("output_length_distribution.pdf") for path in files))
            self.assertTrue(all(Path(path).stat().st_size > 100 for path in files))


class A2SimulatorTests(unittest.TestCase):
    def test_missing_simulator_remains_explicitly_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = export_simulator_trace([record()], Path(tmp) / "handoff.json")
            self.assertFalse(payload["simulation_available"])
            self.assertIsNone(payload["requests"][0]["gofa_trace"])
            template = result_template(payload)
            self.assertIsNone(template["results"][0]["latency_ms"]["request_total"])
            output = Path(tmp) / "template.json"
            output.write_text(json.dumps(template))
            with self.assertRaisesRegex(ValueError, "provenance"):
                import_simulator_results(output, [record()])

    def _result_fixture(self, tmp):
        root = Path(tmp)
        trace = root / "query.json"
        source = record(gofa_trace_path=str(trace), decode_step_ms=[1.0, 2.0], peak_gpu_allocated_bytes=4096)
        trace.write_text(json.dumps({"trace_format": "gofa_query_trace", "cache_item_inventory": [], "traffic_metadata": {},
                                     "a2_request_identity": {field: source[field] for field in TRACE_IDENTITY_FIELDS}}))
        handoff_path = root / "handoff.json"
        handoff = export_simulator_trace([source], handoff_path)
        result = result_template(handoff)
        artifact = root / "actual_external_simulator_output.txt"
        artifact.write_text("TEST FIXTURE ONLY; not a real performance measurement")
        row = result["results"][0]
        row["simulator"] = {"name": "test-only simulator fixture", "version": "test",
                            "config_sha256": "f" * 64, "result_artifact": artifact.name,
                            "result_artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
        row["timing_model"] = "Test fixture: explicit dependency scheduled total; no inferred additive model."
        row["latency_ms"] = {"request_total": 75.0, "state_load_exposed": None}
        path = root / "result.json"
        path.write_text(json.dumps(result))
        return source, result, path, handoff_path

    def test_backend_is_part_of_simulator_identity(self):
        self.assertNotEqual(simulator_trace_id(record()), simulator_trace_id(record(backend="GPU-R")))

    def test_import_requires_matching_model_trace_artifact_and_hybrid_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, result, path, handoff = self._result_fixture(tmp)
            imported = import_simulator_results(path, [source], handoff_path=handoff)
            self.assertEqual(imported[0]["backend"], "GLIM")
            self.assertEqual(imported[0]["source"], "hybrid")
            self.assertIsNone(imported[0]["latency_ms"]["state_load_exposed"])
            self.assertNotIn("decode_step_ms", imported[0])
            self.assertIsNone(imported[0]["peak_gpu_allocated_bytes"])
            self.assertEqual(imported[0]["observed_gpu_request"]["decode_step_ms"], [1.0, 2.0])
            for field, value, message in (("identity", {"sample_id": "wrong"}, "identity"),
                                          ("gofa_trace_sha256", "0" * 64, "trace"),
                                          ("source", "measured", "simulated or hybrid"),
                                          ("decoder_policy", "new_pim_decoder", "does not add")):
                broken = copy.deepcopy(result)
                broken["results"][0][field] = value
                path.write_text(json.dumps(broken))
                with self.assertRaisesRegex(ValueError, message):
                    import_simulator_results(path, [source], handoff_path=handoff)

    def test_result_artifact_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, _, path, handoff = self._result_fixture(tmp)
            (Path(tmp) / "actual_external_simulator_output.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                import_simulator_results(path, [source], handoff_path=handoff)

    def test_wrong_sample_trace_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, _, _, _ = self._result_fixture(tmp)
            wrong = dict(source, input_hash="different input")
            with self.assertRaisesRegex(ValueError, "does not match"):
                export_simulator_trace([wrong], Path(tmp) / "bad_handoff.json")

    def test_legacy_trace_requires_a2_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "legacy.json"
            trace.write_text(json.dumps({"trace_format": "gofa_query_trace", "cache_item_inventory": [], "traffic_metadata": {}}))
            with self.assertRaisesRegex(ValueError, "A2 trace command"):
                export_simulator_trace([record(gofa_trace_path=str(trace))], Path(tmp) / "handoff.json")


if __name__ == "__main__":
    unittest.main()
