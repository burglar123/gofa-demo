"""A2 quality, aggregation and plotting, independent of the GPU/model runtime.

All latency values are milliseconds. Null means unavailable; it never means zero.
Repeated timing runs collapse to a median per request before population statistics.
Quality is counted once per request and PPL is exp(sum NLL / sum valid tokens).
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable


GROUP_FIELDS = (
    "task", "dataset", "split", "manifest_hash", "checkpoint_sha256", "model_sha256",
    "tokenizer_fingerprint", "precision", "precision_execution", "backend",
    "batch", "generation_mode", "requested_new_tokens", "kv_policy",
    "cache_storage", "source",
)
REQUEST_FIELDS = ("sample_id", "input_hash", "subgraph_hash")
LATENCY_FIELDS = (
    "request_total", "ttft", "online_semantic", "transformer", "gnn",
    "state_load_total", "state_load_exposed", "quant_dequant",
    "decoder_prefill", "decode", "other_preparation",
)
MEMORY_FIELDS = ("peak_gpu_memory_bytes", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")
QUALITY_DEFINITION = {
    "scene_graph": "Official TAGLAS get_evaluator('scene_graph', task_type='QA'); "
    "TextAccuracy search: lowercase; remove pad/BOS/EOS, punctuation and articles "
    "a/an/the; collapse whitespace; normalized short reference_label is a substring "
    "of normalized prediction (not word-boundary or entire-answer exact match).",
    "rouge_l": "rouge-score rougeL F-measure, use_stemmer=False, [0,1], full reference suffix.",
    "ppl": "exp(total suffix NLL / total valid suffix token count), each request once; "
    "exclude prefix, memory and padding; EOS excluded by the suffix-only mask.",
    "generated_tokens": "Actual autoregressive output token IDs; includes terminal EOS "
    "when generated. Input and memory tokens are excluded.",
}


def evaluate_text_prediction(task, prediction, reference, *, reference_label=None):
    """Use TAGLAS itself for QA. No local approximation of its matcher is used."""
    if task in {"scene_graph", "scene_graph_qa", "scenegraphs"}:
        if reference_label is None:
            raise ValueError("SceneGraphs evaluation requires the official short reference_label")
        try:
            from TAGLAS import get_evaluator
        except ImportError as exc:
            raise RuntimeError("Official SceneGraphs QA evaluation requires TAGLAS and its dependencies") from exc
        name, evaluator = get_evaluator("scene_graph", task_type="QA")
        evaluator.update([str(prediction)], [str(reference_label)])
        score = evaluator.compute()
        return {"qa_score": float(score.item() if hasattr(score, "item") else score),
                "qa_evaluator": f"TAGLAS.{name}", "qa_reference": str(reference_label)}
    if task not in {"cora", "cora_completion", "wikics", "wikics_completion"}:
        raise ValueError(f"Unsupported A2 quality task: {task}")
    try:
        from rouge_score.rouge_scorer import RougeScorer
    except ImportError as exc:
        raise RuntimeError("Completion ROUGE-L requires pip install rouge-score==0.1.2") from exc
    score = RougeScorer(["rougeL"], use_stemmer=False).score(str(reference), str(prediction))["rougeL"]
    return {"rouge_l": float(score.fmeasure)}


def _number(value, *, field="value", nonnegative=True):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric, not boolean")
    number = float(value)
    if not math.isfinite(number) or (nonnegative and number < 0):
        raise ValueError(f"Invalid {field}: {value!r}")
    return number


def percentile(values, probability):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def statistics_or_null(values):
    values = [float(value) for value in values if value is not None]
    return {"count": len(values), "mean": statistics.fmean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "p90": percentile(values, 0.9)}


def _key(record, fields):
    return tuple(json.dumps(record.get(field), sort_keys=True) for field in fields)


def _validate_record(record):
    if record.get("generation_mode") not in {"natural", "controlled"}:
        raise ValueError("generation_mode must be natural or controlled")
    if record.get("source") not in {"measured", "simulated", "hybrid"}:
        raise ValueError("Every performance record needs source=measured/simulated/hybrid")
    if not record.get("sample_id"):
        raise ValueError("Missing sample_id")
    if record.get("generation_mode") == "controlled":
        requested = record.get("requested_new_tokens")
        if requested is None or int(requested) <= 0 or int(record.get("generated_tokens", -1)) != int(requested):
            raise ValueError("Controlled performance requires exactly requested_new_tokens actual generated tokens")
        if any(record.get("quality", {}).get(key) is not None for key in ("qa_score", "rouge_l", "nll_sum", "nll_tokens")):
            raise ValueError("Controlled-length outputs cannot supply natural-generation quality")
    for field, value in record.get("latency_ms", {}).items():
        _number(value, field=f"latency_ms.{field}")
    for field in ("generated_tokens", "reference_tokens"):
        value = _number(record.get(field), field=field)
        if value is not None and value != int(value):
            raise ValueError(f"{field} must be an integer")
    quality = record.get("quality", {})
    for field in ("qa_score", "rouge_l"):
        score = _number(quality.get(field), field=field)
        if score is not None and score > 1:
            raise ValueError(f"{field} must be in [0, 1]")
    nll, tokens = quality.get("nll_sum"), quality.get("nll_tokens")
    if (nll is None) != (tokens is None):
        raise ValueError("nll_sum and nll_tokens must both be present or both null")
    if nll is not None:
        _number(nll, field="nll_sum")
        count = _number(tokens, field="nll_tokens")
        if count != int(count) or (count == 0 and float(nll) != 0):
            raise ValueError("NLL requires integer valid-token count and zero NLL for zero tokens")
    # This is an explicit, caller-derived disjoint critical-path partition only.
    partition = record.get("stage_partition")
    if partition is not None:
        total = _number(record.get("latency_ms", {}).get("request_total"), field="request_total")
        if not isinstance(partition, dict) or not partition or total is None:
            raise ValueError("stage_partition requires a nonempty map and request_total")
        parts = [_number(value, field=f"stage_partition.{name}") for name, value in partition.items()]
        if any(value is None for value in parts) or not math.isclose(sum(parts), total, rel_tol=0.001, abs_tol=0.01):
            raise ValueError("Disjoint stage_partition must sum to measured request_total (0.1% tolerance)")


def collapse_repetitions(records: Iterable[dict]) -> list[dict]:
    """Median timing per frozen request; reject inconsistent repeated generations."""
    grouped = defaultdict(list)
    for record in records:
        _validate_record(record)
        grouped[_key(record, GROUP_FIELDS + REQUEST_FIELDS)].append(record)
    collapsed = []
    for rows in grouped.values():
        first = rows[0]
        reps = [(row.get("run_id"), row.get("rep", 0)) for row in rows]
        if len(reps) != len(set(reps)):
            raise ValueError(f"Duplicate timing repetition for {first['sample_id']}")
        deterministic = ("prediction", "reference", "reference_label", "generated_tokens",
                         "reference_tokens", "includes_eos", "stop_reason", "truncated", "quality")
        for field in deterministic:
            if any(row.get(field) != first.get(field) for row in rows[1:]):
                raise ValueError(f"Repeated greedy request differs in {field}: {first['sample_id']}")
        output = dict(first)
        output["repetition_count"] = len(rows)
        fields = set(LATENCY_FIELDS).union(*(row.get("latency_ms", {}).keys() for row in rows))
        output["latency_ms"] = {
            field: statistics.median(values) if len(values) == len(rows) else None
            for field in fields
            for values in [[row.get("latency_ms", {}).get(field) for row in rows
                            if row.get("latency_ms", {}).get(field) is not None]]
        }
        for field in MEMORY_FIELDS:
            peaks = [row.get(field) for row in rows if row.get(field) is not None]
            output[field] = max(peaks) if peaks else None
        # Median component values need not partition median total. Preserve a partition
        # only from the representative observed repetition nearest the median total.
        if any(row.get("stage_partition") is not None for row in rows):
            total = output["latency_ms"].get("request_total")
            available = [row for row in rows if row.get("stage_partition") is not None]
            representative = min(available, key=lambda row: abs(row["latency_ms"]["request_total"] - total)) if total is not None else None
            matches_median = representative is not None and math.isclose(representative["latency_ms"]["request_total"], total, rel_tol=0.001, abs_tol=0.01)
            output["stage_partition"] = representative.get("stage_partition") if matches_median else None
            output["partition_note"] = "Observed repetition at median total" if matches_median else "No observed disjoint partition for median total; total remains unpartitioned"
        collapsed.append(output)
    return collapsed


def summarize_records(records: Iterable[dict]) -> list[dict]:
    collapsed = collapse_repetitions(records)
    groups = defaultdict(list)
    for record in collapsed:
        groups[_key(record, GROUP_FIELDS)].append(record)
    summaries = []
    for rows in groups.values():
        first = rows[0]
        summary = {field: first.get(field) for field in GROUP_FIELDS}
        summary.update({"sample_count": len(rows), "timing_row_count": sum(row["repetition_count"] for row in rows)})
        for name, values in (("generated_tokens", [row.get("generated_tokens") for row in rows]),
                             ("reference_tokens", [row.get("reference_tokens") for row in rows])):
            summary.update({f"{name}_{key}": value for key, value in statistics_or_null(values).items()})
        truncations = [bool(row["truncated"]) for row in rows if row.get("truncated") is not None]
        summary["truncation_fraction"] = statistics.fmean(truncations) if truncations else None
        for metric in ("qa_score", "rouge_l"):
            stats = statistics_or_null([row.get("quality", {}).get(metric) for row in rows])
            summary[metric], summary[f"{metric}_count"] = stats["mean"], stats["count"]
        nll_rows = [row["quality"] for row in rows if row.get("quality", {}).get("nll_sum") is not None]
        nll_sum = sum(float(row["nll_sum"]) for row in nll_rows) if nll_rows else None
        nll_tokens = sum(int(row["nll_tokens"]) for row in nll_rows) if nll_rows else None
        mean_nll = nll_sum / nll_tokens if nll_tokens else None
        summary.update({"nll_sum": nll_sum, "nll_tokens": nll_tokens, "nll_sample_count": len(nll_rows),
                        "nll_per_token": mean_nll, "ppl": math.exp(mean_nll) if mean_nll is not None and mean_nll < 709 else None,
                        "ppl_status": "overflow" if mean_nll is not None and mean_nll >= 709 else ("available" if mean_nll is not None else "unavailable")})
        fields = set(LATENCY_FIELDS).union(*(row["latency_ms"].keys() for row in rows))
        for field in sorted(fields):
            summary.update({f"latency_{field}_ms_{key}": value for key, value in statistics_or_null([row["latency_ms"].get(field) for row in rows]).items()})
        for field in MEMORY_FIELDS:
            peaks = [row[field] for row in rows if row.get(field) is not None]
            summary[field] = max(peaks) if peaks else None
        summaries.append(summary)
    return summaries


def _csv_value(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value


def _execution_label(value):
    text = str(value or "unspecified")
    if "simulated_encoder" in text:
        return "hybrid; FQ quality" if "software" in text else "hybrid"
    if "software" in text or "fake" in text:
        return "software FQ / BF16"
    if "suffix_int8" in text:
        return "partial native INT8"
    if text == "native_bf16":
        return "native BF16"
    return text


def write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: _csv_value(value) for key, value in row.items()} for row in rows)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_reports(records, out_dir, metadata=None):
    """Write per-request JSONL/CSV, population summary and explicit availability."""
    records = list(records)
    summaries = summarize_records(records)  # Validate before modifying the destination.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_csv(out_dir / "requests.csv", records)
    write_csv(out_dir / "summary.csv", summaries)
    write_csv(out_dir / "natural_summary.csv", [row for row in summaries if row["generation_mode"] == "natural"])
    run_metadata = dict(metadata or {})
    run_metadata.update({"report_schema": "gofa_a2_report_v1", "quality_definitions": QUALITY_DEFINITION,
                         "aggregation": "median per repeated request; population mean/median/P90; quality once per request",
                         "latency_note": "Overlapping phase durations are independent observations; never sum them for total latency."})
    write_json(out_dir / "report_metadata.json", run_metadata)
    availability = {backend: {"available": any(row.get("backend") == backend for row in records),
                              "reason": None if any(row.get("backend") == backend for row in records) else "No imported simulator result; missing is not zero"}
                    for backend in ("HEAT", "GLIM")}
    write_json(out_dir / "simulation_availability.json", availability)
    return summaries


def controlled_speedups(records, baselines=("GPU-G", "HEAT")):
    """Paired ratio of total means, requiring identical frozen requests at all L.

    Quality precision may differ between architectures; checkpoint, tokenizer,
    input, graph, manifest, batch and decode workload must match exactly.
    """
    rows = [row for row in collapse_repetitions(records) if row["generation_mode"] == "controlled"]
    scope_fields = ("task", "dataset", "split", "manifest_hash", "checkpoint_sha256", "model_sha256", "tokenizer_fingerprint", "batch")
    scopes = defaultdict(list)
    for row in rows:
        if any(row.get(field) is None for field in scope_fields + REQUEST_FIELDS):
            raise ValueError("Controlled comparison requires complete frozen-input and model fingerprints")
        scopes[_key(row, scope_fields)].append(row)
    points, omissions = [], []
    for scope_rows in scopes.values():
        series = defaultdict(dict)
        for row in scope_rows:
            series_key = _key(row, ("backend", "precision", "precision_execution", "kv_policy", "source"))
            length = int(row["requested_new_tokens"])
            requests = series[series_key].setdefault(length, {})
            request_key = _key(row, REQUEST_FIELDS)
            if request_key in requests:
                raise ValueError("Ambiguous controlled comparison: multiple cache/runtime variants for one series")
            requests[request_key] = row
        valid = {}
        for series_key, by_length in series.items():
            sets = [set(requests) for requests in by_length.values()]
            if any(keys != sets[0] for keys in sets[1:]):
                raise ValueError("Length sweep request population changed between L points")
            valid[series_key] = by_length
        for baseline in baselines:
            references = [(key, data) for key, data in valid.items() if json.loads(key[0]) == baseline]
            if not references:
                omissions.append({"task": scope_rows[0]["task"], "baseline": baseline, "reason": "baseline unavailable; no zero-valued curve"})
            for base_key, base_lengths in references:
                for candidate_key, candidate_lengths in valid.items():
                    if candidate_key == base_key:
                        continue
                    for length, base_requests in sorted(base_lengths.items()):
                        candidate_requests = candidate_lengths.get(length)
                        if candidate_requests is None or set(candidate_requests) != set(base_requests):
                            omissions.append({"task": scope_rows[0]["task"], "baseline": baseline, "length": length,
                                              "backend": json.loads(candidate_key[0]), "reason": "missing or different frozen request population"})
                            continue
                        base_times = [row["latency_ms"].get("request_total") for row in base_requests.values()]
                        candidate_times = [row["latency_ms"].get("request_total") for row in candidate_requests.values()]
                        if any(value is None or value <= 0 for value in base_times + candidate_times):
                            omissions.append({"baseline": baseline, "length": length, "reason": "missing/nonpositive request total"})
                            continue
                        first = next(iter(candidate_requests.values()))
                        points.append({**{field: first.get(field) for field in scope_fields}, "baseline": baseline,
                                       "baseline_precision": json.loads(base_key[1]), "baseline_source": json.loads(base_key[4]),
                                       "backend": first["backend"], "precision": first.get("precision"),
                                       "precision_execution": first.get("precision_execution"), "source": first["source"],
                                       "requested_new_tokens": length, "sample_count": len(base_requests),
                                       "baseline_mean_ms": statistics.fmean(base_times), "candidate_mean_ms": statistics.fmean(candidate_times),
                                       "speedup": statistics.fmean(base_times) / statistics.fmean(candidate_times)})
    return points, omissions


def plot_reports(records, out_dir):
    """Generate publication-exportable PNG/PDF plots without inventing missing data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = list(records)
    rows = collapse_repetitions(records)
    summaries = summarize_records(records)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})
    paths = []

    def save(fig, stem):
        for extension in ("png", "pdf"):
            path = out_dir / f"{stem}.{extension}"
            fig.savefig(path, dpi=220)
            paths.append(str(path))
        plt.close(fig)

    natural = [row for row in summaries if row["generation_mode"] == "natural"]
    if natural:
        columns = ("task", "backend", "precision", "precision_execution", "source", "sample_count", "qa_score", "rouge_l", "ppl",
                   "generated_tokens_mean", "generated_tokens_median", "generated_tokens_p90", "truncation_fraction", "latency_request_total_ms_mean")
        labels = ("Task", "Backend", "Precision", "Execution", "Source", "N", "QA", "ROUGE-L", "PPL", "Len mean", "Len P50", "Len P90", "Trunc.", "Total ms")
        fig, ax = plt.subplots(figsize=(19, max(2, 0.35 * (len(natural) + 2))))
        ax.axis("off")
        display = lambda value: "—" if value is None else (f"{value:.3g}" if isinstance(value, float) else str(value))
        table = ax.table(cellText=[[_execution_label(row.get(key)) if key == "precision_execution" else display(row.get(key)) for key in columns] for row in natural], colLabels=labels, loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.4)
        ax.set_title("Natural generation: quality and actual output lengths")
        save(fig, "natural_summary")

    groups = defaultdict(list)
    for row in rows:
        groups[_key(row, GROUP_FIELDS)].append(row)
    latency_groups = [(key, group) for key, group in groups.items() if all(row["latency_ms"].get("request_total") is not None for row in group)]
    # A combined report prioritizes natural-generation latency. Controlled totals
    # remain in summary.csv and their same-workload speedup plot, not mixed on the
    # same absolute-latency axis with natural workloads.
    if any(group[0]["generation_mode"] == "natural" for _, group in latency_groups):
        latency_groups = [(key, group) for key, group in latency_groups if group[0]["generation_mode"] == "natural"]
    if latency_groups:
        fig, ax = plt.subplots(figsize=(max(7, len(latency_groups) * 1.1), 5))
        labels = []
        drawn, colors = set(), {}
        maximum_total = max(statistics.fmean(row["latency_ms"]["request_total"] for row in group) for _, group in latency_groups)
        for x, (_, group) in enumerate(latency_groups):
            first = group[0]
            length_label = "cap" if first["generation_mode"] == "natural" else "L"
            labels.append(f"{first['task']}\n{first['backend']} / {first.get('precision')} ({first['source']})\n{_execution_label(first.get('precision_execution'))}; {first['generation_mode']} {length_label}={first.get('requested_new_tokens')}")
            partitions = [row.get("stage_partition") for row in group]
            if all(partitions):
                names = sorted(set().union(*(partition.keys() for partition in partitions)))
                if any(set(partition) != set(names) for partition in partitions):
                    raise ValueError("Disjoint stage partitions differ across requests")
                values = {name: statistics.fmean(partition[name] for partition in partitions) for name in names}
            else:
                values = {"Unpartitioned request total": statistics.fmean(row["latency_ms"]["request_total"] for row in group)}
            bottom, total = 0, sum(values.values())
            for name, value in values.items():
                if name not in colors:
                    colors[name] = plt.get_cmap("tab20")(len(colors) % 20)
                ax.bar(x, value, bottom=bottom, color=colors[name], label=name if name not in drawn else None)
                drawn.add(name)
                if total and value / total >= 0.04 and value / maximum_total >= 0.03:
                    ax.text(x, bottom + value / 2, f"{100 * value / total:.0f}%", ha="center", va="center", fontsize=8)
                bottom += value
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
        ax.set_ylabel("Absolute latency (ms)")
        ax.set_title("End-to-end latency; only verified disjoint critical-path stages are stacked")
        ax.legend(fontsize=8)
        save(fig, "absolute_latency")

    natural_rows = [row for row in rows if row["generation_mode"] == "natural" and row.get("generated_tokens") is not None]
    if natural_rows:
        fig, ax = plt.subplots(figsize=(8, 5))
        populations = defaultdict(list)
        for row in natural_rows:
            populations[_key(row, GROUP_FIELDS)].append(row)
        for group in populations.values():
            first = group[0]
            label = f"{first['task']} / {first['backend']} / {first.get('precision')} / {_execution_label(first.get('precision_execution'))} / cap={first.get('requested_new_tokens')} / {str(first.get('checkpoint_sha256'))[:8]}"
            lengths = [row["generated_tokens"] for row in group]
            lengths = sorted(lengths)
            ax.step(lengths, [(i + 1) / len(lengths) for i in range(len(lengths))], where="post", label=label)
        ax.set(xlabel="Actual generated token IDs (terminal EOS included)", ylabel="Cumulative fraction", ylim=(0, 1.02), title="Natural generation output-length distribution")
        ax.legend(fontsize=7)
        save(fig, "output_length_distribution")

    points, omissions = controlled_speedups(records)
    write_csv(out_dir / "controlled_speedups.csv", points)
    write_json(out_dir / "plot_omissions.json", omissions)
    if points:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), squeeze=False)
        for ax, baseline in zip(axes[0], ("GPU-G", "HEAT")):
            populations = defaultdict(list)
            for point in points:
                if point["baseline"] == baseline:
                    identity = _key(point, ("task", "dataset", "split", "manifest_hash", "checkpoint_sha256", "model_sha256", "tokenizer_fingerprint", "batch", "backend", "precision", "precision_execution", "source", "baseline_precision", "baseline_source"))
                    populations[identity].append(point)
            for entries in populations.values():
                first = entries[0]
                label = f"{first['task']} / {first['backend']} / {first['precision']} ({first['source']}, {_execution_label(first.get('precision_execution'))}); base {first['baseline_precision']}"
                entries.sort(key=lambda point: point["requested_new_tokens"])
                ax.plot([point["requested_new_tokens"] for point in entries], [point["speedup"] for point in entries], marker="o", label=label)
            if populations:
                ax.legend(fontsize=7)
                ax.axhline(1, color="0.6", linewidth=0.8, linestyle="--")
            else:
                ax.text(0.5, 0.5, "No matched baseline results", transform=ax.transAxes, ha="center")
                ax.axis("off")
            ax.set(xlabel="Controlled autoregressive new tokens L", ylabel=f"End-to-end speedup vs {baseline}", title=f"Same requests and L: {baseline}")
        save(fig, "controlled_speedups")
    return paths
