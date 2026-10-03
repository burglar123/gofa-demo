"""Auditable handoff to the existing GOFA trace consumer, not a PIM simulator.

The repository exports GOFAQueryTraceExporter traces but contains no HEAT/GLIM
simulator. This module exports request identities and references those traces,
then validates externally supplied results. No PIM timings are estimated here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .reporting import MEMORY_FIELDS, _validate_record, write_json


TRACE_FORMAT = "gofa_a2_simulator_handoff_v1"
RESULT_FORMAT = "gofa_a2_simulator_results_v1"
TRACE_IDENTITY_FIELDS = (
    "sample_id", "input_hash", "subgraph_hash", "manifest_hash", "model_sha256",
    "checkpoint_sha256", "tokenizer_fingerprint", "precision", "kv_policy", "precision_execution",
)
IDENTITY_FIELDS = (
    "sample_id", "input_hash", "subgraph_hash", "manifest_hash", "task", "dataset", "split",
    "checkpoint_sha256", "model_sha256", "tokenizer_fingerprint", "precision", "precision_execution", "batch",
    "generation_mode", "requested_new_tokens", "generated_tokens", "kv_policy", "backend", "cache_storage", "run_id", "rep",
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request_identity(record):
    required = ("sample_id", "input_hash", "subgraph_hash", "manifest_hash", "task", "checkpoint_sha256", "model_sha256",
                "tokenizer_fingerprint", "precision", "batch", "generation_mode", "requested_new_tokens", "generated_tokens")
    missing = [field for field in required if record.get(field) is None]
    if missing:
        raise ValueError(f"Simulator handoff requires frozen request identity: {missing}")
    return {field: record.get(field) for field in IDENTITY_FIELDS}


def simulator_trace_id(record):
    return hashlib.sha256(_canonical(request_identity(record)).encode("utf-8")).hexdigest()


def _trace_reference(path, record):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Existing GOFA simulator trace is missing: {path}")
    trace = json.loads(path.read_text(encoding="utf-8"))
    if (trace.get("trace_format") != "gofa_query_trace"
            or not isinstance(trace.get("cache_item_inventory"), list)
            or not isinstance(trace.get("traffic_metadata"), dict)):
        raise ValueError(f"File is not a GOFAQueryTraceExporter trace: {path}")
    identity = trace.get("a2_request_identity")
    if not isinstance(identity, dict):
        raise ValueError(f"GOFA trace lacks A2 frozen request identity; generate it with the A2 trace command: {path}")
    mismatches = [field for field in TRACE_IDENTITY_FIELDS
                  if identity.get(field) is None or identity.get(field) != record.get(field)]
    if mismatches:
        raise ValueError(f"GOFA trace does not match frozen A2 request/model/precision: {mismatches}")
    return {"path": str(path), "sha256": _sha256(path), "graph_signature": trace.get("graph_signature"),
            "query_uid": trace.get("query_uid") or trace.get("query_id"), "a2_request_identity": identity}


def export_simulator_trace(records, path, *, trace_paths=None, metadata=None):
    """Export measured request boundaries plus immutable existing trace links.

    trace_paths maps sample_id (or simulator_trace_id for per-precision traces) to
    an existing GOFAQueryTraceExporter JSON. A missing link is explicitly pending;
    export succeeds so data/GPU collection does not depend on a simulator.
    """
    trace_paths = trace_paths or {}
    requests, seen = [], set()
    for record in records:
        _validate_record(record)
        if record.get("source") != "measured":
            continue
        trace_id = simulator_trace_id(record)
        if trace_id in seen:
            raise ValueError(f"Duplicate simulator request identity: {trace_id}")
        seen.add(trace_id)
        trace_path = trace_paths.get(trace_id) or trace_paths.get(str(record["sample_id"])) or record.get("gofa_trace_path")
        reference = _trace_reference(trace_path, record) if trace_path else None
        requests.append({
            "trace_id": trace_id, "identity": request_identity(record),
            "measured_backend": record["backend"], "cache_storage": record.get("cache_storage"),
            "measured_latency_ms": record.get("latency_ms", {}),
            "gofa_trace": reference,
            "status": "ready_for_external_simulator" if reference else "awaiting_existing_gofa_trace",
            "decoder_policy": "Keep existing GPU decoder mapping and measured autoregressive workload; no new PIM mapping.",
        })
    payload = {"format": TRACE_FORMAT, "metadata": metadata or {}, "requests": requests,
               "simulation_available": False,
               "reason": "This repository provides GOFA traces and a handoff interface, not a HEAT/GLIM simulator.",
               "timing_rules": ["Simulator must model dependencies/overlap; overlapping phase durations cannot be summed.",
                                "GPU low-bit timings are measured GPU results, never HEAT/GLIM/PIM latency.",
                                "Controlled L requires actual L autoregressive steps in the linked measured request."]}
    write_json(path, payload)
    return payload


def result_template(handoff):
    """Return a deliberately non-importable template; nulls are not estimates."""
    if isinstance(handoff, (str, Path)):
        handoff = json.loads(Path(handoff).read_text(encoding="utf-8"))
    if handoff.get("format") != TRACE_FORMAT:
        raise ValueError("Unsupported simulator handoff format")
    return {"format": RESULT_FORMAT, "results": [
        {"trace_id": row["trace_id"], "identity": row["identity"], "backend": "GLIM", "source": "hybrid",
         "simulator": {"name": None, "version": None, "config_sha256": None, "result_artifact": None,
                       "result_artifact_sha256": None},
         "gofa_trace_sha256": row["gofa_trace"]["sha256"] if row["gofa_trace"] else None,
         "decoder_policy": "reuse_measured_gpu", "timing_model": None, "latency_ms": {"request_total": None},
         "stage_partition": None, "note": "Fill from an actual existing simulator run; this placeholder is not a result."}
        for row in handoff["requests"]]}


def import_simulator_results(path, measured_records, *, handoff_path=None):
    """Validate simulator provenance and exact identity before merging results.

    Imported quality is inherited only when the caller's actual GPU evaluation
    used precisely the same quantization and token stream, recorded by identity.
    No latency is synthesized by adding GPU and PIM phase numbers here.
    """
    path = Path(path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != RESULT_FORMAT or not isinstance(payload.get("results"), list):
        raise ValueError(f"Expected {RESULT_FORMAT} document with results list")
    sources = {}
    for record in measured_records:
        if record.get("source") == "measured":
            trace_id = simulator_trace_id(record)
            if trace_id in sources:
                raise ValueError(f"Ambiguous measured simulator source: {trace_id}")
            sources[trace_id] = record
    handoff = None
    if handoff_path is not None:
        handoff = json.loads(Path(handoff_path).read_text(encoding="utf-8"))
        if handoff.get("format") != TRACE_FORMAT:
            raise ValueError("Invalid handoff format")
        handoff = {row["trace_id"]: row for row in handoff["requests"]}
    imported, seen = [], set()
    for result in payload["results"]:
        trace_id = result.get("trace_id")
        if trace_id not in sources:
            raise ValueError(f"Simulator result does not match a measured request: {trace_id}")
        source = sources[trace_id]
        if result.get("identity") != request_identity(source):
            raise ValueError(f"Simulator result changed frozen request/model/precision/L identity: {trace_id}")
        backend = result.get("backend")
        if backend not in {"HEAT", "GLIM"}:
            raise ValueError("Simulator backend must be HEAT or GLIM; GPU measurements cannot be renamed PIM")
        if (trace_id, backend) in seen:
            raise ValueError("Duplicate simulator result")
        seen.add((trace_id, backend))
        if result.get("source") not in {"simulated", "hybrid"}:
            raise ValueError("HEAT/GLIM result must explicitly say simulated or hybrid")
        provenance = result.get("simulator") or {}
        for field in ("name", "version", "config_sha256", "result_artifact", "result_artifact_sha256"):
            if not provenance.get(field):
                raise ValueError(f"Actual simulator provenance required: simulator.{field}")
        for field in ("config_sha256", "result_artifact_sha256"):
            digest = provenance[field]
            if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
                raise ValueError(f"simulator.{field} must be SHA-256")
        artifact = Path(provenance["result_artifact"]).expanduser()
        if not artifact.is_absolute():
            artifact = path.parent / artifact
        if not artifact.is_file() or _sha256(artifact) != provenance["result_artifact_sha256"]:
            raise ValueError("Simulator result artifact is missing or its SHA-256 does not match")
        if not result.get("timing_model"):
            raise ValueError("Simulator result must explain its end-to-end dependency/overlap timing model")
        if result.get("decoder_policy") != "reuse_measured_gpu":
            raise ValueError("A2 does not add decoder GPU–PIM mappings; require decoder_policy=reuse_measured_gpu")
        if result["source"] != "hybrid":
            raise ValueError("Reusing the measured GPU decoder with simulated PIM stages is source=hybrid")
        trace_hash = result.get("gofa_trace_sha256")
        if not isinstance(trace_hash, str) or len(trace_hash) != 64:
            raise ValueError("Simulator output must link the existing GOFA trace SHA-256")
        if handoff is not None:
            expected = handoff.get(trace_id)
            reference = expected.get("gofa_trace") if expected else None
            if not reference or reference["sha256"] != trace_hash:
                raise ValueError("Simulator result lacks the matching existing GOFA trace in its handoff")
            verified = _trace_reference(reference["path"], source)
            if verified["sha256"] != trace_hash:
                raise ValueError("Existing GOFA trace changed after handoff")
        else:
            trace_path = source.get("gofa_trace_path")
            if not trace_path or _trace_reference(trace_path, source)["sha256"] != trace_hash:
                raise ValueError("Provide handoff_path or measured gofa_trace_path to verify simulator trace linkage")
        latency = result.get("latency_ms") or {}
        if latency.get("request_total") is None or float(latency["request_total"]) <= 0:
            raise ValueError("Simulator result must provide a positive end-to-end request_total")
        output = dict(source)
        observations = ("latency_ms", "decode_step_ms", "stage_partition", "timing_notes", "kernel_counters") + MEMORY_FIELDS
        measured_observations = {field: output.pop(field) for field in observations if field in output}
        measured_observations.update({"source": "measured", "backend": source["backend"],
                                      "cache_storage": source.get("cache_storage"),
                                      "precision_execution": source.get("precision_execution")})
        output.update({"backend": backend, "source": result["source"], "latency_ms": latency,
                       "stage_partition": result.get("stage_partition"), **{field: None for field in MEMORY_FIELDS},
                       "observed_gpu_request": measured_observations,
                       "precision_execution": "simulated_encoder_measured_gpu_decoder; quality=" + str(source.get("precision_execution")),
                       "cache_storage": result.get("state_storage") or "simulator_config_unspecified",
                       "simulator": provenance, "simulator_trace_id": trace_id,
                       "gofa_trace_sha256": trace_hash, "decoder_policy": result["decoder_policy"],
                       "timing_model": result["timing_model"], "simulator_import_path": str(path),
                       "quality_execution": f"Inherited actual GPU quality from {source['backend']}; identical frozen model/precision/request/token stream"})
        _validate_record(output)
        imported.append(output)
    return imported
