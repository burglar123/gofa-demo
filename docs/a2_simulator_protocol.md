# A2 simulator handoff and result contract

The repository has `modules/gofa/query_trace.py::GOFAQueryTraceExporter` and
`scripts/package_large_simulator_handoff.py`. It does **not** contain a HEAT or
GLIM simulator executable or a calibrated PIM latency model. A2 exports requests
and consumes actual external simulator output; it cannot generate PIM latency.
The existing large-workload packager assumes five classification/link tasks and
cannot package A2 directly. The A2 handoff links the same underlying GOFA trace
format without claiming compatibility with those five-task count constraints.

`a2_eval.simulator` is deliberately dependency-light. The export is a JSON
document with `format: gofa_a2_simulator_handoff_v1`, `requests`, metadata,
explicit availability, and timing rules. Each request includes:

- A SHA-256 `trace_id` over the complete frozen input/model/runtime identity.
- Sample/input/subgraph/manifest identities, task, split, GNN checkpoint and
  complete base/LoRA model fingerprints, tokenizer fingerprint, precision,
  execution mode, batch, natural/controlled mode, requested/actual output length,
  selection policy, measured backend, storage tier, run and repetition.
- Measured GPU timing observations with nulls for unmeasured stages.
- The path and SHA-256 of the existing `GOFAQueryTraceExporter` trace. This
  reference is supplied by the A2 trace pass separately from timed generation.
  The trace must contain `a2_request_identity`; export/import check its sample,
  input, subgraph, manifest, model/checkpoint/tokenizer, precision, execution and
  KV selection policy against the measured request. Legacy traces lacking these
  fields are rejected with instructions to rerun the A2 trace command.

An export without a trace is valid preparation work, with status
`awaiting_existing_gofa_trace`. It cannot be imported as a completed simulation.
Export never invokes a simulator or fabricates its output.

## Python API

The main A2 CLI provides wrappers. This API can also be called explicitly from
the repository root; paths below are user-controlled H100 paths:

```python
from a2_eval.reporting import read_jsonl, write_json
from a2_eval.simulator import export_simulator_trace, result_template

records = read_jsonl("/data/a2/results/wikics_scan/requests.jsonl")
handoff = export_simulator_trace(
    records,
    "/data/a2/handoff.json",
    trace_paths={
        # Use a simulator_trace_id key when precision or policy changes the trace.
        records[0]["sample_id"]: "/data/a2/traces/query_000000.json",
    },
    metadata={"note": "Trace collected in an untimed pass from frozen requests"},
)
write_json("/data/a2/result_template.json", result_template(handoff))
```

The template is intentionally incomplete and fails import until filled from a
real simulator run. Never replace its missing times with zero.

## External result schema

The external JSON has `format: gofa_a2_simulator_results_v1` and a `results` list.
Every entry must supply the following fields; the template contains its exact
identity and trace ID:

| Field | Required content |
| --- | --- |
| `trace_id` | Exact exported SHA-256 request ID |
| `identity` | Exact exported identity object, including measured source backend |
| `backend` | `HEAT` or `GLIM` |
| `source` | `hybrid` for this A2 experiment |
| `simulator.name`, `.version` | Actual existing simulator and version |
| `simulator.config_sha256` | SHA-256 of the simulator configuration used |
| `simulator.result_artifact` | Actual raw output file, absolute or relative to result JSON |
| `simulator.result_artifact_sha256` | SHA-256 of that file; import verifies file bytes |
| `gofa_trace_sha256` | Exact linked existing GOFA trace SHA-256 |
| `decoder_policy` | `reuse_measured_gpu` |
| `timing_model` | Explanation of dependency/overlap scheduling producing the E2E total |
| `latency_ms.request_total` | Actual simulator-derived hybrid E2E latency, strictly positive |
| Other `latency_ms` fields | Measured/simulated stage observations, or null if unavailable |
| `stage_partition` | Optional disjoint critical-path stage map summing to request total |
| `state_storage` | Simulator state-storage description; absent is explicitly unspecified |

The GPU decoder runs the same measured autoregressive workload. A2 adds no
decoder GPU–PIM mapping. Since these results combine simulated stages and a
measured GPU decoder, they are **hybrid**, even if all graph processing is
simulated. GPU software quantization timings remain measured GPU timings.

Import checks the precise frozen model, precision, request, batch and output
length against the GPU rows; it checks the GOFA trace and raw simulator artifact
hashes. It trusts the external simulator's stated timing model after recording
its provenance. Import does not invent dependency schedules or add overlapping
phase observations. The author of a simulator adapter remains responsible for
faithfully implementing the existing HEAT/GLIM mapping and overlap rules.
Referenced trace and raw simulator files must remain accessible at import time;
if moving a handoff between machines, update the local path while preserving the
file bytes and hash. Encoder traces may be reused across output-length points;
the linked measured request still fixes the actual decoder workload at each L.

```python
from a2_eval.reporting import read_jsonl, write_reports, plot_reports
from a2_eval.simulator import import_simulator_results

measured = read_jsonl("/data/a2/results/wikics_scan/requests.jsonl")
simulated = import_simulator_results(
    "/data/a2/actual_simulator_results.json",
    measured,
    handoff_path="/data/a2/handoff.json",
)
write_reports(measured + simulated, "/data/a2/combined")
plot_reports(measured + simulated, "/data/a2/combined/plots")
```

Natural-generation quality on a hybrid row is the actual GPU quality measured
with that exact precision and frozen request. `quality_execution` records this
inheritance; no simulator-generated accuracy is implied.
Original GPU stage times, per-token decode times, memory peaks and kernel
counters are retained separately in `observed_gpu_request`. They are not copied
into the hybrid result's stage times or GPU memory peaks. The hybrid execution
label identifies the simulated encoder, measured GPU decoder and original GPU
quality execution mode.

## Aggregation and figures

Each configuration is grouped independently by model, frozen manifest, precision,
backend, execution mode, batch, mode and output cap. Repeated greedy generations
must have identical output and quality. Timing repeats collapse to the median
per request; quality is counted once per request. PPL is
`exp(sum(suffix NLL) / sum(valid suffix tokens))`, never the mean of per-request
PPL. Both valid-token and evaluated-sample counts are exported.

The absolute latency plot stacks only explicitly supplied disjoint critical-path
partitions. With missing partitions, it shows an unpartitioned total bar.
Overlapping phase times such as state retrieval, Transformer work, and transfer
must not be summed to manufacture a partition. If an even-numbered repeat median
has no corresponding observed partition, the total remains unpartitioned.

Controlled speedups are the ratio of means over identical paired request sets,
with equal model/tokenizer, batch and actual new-token length at each point.
Natural-generation rows never enter those curves. A changed request population
between length points is an error. Missing HEAT/GLIM results remain absent from
plots, with reasons in `simulation_availability.json` and `plot_omissions.json`.
