"""CUDA-event instrumentation. One synchronization at request boundaries only.

GPU regions in the partition are disjoint on the default request stream. CPU
cache read/unpack intervals may overlap those regions, so they are annotations,
never additional stacked components or an estimate of exposed load time.
"""
from __future__ import annotations

import time


class RequestTimer:
    def __init__(self, model):
        import torch
        self.torch = torch
        self.model = model
        self.base = model.model.icae.get_base_model().model
        self.device = model.model.memory_token_embed.weight.device
        self.marks = {}
        self.encoder_pairs = {}
        self.capture_active = False

    def mark(self, name):
        event = self.torch.cuda.Event(enable_timing=True)
        event.record(self.torch.cuda.current_stream(self.device))
        self.marks[name] = event
        if name == "encode_start":
            self.base.begin_per_query_latency_capture(export_gpu_time=True, export_detail_gpu_time=True)
            self.capture_active = True
        elif name == "encode_end" and self.capture_active:
            self.encoder_pairs = self.base.end_per_query_latency_capture()
            self.capture_active = False

    def start(self):
        self.torch.cuda.synchronize(self.device)
        self.torch.cuda.reset_peak_memory_stats(self.device)
        self.cache_before = dict(self.model.encoder_cache_timing)
        self.wall_start = time.perf_counter()
        self.mark("request_start")

    def abort(self):
        if self.capture_active:
            self.base.abort_per_query_latency_capture()
            self.capture_active = False

    def span(self, left, right):
        if left not in self.marks or right not in self.marks:
            return None
        return float(self.marks[left].elapsed_time(self.marks[right]))

    def finish(self):
        self.mark("request_end")
        self.torch.cuda.synchronize(self.device)
        total = 1000 * (time.perf_counter() - self.wall_start)
        self.abort()
        pairs = self.encoder_pairs
        def elapsed(category):
            values = pairs.get(category)
            # Missing instrumentation is unknown. An instrumented empty region
            # (e.g. GNN disabled) is a measured empty set.
            return None if values is None else sum(float(a.elapsed_time(b)) for a, b in values)
        steps = []
        i = 1
        while f"decoder_token_{i}_start" in self.marks:
            steps.append(self.span(f"decoder_token_{i}_start", f"decoder_token_{i}_end"))
            i += 1
        cache_delta = {k: self.model.encoder_cache_timing[k] - v for k, v in self.cache_before.items()}
        loading = 1000 * (cache_delta.get("load_s", 0) + cache_delta.get("delta_load_s", 0)) if self.model.encoder_cache_enabled else None
        dequant = 1000 * cache_delta.get("dequant_s", 0) if self.model.scheme_b_quant_enabled else None
        latency = {"request_total": total, "request_cuda": self.span("request_start", "request_end"),
            "ttft": self.span("request_start", "first_token_ready"),
            "online_semantic": elapsed("prefix_transformer"), "transformer": elapsed("transformer"),
            "gnn": elapsed("gnn"), "encoder": self.span("encode_start", "encode_end"),
            "state_load_total": loading, "state_load_exposed": None, "state_h2d": None,
            "quant_dequant": None, "state_dequant_cpu": dequant, "kv_prepare_gpu": elapsed("kv_prepare"),
            "decoder_prefill": self.span("decoder_prefill_start", "decoder_prefill_end"),
            "decode": sum(steps), "decoder": self.span("decoder_start", "decoder_end"),
            "other_preparation": self.span("request_start", "encode_start")}
        # Explicitly validate the intervals, rather than assuming arbitrary
        # overlapping stage counters can be added to obtain end-to-end time.
        intervals = []
        for category in ("prefix_transformer", "transformer", "gnn"):
            for a, b in pairs.get(category, []):
                intervals.append((self.marks["request_start"].elapsed_time(a), self.marks["request_start"].elapsed_time(b)))
        for a, b in [("decoder_prefill_start", "decoder_prefill_end")] + [(f"decoder_token_{i}_start", f"decoder_token_{i}_end") for i in range(1, len(steps)+1)]:
            if a in self.marks and b in self.marks:
                intervals.append((self.marks["request_start"].elapsed_time(self.marks[a]), self.marks["request_start"].elapsed_time(self.marks[b])))
        intervals.sort()
        partition = {key: latency[key] for key in ("online_semantic", "transformer", "gnn", "decoder_prefill", "decode")}
        known = all(v is not None for v in partition.values())
        disjoint = all(right <= next_left + 0.001 for (_, right), (next_left, _) in zip(intervals, intervals[1:]))
        if known and disjoint and sum(partition.values()) <= total:
            partition["unattributed_wall"] = total - sum(partition.values())
        else:
            partition = None
        return {"latency_ms": latency, "decode_step_ms": steps, "stage_partition": partition,
                "peak_gpu_allocated_bytes": self.torch.cuda.max_memory_allocated(self.device),
                "peak_gpu_reserved_bytes": self.torch.cuda.max_memory_reserved(self.device),
                "timing_notes": {"ttft": "CUDA request-start to first argmax-ready marker; no extra per-stage synchronization",
                    "state_load_total": "CPU retrieval/deserialization elapsed; physical disk IO vs OS page cache not isolated; excludes H2D",
                    "state_load_exposed": "Unavailable: CPU retrieval may overlap CUDA work; no critical-path attribution",
                    "quant_dequant": "Combined quant/dequant unavailable; state_dequant_cpu and kv_prepare_gpu are partial scopes",
                    "partition": "Disjoint CUDA regions validated by event offsets, plus unattributed request wall remainder. Loading is not stacked twice."}}
