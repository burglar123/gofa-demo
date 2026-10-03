"""Explicit mapping to existing GOFA kernels; never silently fall back."""
from __future__ import annotations

BACKENDS = {
    "GPU-G": "GOFA online encoder recomputation (nocache_bf16 path)",
    "GPU-R": "GOFA full memory_text_kv_v1 cache replay (cache_bf16 path)",
    "GPU-L": "GOFA Scheme-B M4K2V2 target_1hop state loading",
}
PRECISIONS = ("BF16-Full", "W8A8-Full", "W8A8-Suffix-Full", "M4KV2")


def backend_options(backend, precision, execution="native", kv_policy="target_1hop"):
    if backend in {"HEAT", "GLIM"}:
        raise NotImplementedError(f"{backend} simulator is not bundled. Export traces then import simulator results; GPU execution is not PIM latency.")
    if backend not in BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; available GPU paths: {list(BACKENDS)}")
    if precision == "W8A8-Full":
        raise NotImplementedError("W8A8-Full whole-model implementation is absent. Existing W8A8 covers only encoder suffix Transformer linear projections; request W8A8-Suffix-Full explicitly (full BF16 cached states, BF16 decoder/GNN/prefix).")
    if execution not in {"native", "software"}:
        raise ValueError("execution must be native or software")
    if kv_policy not in {"all", "target_1hop"}:
        raise ValueError("Use existing all or target_1hop KV selection policy")
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision: {precision}")
    if (backend == "GPU-L") != (precision == "M4KV2"):
        raise ValueError("GPU-L requires M4KV2; use GPU-G or GPU-R for full states")
    if precision == "BF16-Full" and execution != "native":
        raise ValueError("BF16-Full has no software-quantization execution mode")
    opts = {"use_encoder_cache": backend != "GPU-G", "encoder_cache_mode": "memory_kv", "encoder_cache_skip_nog": True,
            "scheme_b_quant": {"enabled": False}, "scheme_b_weight_quant": {"enabled": False},
            "scheme_b_activation_quant": {"enabled": False}, "scheme_b_int_gemm": {"enabled": False},
            "scheme_b_quant_kv_attention": {"enabled": False}}
    if precision in {"M4KV2", "W8A8-Suffix-Full"}:
        if execution == "native":
            opts["scheme_b_int_gemm"] = {"enabled": True, "target": "suffix_transformer", "weight_bits": 8,
                "activation_bits": 8, "backend": "torch_int_mm", "quantize_attention": True,
                "quantize_mlp": True, "quantize_layernorm": False, "fallback_to_fake_quant": False}
        else:
            opts["scheme_b_weight_quant"] = {"enabled": True, "bits": 8, "target": "suffix_transformer", "fake_quant": True}
            opts["scheme_b_activation_quant"] = {"enabled": True, "bits": 8, "target": "suffix_transformer", "fake_quant": True}
    if precision == "M4KV2":
        opts["scheme_b_quant"] = {"enabled": True, "base_bits": 4, "delta_bits": 4,
            "memory_base_bits": 4, "key_base_bits": 2, "value_base_bits": 2,
            "memory_delta_bits": 4, "key_delta_bits": 2, "value_delta_bits": 2,
            "fake_quant": True, "strict": True, "target_aware_delta": False,
            "load_memory_delta": False, "load_key_delta": False, "load_value_delta": False,
            "load_key_base": True, "load_value_base": True, "kv_base_load_policy": kv_policy,
            "kv_base_target_hops": 1, "kv_base_keep_target_edges": True}
        if execution == "native":
            opts["scheme_b_quant_kv_attention"] = {"enabled": True, "backend": "torch_int_mm_qscale_fold",
                "key_scale_fold_into_q": True, "quantize_query_bits": 8, "key_bits": 2, "value_bits": 2,
                "use_int_qk": True, "pv_compute_mode": "int_pv", "quantize_prob_bits": 8,
                "prob_quant_granularity": "per_query", "prob_quant_unsigned": False, "prob_quant_qmax": 127,
                "fallback_to_fp_attention": False, "fallback_to_scale_delayed_v": False}
    return opts
