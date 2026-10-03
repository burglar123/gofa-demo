"""Small, dependency-free invariants shared by A2 generation and its tests."""


def validate_generation_options(max_length, force_length=False):
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer number of NEW tokens")
    if not isinstance(force_length, bool):
        raise TypeError("force_length must be bool")


def summarize_generation_ids(token_ids, eos_token_id, max_length, force_length=False):
    """Count emitted IDs (including EOS), never input or memory tokens.

    Batched legacy generation can continue after an individual row's EOS. Those
    later IDs are discarded from that row's natural-generation result.
    """
    validate_generation_options(max_length, force_length)
    ids = [int(token) for token in token_ids]
    if len(ids) > max_length:
        raise ValueError("Generated token count exceeds max_length")
    if force_length:
        if len(ids) != max_length or eos_token_id in ids:
            raise ValueError("Controlled generation must emit exactly L non-EOS tokens")
        reason, truncated = "controlled_length", False
    elif eos_token_id in ids:
        ids = ids[:ids.index(eos_token_id) + 1]
        reason, truncated = "eos", False
    else:
        if len(ids) != max_length:
            raise ValueError("Natural generation stopped without EOS or output cap")
        reason, truncated = "max_new_tokens", True
    return {
        "token_ids": ids,
        "generated_tokens": len(ids),
        "content_tokens": len(ids) - int(reason == "eos"),
        "stop_reason": reason,
        "truncated": truncated,
    }


def suffix_logit_positions(prompt_length, suffix_length):
    """Causal-logit positions that predict suffix tokens, excluding all context.

    For [memory/prompt, s0, s1], the final context position predicts s0 and
    the s0 position predicts s1. No position predicts a synthetic EOS.
    """
    if prompt_length < 1 or suffix_length < 0:
        raise ValueError("Need a nonempty decoder context and nonnegative suffix length")
    return range(prompt_length - 1, prompt_length + suffix_length - 1)
