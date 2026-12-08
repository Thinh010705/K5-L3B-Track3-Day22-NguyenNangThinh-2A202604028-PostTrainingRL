"""S4: scalar exercise for Dr. GRPO's fixed-length denominator."""

import math


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]],
                 max_completion_length: int) -> float:
    """Average masked token loss with one fixed denominator per completion.

    For B completions, return sum(mask * token_loss) / (B * max_completion_length).
    This keeps a token's weight independent of its completion's actual length.
    An empty batch returns 0.0; invalid shapes, masks or values raise ValueError.
    """
    if (type(max_completion_length) is not int or max_completion_length < 1
            or not isinstance(per_token, list) or not isinstance(mask, list)
            or len(per_token) != len(mask)):
        raise ValueError("Batch hoặc max_completion_length không hợp lệ")
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if (not isinstance(losses, list) or not isinstance(flags, list)
                or len(losses) != len(flags) or len(losses) > max_completion_length
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in losses)
                or any(type(flag) is not int or flag not in (0, 1)
                       for flag in flags)):
            raise ValueError("Token loss hoặc mask không hợp lệ")
        total += sum(value for value, flag in zip(losses, flags) if flag)
    return total / (len(per_token) * max_completion_length) if per_token else 0.0
