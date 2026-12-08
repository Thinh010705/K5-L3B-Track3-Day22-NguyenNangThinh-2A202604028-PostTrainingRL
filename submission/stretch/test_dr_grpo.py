"""S4: ví dụ tính tay so Dr. GRPO với GRPO và DAPO."""

import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.dr_grpo import dr_grpo_loss


def test_hand_calculation_distinguishes_denominators():
    losses = [[-1.0, 99.0], [1.0, 1.0, 1.0]]
    mask = [[1, 0], [1, 1, 1]]
    # Tổng token giữ = -1 + 1 + 1 + 1 = 2.
    # Dr. GRPO = 2 / (2 completion * giới hạn 4) = 0.25.
    # GRPO = (-1/1 + 3/3) / 2 = 0; DAPO = 2/4 = 0.5.
    assert dr_grpo_loss(losses, mask, 4) == 0.25
    assert aggregate_loss(losses, mask, "grpo") == 0.0
    assert aggregate_loss(losses, mask, "dapo") == 0.5


def test_empty_and_invalid_inputs():
    assert dr_grpo_loss([], [], 4) == 0.0
    for losses, mask, length in [
        ([[1.0]], [[True]], 4),
        ([[float("nan")]], [[1]], 4),
        ([[1.0, 2.0]], [[1]], 4),
        ([[1.0, 2.0]], [[1, 1]], 1),
        ([[1.0]], [[1]], True),
    ]:
        with pytest.raises(ValueError):
            dr_grpo_loss(losses, mask, length)
