"""Small, testable temporal helpers used by the facial-emotion pipeline.

These helpers deliberately operate only on new model-inference events for
stabilization. Repeated frame rows between inference events must not count as
new observations.
"""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np


INVALID_LABELS = {None, "", "…"}


def ema_update(previous: Optional[np.ndarray], current: np.ndarray, alpha: float) -> np.ndarray:
    """Update an EMA probability vector.

    The first valid inference initializes EMA directly from the current model
    probabilities. This avoids shrinking the first vector toward an all-zero
    initialization. Subsequent updates use the standard EMA equation.
    """
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be between 0 and 1 inclusive")

    current_arr = np.asarray(current, dtype=np.float32)
    if current_arr.ndim != 1 or current_arr.size == 0:
        raise ValueError("current must be a non-empty 1-D probability vector")
    if not np.all(np.isfinite(current_arr)):
        raise ValueError("current probabilities must all be finite")

    if previous is None:
        return current_arr.copy()

    previous_arr = np.asarray(previous, dtype=np.float32)
    if previous_arr.shape != current_arr.shape:
        raise ValueError("previous and current probability vectors must have the same shape")
    if not np.all(np.isfinite(previous_arr)):
        raise ValueError("previous probabilities must all be finite")

    return (float(alpha) * current_arr + (1.0 - float(alpha)) * previous_arr).astype(np.float32)


def stabilizer_step(
    stable: Optional[str],
    pending: Optional[str],
    count: int,
    candidate: Optional[str],
    required: int,
    new_inference: bool,
) -> Tuple[Optional[str], Optional[str], int]:
    """Apply one candidate to the label stabilizer.

    Only an actual new inference event can increment/reset the candidate count.
    Frame rows carrying forward the last inference pass ``new_inference=False``
    and must leave all state unchanged. The initial valid label is accepted
    immediately; changing an established label requires `required` consecutive
    new inference events for the same candidate.
    """
    if int(required) < 1:
        raise ValueError("required must be at least 1")
    if int(count) < 0:
        raise ValueError("count cannot be negative")

    if not new_inference or candidate in INVALID_LABELS:
        return stable, pending, int(count)

    if stable is None:
        return candidate, None, 0

    if candidate == stable:
        return stable, None, 0

    if pending == candidate:
        count = int(count) + 1
    else:
        pending = candidate
        count = 1

    if count >= int(required):
        return candidate, None, 0

    return stable, pending, count
