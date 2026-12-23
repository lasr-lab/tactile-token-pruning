"""Match pruning percentages to the closest integer ToMe reduction."""

# For each budget, it searches all integer Dense + ToMe reductions from zero to
# `P // 2`, choosing the nearest GFLOPs and the smaller `r` on ties. The dated JSON
# at `src/eval/flops/out/calibration/<model>__tome_r.json` contains each percentage,
# kept-patch count, target GFLOPs, selected `r`, ToMe GFLOPs, signed `error_pct`, and
# `in_tome_range`.

from collections.abc import Callable, Sequence
import math
from typing import Any


def match_percentages(
    percentages: Sequence[float], patch_count: int,
    profile: Callable[[int, int | None], int],
) -> list[dict[str, Any]]:
    """Match pruning percentages to the nearest integer r, preferring smaller ties."""
    if any(not 0 <= percentage <= 100 for percentage in percentages):
        raise ValueError("pruning percentages must be between 0 and 100")
    kept_counts = [patch_count - math.floor(p * patch_count / 100) for p in percentages]
    costs = {k: profile(k, None) for k in dict.fromkeys(kept_counts)}
    # Larger constant r values repeat the fully clipped merging schedule.
    tome_costs = [profile(patch_count, r) for r in range(patch_count // 2 + 1)]
    minimum, maximum = min(tome_costs), max(tome_costs)
    rows = []
    for percentage, k in zip(percentages, kept_counts):
        target = costs[k]
        r = min(range(len(tome_costs)), key=lambda r: abs(tome_costs[r] - target))
        rows.append({
            "prune_percentage": percentage,
            "kept_patches": k,
            "gflops": target / 1e9,
            "tome_r": r,
            "tome_gflops": tome_costs[r] / 1e9,
            "error_pct": 100 * (tome_costs[r] - target) / target,
            "in_tome_range": minimum <= target <= maximum,
        })
    return rows
