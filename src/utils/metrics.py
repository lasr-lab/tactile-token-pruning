# logging

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

Scalar = float | int | None


def scalar_metrics(metrics: Mapping[str, Any]) -> dict[str, Scalar]:
    """Convert scalar tensor metrics to JSON-serializable Python values."""
    return {
        name: value.item() if isinstance(value, torch.Tensor) else value
        for name, value in metrics.items()
    }


def save_scalar_metrics(
    metrics: Mapping[str, Any],
    path: str | Path,
) -> dict[str, Scalar]:
    """Write scalar metrics as sorted JSON and return their Python values."""
    values = scalar_metrics(metrics)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        json.dump(values, file, indent=2, sort_keys=True)
    return values
