"""Read saved batch-one benchmarks for the downstream latency table."""

from __future__ import annotations

import json
from pathlib import Path


def load_benchmark_latencies(
    root: Path,
    *,
    training_regime: str,
    evaluation_split: str = "test",
) -> dict[tuple[str, str, str, str], dict[str, float]]:
    """Return mean latency by task/model/scorer/variant and H100/Jetson device.

    Benchmarks always evaluate ``config.data.test``. Their model construction
    disables pretrained downloads even for pretrained checkpoints, so the
    checkpoint path determines the training cohort.
    """
    regime_directory = {"pretrain": "tpp-pretrained", "scratch": "no-pretrain"}[
        training_regime
    ]
    if evaluation_split != "test":
        return {}

    results: dict[tuple[str, str, str, str], dict[str, float]] = {}
    sources: dict[tuple[tuple[str, str, str, str], str], Path] = {}
    paths = sorted(root.rglob("results.json"))
    if not paths:
        print(f"WARNING: no benchmark results found under {root}; skipping latency.")
    for path in paths:
        try:
            payload = json.loads(path.read_text())
            metadata = payload["metadata"]
            checkpoint_parts = Path(metadata["checkpoint"]["configured"]).parts
            tome_pretrained = (
                training_regime == "pretrain"
                and ("tome", "pretrain") in zip(checkpoint_parts, checkpoint_parts[1:])
            )
            if regime_directory not in checkpoint_parts and not tome_pretrained:
                continue
            if metadata["batch_size"] != 1:
                continue
            identity = tuple(
                str(metadata[key]) for key in ("task", "model_name", "scorer", "variant")
            )
            if identity[0] == "feeling_of_success":
                grasp_schedule = (
                    metadata["view_execution"],
                    metadata["views_per_sample"],
                    metadata["latency_unit"],
                    metadata["token_count_scope"],
                    metadata["resolved_config"]["data"]["test"]["split"],
                )
                if grasp_schedule != ("sequential", 2, "grasp", "sum_over_views", "test"):
                    continue
            device_name = metadata["device"]["name"].lower()
            if "h100" in device_name:
                device = "H100"
            elif any(name in device_name for name in ("jetson", "xavier", "orin")):
                device = "Jetson"
            else:
                continue
            latency = float(payload["latency_ms"]["mean"])
        except (FileNotFoundError, KeyError) as error:
            print(f"WARNING: missing benchmark file/field {error} in {path}; skipping run.")
            continue

        key = (identity, device)
        if key in sources:
            raise ValueError(
                f"multiple benchmark results for {identity} on {device}: "
                f"{sources[key]} and {path}; select an unambiguous benchmark root"
            )
        sources[key] = path
        results.setdefault(identity, {})[device] = latency
    return results
