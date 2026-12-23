"""Root-independent, nested uniform subsets for inference benchmarks."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import PurePosixPath


def select_sample_indices(
    sample_ids: Sequence[str],
    sample_limit: int | None,
    seed: int,
) -> list[int]:
    """Sample uniformly without replacement, then preserve source order.

    SHA-256 gives each sample a (pseudo-)random (!!!) rank, so taking the lowest ranks acts like a random draw
    """
    if sample_limit is None or sample_limit >= len(sample_ids):
        return list(range(len(sample_ids)))
    ranked = sorted(
        range(len(sample_ids)),
        key=lambda index: (
            hashlib.sha256(f"{seed}\0{sample_ids[index]}".encode("utf-8")).digest(),
            sample_ids[index],
        ),
    )
    return sorted(ranked[:sample_limit])


def sitr_sample_ids(
    sample_paths: Sequence[str],
    *,
    sensor_ids: Sequence[int],
    class_ids: Sequence[int] | None,
    sample_index_range: Sequence[int] | None,
    paired_frames: bool = True,
) -> list[str]:
    """Index a remote PNG listing with the same filters and pairs as SITR."""
    paths = sorted(PurePosixPath(value) for value in sample_paths)
    available = set(paths)
    parents = {path.parent for path in paths}
    sensors = {f"sensor_{sensor_id:04d}" for sensor_id in sensor_ids}
    class_dirs: set[PurePosixPath] = set()
    for sensor in sensors:
        reference = PurePosixPath(sensor) / "calibration" / "0000.png"
        if reference not in available:
            raise FileNotFoundError(reference)
        samples_dir = PurePosixPath(sensor) / "samples"
        if class_ids is not None:
            for class_id in class_ids:
                class_dir = samples_dir / f"class_{class_id:04d}"
                if class_dir not in parents:
                    raise FileNotFoundError(class_dir)
                class_dirs.add(class_dir)
        elif not any(
            parent == samples_dir or samples_dir in parent.parents
            for parent in parents
        ):
            raise ValueError(f"no sample PNGs found under {samples_dir}")

    groups: dict[PurePosixPath, list[PurePosixPath]] = {}
    for path in paths:
        if (
            len(path.parts) < 3
            or path.parts[0] not in sensors
            or path.parts[1] != "samples"
        ):
            continue
        if class_ids is not None and path.parent not in class_dirs:
            continue
        if sample_index_range is not None:
            start, stop = (int(value) for value in sample_index_range)
            if not start <= int(path.stem) < stop:
                continue
        groups.setdefault(path.parent, []).append(path)

    sample_ids: list[str] = []
    for sensor_id in sensor_ids:
        samples_dir = PurePosixPath(f"sensor_{sensor_id:04d}/samples")
        if class_ids is not None:
            for class_id in class_ids:
                sample_ids.extend(
                    path.as_posix()
                    for path in groups.get(samples_dir / f"class_{class_id:04d}", [])
                )
        else:
            for parent, trajectory in groups.items():
                if parent == samples_dir or samples_dir in parent.parents:
                    if paired_frames:
                        sample_ids.extend(
                            f"{initial.as_posix()}->{final.as_posix()}"
                            for initial, final in zip(trajectory, trajectory[1:])
                        )
                    else:
                        sample_ids.extend(path.as_posix() for path in trajectory)
    return sample_ids
