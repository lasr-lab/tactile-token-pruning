"""Export native FEEL test images; an export without README.md is incomplete."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

VIEWS = (
    "gelsightA_before", "gelsightA_during",
    "gelsightB_before", "gelsightB_during",
)
TARGET_BYTES = 1_000_000_000
DEFAULT_SOURCE = (
    "maha688h@dataport1.hpc.tu-dresden.de:"
    "/data/walrus/ws/maha688h-jetson-datasets/datasets/feeling-of-success"
)


def _publish(path: Path, output_dir: Path, exports: list[Path]) -> None:
    """Publish a closed shard without overwriting an existing export."""
    target = output_dir / f"test{len(exports)}.h5"
    # The temporary file is on the same filesystem; linking refuses overwrite.
    os.link(path, target)
    path.unlink()
    exports.append(target)
    print(f"Wrote {target}: {target.stat().st_size:,} bytes", flush=True)


def export_shards(
    shards: Iterable[Path],
    split_file: Path,
    output_dir: Path,
    *,
    target_bytes: int = TARGET_BYTES,
    source: str = "",
) -> list[Path]:
    """Stream whole test trials into approximately sized, native HDF5 shards."""
    if target_bytes <= 0:
        raise ValueError("target_bytes must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    test_objects = set(np.load(split_file, allow_pickle=True).item()["test"])
    split_hash = hashlib.sha256(split_file.read_bytes()).hexdigest()
    exports: list[Path] = []
    trial_count = 0
    with TemporaryDirectory(prefix=".feel-export-", dir=output_dir) as temporary:
        pending = Path(temporary) / "pending.h5"
        for shard in shards:
            with h5py.File(shard, "r") as original:
                for key in sorted(original["data"], key=lambda key: int(key[1:])):
                    trial = original["data"][key]
                    object_name = trial.attrs["object_name"]
                    if isinstance(object_name, bytes):
                        object_name = object_name.decode("utf-8")
                    if object_name not in test_objects:
                        continue
                    with h5py.File(pending, "a") as output:
                        copied = output.require_group("data").create_group(f"i{trial_count}")
                        for name, value in trial.attrs.items():
                            copied.attrs.create(name, value, dtype=trial.attrs.get_id(name).dtype)
                        copied.attrs["source_shard"] = shard.name
                        copied.attrs["source_trial_key"] = key
                        for view in VIEWS:
                            original.copy(trial[view], copied, name=view)
                    trial_count += 1
                    # Measure actual closed-file bytes, including HDF5 metadata.
                    if pending.stat().st_size >= target_bytes:
                        _publish(pending, output_dir, exports)
        if not trial_count:
            raise ValueError("No test trials found in the supplied shards")
        if pending.exists():
            _publish(pending, output_dir, exports)
    with (output_dir / "README.md").open("x") as readme:
        readme.write(
            f"Feeling of Success test-only Jetson export: {trial_count} trials.\n\n"
            f"Source: {source or 'supplied local shards'}\n"
            f"Split: {split_file.resolve()} (test objects only)\n"
            f"Split SHA-256: {split_hash}\n\n"
            "Only GelSight A/B before/during images are retained, with original pixels, "
            "storage, and attributes. Trials use /data/i<N>; source_shard and "
            "source_trial_key preserve their origin. "
            f"Each test<N>.h5 targets approximately {target_bytes:,} bytes; "
            "the trial crossing the target stays whole, and the final shard may be smaller.\n"
        )
    return exports


def _stage_shards(source: str, scratch_root: Path) -> Iterator[Path]:
    """List via rsync, then download and discard one original shard at a time."""
    source = source.rstrip("/")
    rsync = ["rsync", "-a", "-s", "-e", "ssh -o BatchMode=yes"]
    listing = subprocess.run(
        [*rsync, "--list-only", "--", f"{source}/"],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout
    names = []
    for line in listing.splitlines():
        fields = line.split(maxsplit=4)
        if len(fields) == 5 and re.fullmatch(r"calandra_corl2017_\d+\.h5", fields[4]):
            names.append(fields[4])
    if not names:
        raise ValueError(f"No Feeling of Success shards listed under {source}")
    scratch_root.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(sorted(names), start=1):
        print(f"Staging shard {index}/{len(names)}: {name}", flush=True)
        with TemporaryDirectory(prefix="feel-source-", dir=scratch_root) as temporary:
            shard = Path(temporary) / name
            subprocess.run([*rsync, "--", f"{source}/{name}", str(shard)], check=True)
            yield shard


def main() -> None:
    """Export Walrus test trials to local disk; no files are uploaded."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Remote or local rsync directory")
    parser.add_argument("--split-file", type=Path, default=Path("datasets/INCOMPLETE_FEEL/split_3.npy"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/feel_testset_jetson_shards"))
    parser.add_argument(
        "--scratch-root", type=Path,
        help="Disk staging directory; defaults to the output directory's parent",
    )
    arguments = parser.parse_args()
    with closing(_stage_shards(
        arguments.source, arguments.scratch_root or arguments.output_dir.parent,
    )) as shards:
        export_shards(shards, arguments.split_file, arguments.output_dir, source=arguments.source)


if __name__ == "__main__":
    main()
