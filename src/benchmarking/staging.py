"""Bounded, run-local rsync staging for Jetson benchmark execution."""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


def _relative_path(
    value: str,
    *,
    description: str,
    single_component: bool = False,
) -> PurePosixPath:
    """Keep a relative path below its configured staging root."""
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() in {"", "."}:
        raise ValueError(f"{description} must be a safe relative path")
    if single_component and len(path.parts) != 1:
        raise ValueError(f"{description} must be one path component")
    return path


def faf_required_paths(rows: Sequence[Mapping[str, str]]) -> list[str]:
    """Return exact raw and background-subtracted FAF files for CSV rows."""
    selected: list[str] = []
    seen: set[str] = set()
    for row in rows:
        tactile_value = row["tactile"]
        if PurePosixPath(tactile_value).is_absolute():
            raise ValueError("FAF tactile paths must be relative")
        if ".." in PurePosixPath(tactile_value).parts:
            raise ValueError("FAF tactile paths must not contain parent traversal")
        tactile_path = _relative_path(
            tactile_value,
            description="FAF tactile path",
        )
        if tactile_path.parts.count("tactile") != 1:
            raise ValueError("FAF paths must contain exactly one tactile component")
        nobg_path = PurePosixPath(
            *(
                "tactile_nobg" if part == "tactile" else part
                for part in tactile_path.parts
            )
        )
        for path in (tactile_path, nobg_path):
            value = path.as_posix()
            if value not in seen:
                seen.add(value)
                selected.append(value)
    return selected


class RemoteStager:
    """Stage remote benchmark inputs below one newly-created temporary tree."""

    def __init__(
        self,
        *,
        scratch_root: str | Path,
        source: str,
        remote_dataset_root: PurePosixPath,
        remote_checkpoint_root: PurePosixPath,
        rsync_path: str,
    ) -> None:
        self.scratch_root = Path(scratch_root)
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.source = source
        self.remote_dataset_root = PurePosixPath(remote_dataset_root)
        self.remote_checkpoint_root = PurePosixPath(remote_checkpoint_root)
        self.rsync_path = rsync_path
        self._temporary_directory = TemporaryDirectory(
            prefix="benchmark-",
            dir=str(self.scratch_root),
        )
        self.run_root = Path(self._temporary_directory.name)
        self._staged_checkpoint_source: str | None = None
        self._staged_checkpoint_path: Path | None = None
        self._staged_manifests: dict[str, Path] = {}

    def __enter__(self) -> RemoteStager:
        return self

    def __exit__(self, *_args: object) -> None:
        self._temporary_directory.cleanup()

    def stage_checkpoint(self, checkpoint: str | Path) -> Path:
        """Copy the selected checkpoint once into the run scratch tree."""
        checkpoint_value = str(checkpoint)
        configured_path = PurePosixPath(checkpoint_value)
        if configured_path.is_absolute():
            try:
                relative_path = configured_path.relative_to(self.remote_checkpoint_root)
            except ValueError as error:
                raise ValueError(
                    "absolute checkpoint path must be below the remote checkpoint root"
                ) from error
        else:
            relative_path = _relative_path(
                checkpoint_value,
                description="checkpoint path",
            )
        if ".." in relative_path.parts or relative_path.as_posix() in {"", "."}:
            raise ValueError(
                "checkpoint path must remain below the remote checkpoint root"
            )
        remote_path = self.remote_checkpoint_root / relative_path
        source = remote_path.as_posix()
        if self._staged_checkpoint_source is not None:
            if source != self._staged_checkpoint_source:
                raise ValueError(
                    "a different checkpoint was already staged for this run"
                )
            assert self._staged_checkpoint_path is not None
            return self._staged_checkpoint_path

        destination = self.run_root / "checkpoint" / relative_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                self.rsync_path,
                "-a",
                "-s",
                "--",
                f"{self.source}:{source}",
                str(destination),
            ],
            check=True,
        )
        self._staged_checkpoint_source = source
        self._staged_checkpoint_path = destination
        return destination

    def list_sitr_sample_paths(self, *, dataset_subdir: str, split: str) -> list[str]:
        """Discover split-relative PNG paths without transferring image data."""
        safe_subdir = _relative_path(
            dataset_subdir, description="SITR dataset subdirectory"
        )
        safe_split = _relative_path(
            split, description="SITR split", single_component=True
        )
        remote_path = self.remote_dataset_root / "sitr" / safe_subdir / safe_split
        result = subprocess.run(
            [
                self.rsync_path,
                "-r",
                "-s",
                "--dry-run",
                "--out-format=%n",
                "--include=*/",
                "--include=*.png",
                "--exclude=*",
                "--",
                f"{self.source}:{remote_path.as_posix()}/",
                f"{self.run_root / 'sitr-listing'}/",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return [path for path in result.stdout.splitlines() if path.endswith(".png")]

    @contextmanager
    def stage_sitr_sensor(
        self,
        *,
        dataset_subdir: str,
        split: str,
        sensor_id: int,
    ) -> Iterator[Path]:
        """Stage one self-contained SITR sensor for the duration of its use."""
        safe_subdir = _relative_path(
            dataset_subdir,
            description="SITR dataset subdirectory",
        )
        safe_split = _relative_path(
            split,
            description="SITR split",
            single_component=True,
        )
        with TemporaryDirectory(
            prefix=f"sensor-{sensor_id:04d}-",
            dir=str(self.run_root),
        ) as temporary_path:
            root = Path(temporary_path) / safe_split.as_posix()
            sensor_name = f"sensor_{sensor_id:04d}"
            destination = root / sensor_name
            destination.mkdir(parents=True)
            remote_path = (
                self.remote_dataset_root
                / "sitr"
                / safe_subdir
                / safe_split
                / sensor_name
            )
            subprocess.run(
                [
                    self.rsync_path,
                    "-a",
                    "-s",
                    "--",
                    f"{self.source}:{remote_path.as_posix()}/",
                    f"{destination}/",
                ],
                check=True,
            )
            yield root

    def stage_faf_manifest(self, labels_name: str) -> Path:
        """Stage the official FAF split CSV once for bounded chunk selection."""
        safe_name = _relative_path(
            labels_name,
            description="FAF labels name",
            single_component=True,
        )
        cached = self._staged_manifests.get(safe_name.as_posix())
        if cached is not None:
            return cached
        destination = self.run_root / "faf-manifest" / safe_name.as_posix()
        destination.parent.mkdir(parents=True, exist_ok=True)
        remote_path = self.remote_dataset_root / "faf" / safe_name
        subprocess.run(
            [
                self.rsync_path,
                "-a",
                "-s",
                "--",
                f"{self.source}:{remote_path.as_posix()}",
                str(destination),
            ],
            check=True,
        )
        self._staged_manifests[safe_name.as_posix()] = destination
        return destination

    @contextmanager
    def stage_feel_testset(self) -> Iterator[Path]:
        """Stage the completed FEEL test-only export for the duration of its use."""
        remote_root = self.remote_dataset_root / "feel_testset_jetson_shards"
        source = f"{self.source}:{remote_root.as_posix()}/"
        result = subprocess.run(
            [
                self.rsync_path,
                "-r",
                "-s",
                "--dry-run",
                "--out-format=%i %l %n",
                "--include=/README.md",
                "--include=/test*.h5",
                "--exclude=*",
                "--",
                source,
                f"{self.run_root / 'feel-testset-listing'}/",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        files: dict[str, int] = {}
        for line in result.stdout.splitlines():
            match = re.fullmatch(
                r"(?:>f|cf)\S*\s+([0-9]+)\s+(README\.md|test[0-9]+\.h5)", line
            )
            if match:
                files[match[2]] = int(match[1])
        if "README.md" not in files:
            raise FileNotFoundError(
                f"FEEL test-set export lacks README.md completion marker: {source}"
            )
        shards = sorted(
            (name for name in files if name != "README.md"),
            key=lambda name: (int(name[4:-3]), name),
        )
        if not shards:
            raise FileNotFoundError(f"FEEL test-set export contains no test shards: {source}")
        required_bytes = sum(files.values())
        free_bytes = shutil.disk_usage(self.run_root).free
        if required_bytes > free_bytes:
            raise RuntimeError(
                f"FEEL test-set staging requires {required_bytes} bytes, "
                f"but scratch directory {self.run_root} has {free_bytes} bytes free"
            )
        required_paths = ["README.md", *shards]
        with TemporaryDirectory(
            prefix="feel-testset-", dir=str(self.run_root)
        ) as temporary_path:
            root = Path(temporary_path)
            subprocess.run(
                [
                    self.rsync_path,
                    "-a",
                    "-s",
                    "--from0",
                    "--files-from=-",
                    "--",
                    source,
                    f"{root}/",
                ],
                input=("\0".join(required_paths) + "\0").encode(),
                check=True,
            )
            for name in required_paths:
                if not (root / name).is_file():
                    raise FileNotFoundError(
                        f"Staged FEEL test-set file is missing: {root / name}"
                    )
            yield root

    @contextmanager
    def stage_faf_chunk(
        self,
        rows: Sequence[Mapping[str, str]],
        *,
        fieldnames: Sequence[str],
        labels_name: str,
    ) -> Iterator[tuple[Path, str]]:
        """Stage only one FAF row chunk and write its filtered local CSV."""
        safe_labels_name = _relative_path(
            labels_name,
            description="FAF chunk labels name",
            single_component=True,
        )
        required_paths = faf_required_paths(rows)
        with TemporaryDirectory(
            prefix="faf-chunk-",
            dir=str(self.run_root),
        ) as temporary_path:
            root = Path(temporary_path) / "faf"
            root.mkdir(parents=True)
            remote_root = self.remote_dataset_root / "faf"
            subprocess.run(
                [
                    self.rsync_path,
                    "-a",
                    "-s",
                    "--from0",
                    "--files-from=-",
                    "--",
                    f"{self.source}:{remote_root.as_posix()}/",
                    f"{root}/",
                ],
                input=("\0".join(required_paths) + "\0").encode(),
                check=True,
            )
            local_labels_name = safe_labels_name.as_posix()
            with (root / local_labels_name).open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            yield root, local_labels_name
