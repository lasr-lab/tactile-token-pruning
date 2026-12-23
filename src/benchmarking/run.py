"""Hydra CLI for synchronized batch-one CUDA inference benchmarks."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import socket
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import h5py
import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from src.benchmarking.core import (
    aggregate_results,
    benchmark_item,
    build_model,
    build_scorer,
    load_fabric_checkpoint,
    model_label,
)
from src.benchmarking.sampling import select_sample_indices, sitr_sample_ids
from src.benchmarking.staging import RemoteStager
from src.data.faf_dataloaders import FafForceDataset
from src.data.feeling_of_success_dataloaders import (
    FeelingOfSuccessDataset,
    FeelingOfSuccessRecord,
)
from src.data.sitr_dataloaders import (
    SitrObjectClassificationDataset,
    SitrPoseEstimationDataset,
)


def _build_sitr_dataset(
    config: DictConfig,
    split_root: Path,
    sensor_id: int | None = None,
) -> SitrObjectClassificationDataset | SitrPoseEstimationDataset:
    selection = config.data.test
    sensor_ids = list(config.data.sensor_ids) if sensor_id is None else [sensor_id]
    if config.task.task_type == "classification":
        return SitrObjectClassificationDataset(
            split_root,
            sensor_ids=sensor_ids,
            class_ids=list(config.data.class_ids),
            sample_index_range=selection.sample_index_range,
            cache=False,
        )
    return SitrPoseEstimationDataset(
        split_root,
        sensor_ids=sensor_ids,
        location_dims=int(config.data.location_dims),
        paired_frames=bool(config.data.paired_frames),
        sample_index_range=selection.sample_index_range,
        cache=False,
    )


def _build_feel_dataset(
    config: DictConfig,
    root: Path,
) -> tuple[FeelingOfSuccessDataset, list[str]]:
    """Select exported test metadata and reuse the ordinary lazy image loader."""
    if not (root / "README.md").is_file():
        raise FileNotFoundError(
            f"FEEL test export completion marker missing: {root / 'README.md'}"
        )
    h5_paths = sorted(
        (
            path for path in root.glob("test*.h5")
            if re.fullmatch(r"test\d+\.h5", path.name) and path.is_file()
        ),
        key=lambda path: int(path.stem[4:]),
    )
    if not h5_paths:
        raise ValueError(f"no Feeling of Success test export HDF5 shards found under {root}")

    records: list[FeelingOfSuccessRecord] = []
    sample_ids: list[str] = []
    for h5_path in h5_paths:
        with h5py.File(h5_path, "r") as file:
            trials = file["data"]
            for trial_key in sorted(trials, key=lambda key: int(key[1:])):
                trial = trials[trial_key]
                object_name, source_shard, source_trial_key = (
                    value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in (
                        trial.attrs["object_name"],
                        trial.attrs["source_shard"],
                        trial.attrs["source_trial_key"],
                    )
                )
                records.append(FeelingOfSuccessRecord(
                    h5_path=h5_path,
                    trial_key=trial_key,
                    object_name=object_name,
                    label=int(trial.attrs["is_gripping"]),
                ))
                sample_ids.append(f"{source_shard}/data/{source_trial_key}")

    selection = config.data.test
    if selection.sample_index_range is not None:
        start, stop = (int(value) for value in selection.sample_index_range)
        records, sample_ids = records[start:stop], sample_ids[start:stop]
    dataset = FeelingOfSuccessDataset(
        root,
        split=str(selection.split),
        split_file=str(config.data.split_file),
        seed=int(config.seed),
        balanced=False,
        records=records,
        image_size=tuple(config.data.img_size),
        cache=False,
        augment=False,
    )
    return dataset, sample_ids


def _select_population(config: DictConfig, sample_ids: list[str]) -> dict[str, Any]:
    """Record the complete eligible population and its reproducible selection."""
    if not sample_ids:
        raise ValueError("no benchmark samples remain after dataset filtering")
    indices = select_sample_indices(sample_ids, config.sample_limit, int(config.seed))
    return {
        "method": "seeded_sha256_without_replacement",
        "seed": int(config.seed),
        "population_size": len(sample_ids),
        "selected_count": len(indices),
        "selected_sample_ids": [sample_ids[index] for index in indices],
    }


def _benchmark_dataset(
    model: torch.nn.Module,
    dataset: Any,
    device: torch.device,
    config: DictConfig,
    samples: list[dict[str, Any]],
    selected_ids: set[str],
    sample_ids: list[str] | None = None,
) -> None:
    if sample_ids is None:
        sample_ids = [dataset.sample_id(index) for index in range(len(dataset))]
    indices = [
        index
        for index in range(len(dataset))
        if sample_ids[index] in selected_ids
    ]
    synchronize = lambda: torch.cuda.synchronize(device)
    for position, index in enumerate(indices, start=1):
        item = dict(dataset[index])
        item["sample_id"] = sample_ids[index]
        print(
            f"  Processing sample {position} of {len(indices)}: {item['sample_id']}",
            flush=True,
        )
        samples.append(
            benchmark_item(
                model,
                item,
                device,
                warmup_passes=int(config.warmup_passes) if not samples else 0,
                repetitions=int(config.repetitions),
                synchronize=synchronize,
            )
        )


def _benchmark_selected_dataset(
    config: DictConfig,
    model: torch.nn.Module,
    device: torch.device,
    dataset: Any,
    sample_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select once from a complete lazy dataset and benchmark the chosen IDs."""
    samples: list[dict[str, Any]] = []
    if sample_ids is None:
        sample_ids = [dataset.sample_id(index) for index in range(len(dataset))]
    sampling = _select_population(config, sample_ids)
    _benchmark_dataset(
        model, dataset, device, config, samples, set(sampling["selected_sample_ids"]),
        sample_ids=sample_ids,
    )
    return samples, sampling


def _benchmark_direct(
    config: DictConfig,
    model: torch.nn.Module,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selection = config.data.test
    if config.data.get("dataset_type") == "feeling_of_success":
        dataset, sample_ids = _build_feel_dataset(config, Path(config.feel_testset_root))
        return _benchmark_selected_dataset(
            config, model, device, dataset, sample_ids=sample_ids,
        )
    elif config.data.get("dataset_type") == "faf_force":
        dataset = FafForceDataset(
            Path(config.paths.faf_dataset_root),
            labels_file=str(selection.split),
            sample_index_range=selection.sample_index_range,
            cache=False,
        )
    else:
        split_root = (
            Path(config.paths.dataset_root)
            / str(config.data.dataset_subdir)
            / str(selection.split)
        )
        # One metadata-only dataset discovers every sensor, then loads lazily.
        dataset = _build_sitr_dataset(config, split_root)
    return _benchmark_selected_dataset(config, model, device, dataset)


def _benchmark_staged(
    config: DictConfig,
    model: torch.nn.Module,
    device: torch.device,
    stager: RemoteStager,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    selection = config.data.test
    if config.data.get("dataset_type") == "feeling_of_success":
        with stager.stage_feel_testset() as dataset_root:
            dataset, sample_ids = _build_feel_dataset(config, dataset_root)
            return _benchmark_selected_dataset(
                config, model, device, dataset, sample_ids=sample_ids,
            )
    if config.data.get("dataset_type") == "faf_force":
        manifest_path = stager.stage_faf_manifest(str(selection.split))
        with manifest_path.open(newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames
            assert fieldnames is not None
            rows = list(reader)
        if selection.sample_index_range is not None:
            start, stop = (int(value) for value in selection.sample_index_range)
            rows = rows[start:stop]
        sampling = _select_population(
            config,
            [PurePosixPath(row["tactile"]).as_posix() for row in rows],
        )
        selected_ids = set(sampling["selected_sample_ids"])
        rows = [
            row for row in rows
            if PurePosixPath(row["tactile"]).as_posix() in selected_ids
        ]
        chunk_size = int(config.staging.faf_chunk_size)
        if chunk_size <= 0:
            raise ValueError("staging.faf_chunk_size must be positive")
        for chunk_index, start in enumerate(range(0, len(rows), chunk_size)):
            chunk = rows[start : start + chunk_size]
            labels_name = (
                f"{Path(str(selection.split)).stem}_chunk_{chunk_index:04d}.csv"
            )
            with stager.stage_faf_chunk(
                chunk,
                fieldnames=fieldnames,
                labels_name=labels_name,
            ) as (dataset_root, local_labels_name):
                dataset = FafForceDataset(
                    dataset_root,
                    labels_file=local_labels_name,
                    cache=False,
                )
                _benchmark_dataset(
                    model,
                    dataset,
                    device,
                    config,
                    samples,
                    selected_ids,
                )
                del dataset
        return samples, sampling

    population = sitr_sample_ids(
        stager.list_sitr_sample_paths(
            dataset_subdir=str(config.data.dataset_subdir),
            split=str(selection.split),
        ),
        sensor_ids=list(config.data.sensor_ids),
        class_ids=(
            list(config.data.class_ids)
            if config.task.task_type == "classification"
            else None
        ),
        sample_index_range=selection.sample_index_range,
        paired_frames=bool(config.data.paired_frames),
    )
    sampling = _select_population(config, population)
    selected_ids = set(sampling["selected_sample_ids"])
    selected_sensors = {sample_id.split("/", 1)[0] for sample_id in selected_ids}
    for configured_sensor_id in config.data.sensor_ids:
        sensor_id = int(configured_sensor_id)
        if f"sensor_{sensor_id:04d}" not in selected_sensors:
            continue
        with stager.stage_sitr_sensor(
            dataset_subdir=str(config.data.dataset_subdir),
            split=str(selection.split),
            sensor_id=sensor_id,
        ) as split_root:
            dataset = _build_sitr_dataset(config, split_root, sensor_id)
            _benchmark_dataset(
                model,
                dataset,
                device,
                config,
                samples,
                selected_ids,
            )
            del dataset
    return samples, sampling


def _metadata(
    config: DictConfig,
    *,
    timestamp: str,
    model_label_value: str,
    device: torch.device,
    checkpoint_path: Path,
    result_dir: Path,
    sampling: dict[str, Any],
) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    resolved_config = OmegaConf.to_container(config, resolve=True)
    assert isinstance(resolved_config, dict)
    is_feel = config.task.name == "feeling_of_success"
    return {
        "timestamp": timestamp,
        "task": str(config.task.name),
        "task_type": str(config.task.task_type),
        "model_name": str(config.model.name),
        "model_label": model_label_value,
        "scorer": str(config.scorer.name),
        "variant": f"{config.scorer.run_name}{config.tome.run_suffix}",
        "output_dir": str(result_dir.resolve()),
        "seed": int(config.seed),
        "batch_size": 1,
        "view_execution": "sequential" if is_feel else "single_view",
        "views_per_sample": 2 if is_feel else 1,
        "view_order": ["gelsightA", "gelsightB"] if is_feel else None,
        "latency_unit": "grasp" if is_feel else "sample",
        "token_count_scope": "sum_over_views" if is_feel else "single_view",
        "data_source": "staged" if config.staging.enabled else "local",
        "warmup_passes": int(config.warmup_passes),
        "warmup_scope": "configuration",
        "warmup_sample_id": sampling["selected_sample_ids"][0],
        "repetitions": int(config.repetitions),
        "sample_limit": (
            None if config.sample_limit is None else int(config.sample_limit)
        ),
        "sampling": sampling,
        "checkpoint": {
            "configured": str(config.checkpoint),
            "loaded_path": str(checkpoint_path),
            "sha256": _checkpoint_sha256(checkpoint_path),
        },
        "device": {
            "requested": str(device),
            "name": properties.name,
            "compute_capability": [properties.major, properties.minor],
            "total_memory_bytes": properties.total_memory,
        },
        "environment": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "resolved_config": resolved_config,
    }


def _checkpoint_sha256(path: Path) -> str:
    """Hash the exact checkpoint bytes used by this run."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(
    config: DictConfig,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run one benchmark configuration and persist full and summary JSON."""
    if int(config.batch_size) != 1:
        raise ValueError("the benchmark batch size is fixed at one")
    if int(config.repetitions) <= 0:
        raise ValueError("repetitions must be positive")
    if int(config.warmup_passes) < 0:
        raise ValueError("warmup_passes must be non-negative")
    if config.sample_limit is not None and int(config.sample_limit) <= 0:
        raise ValueError("sample_limit must be positive when set")
    if bool(config.data.cache):
        raise ValueError("benchmarking requires data.cache=false; images are loaded lazily")
    if (config.data.get("dataset_type") == "feeling_of_success"
            and str(config.data.test.split) != "test"):
        raise ValueError("FEEL test-export benchmarking requires data.test.split=test")
    if str(config.task.name) not in {
        "object_sitr", "pose_sitr", "abs_pose", "force_faf", "feeling_of_success",
    }:
        raise ValueError(
            "benchmark task must be object_sitr, pose_sitr, abs_pose, force_faf, or feeling_of_success"
        )
    model_label_value = model_label(str(config.model.name))

    device = torch.device(str(config.device))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the inference latency benchmark requires CUDA")

    torch.manual_seed(int(config.seed))
    scorer = build_scorer(config)
    variant = f"{config.scorer.run_name}{config.tome.run_suffix}"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    result_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(config.paths.output_root)
        / "tpp-pretrained"
        / "benchmark"
        / f"{config.task.name}_{config.model.name}_{variant}_seed{config.seed}"
        / timestamp
    )
    result_dir.mkdir(parents=True, exist_ok=output_dir is not None)
    print(
        f"Benchmarking task {config.task.name} with {config.model.name} "
        f"(scorer={config.scorer.name}, variant={variant})",
        flush=True,
    )
    print(
        f"  {config.warmup_passes} warmup passes once per configuration; {config.repetitions} "
        "measured iterations per sample",
        flush=True,
    )

    model = build_model(config, scorer)
    if bool(config.staging.enabled):
        with RemoteStager(
            scratch_root=str(config.staging.scratch_root),
            source=str(config.staging.source),
            remote_dataset_root=PurePosixPath(str(config.staging.remote_dataset_root)),
            remote_checkpoint_root=PurePosixPath(
                str(config.staging.remote_checkpoint_root)
            ),
            rsync_path=str(config.staging.rsync_path),
        ) as stager:
            checkpoint_path = stager.stage_checkpoint(str(config.checkpoint))
            load_fabric_checkpoint(model, checkpoint_path)
            model.to(device).eval()
            samples, sampling = _benchmark_staged(config, model, device, stager)
            metadata = _metadata(
                config,
                timestamp=timestamp,
                model_label_value=model_label_value,
                device=device,
                checkpoint_path=checkpoint_path,
                result_dir=result_dir,
                sampling=sampling,
            )
    else:
        checkpoint_path = Path(str(config.checkpoint)).expanduser().resolve()
        load_fabric_checkpoint(model, checkpoint_path)
        model.to(device).eval()
        samples, sampling = _benchmark_direct(config, model, device)
        metadata = _metadata(
            config,
            timestamp=timestamp,
            model_label_value=model_label_value,
            device=device,
            checkpoint_path=checkpoint_path,
            result_dir=result_dir,
            sampling=sampling,
        )

    full_payload = {"metadata": metadata, "samples": samples}
    summary = {
        "metadata": metadata,
        **aggregate_results(samples, str(config.task.task_type)),
    }
    (result_dir / "full.json").write_text(
        json.dumps(full_payload, indent=2, allow_nan=False) + "\n"
    )
    (result_dir / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(f"Results written to {result_dir}", flush=True)
    return summary


@hydra.main(version_base=None, config_path="../../configs", config_name="benchmark")
def main(config: DictConfig) -> None:
    """Run the configured inference benchmark."""
    run(config)


if __name__ == "__main__":
    main()
