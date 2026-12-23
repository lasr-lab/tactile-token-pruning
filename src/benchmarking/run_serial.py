"""Preflight and run the deployment inference matrix serially."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf


DEFAULT_TASKS = ("object_sitr", "pose_sitr", "force_faf", "feeling_of_success")
MODEL_NAMES = {
    "tiny": "vit_tiny_patch16_224",
    "small": "vit_small_patch16_224",
    "base": "vit_base_patch16_224",
    "large": "vit_large_patch16_224",
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass(frozen=True)
class BenchmarkSpec:
    task: str
    model_name: str
    scorer: str
    checkpoint: str
    overrides: tuple[str, ...] = ()


def _remote_listing(config: DictConfig, experiment_dir: PurePosixPath) -> list[str]:
    remote_path = (
        PurePosixPath(str(config.staging.remote_checkpoint_root)) / experiment_dir
    )
    result = subprocess.run(
        [
            str(config.staging.rsync_path),
            "-r",
            "--list-only",
            "-s",
            "--include=/*/",
            "--include=/*/checkpoints/",
            "--include=/*/checkpoints/best.ckpt",
            "--exclude=*",
            "--",
            f"{config.staging.source}:{remote_path.as_posix()}/",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        columns[4]
        for line in result.stdout.splitlines()
        if len(columns := line.split(maxsplit=4)) == 5
    ]


def _variants(
    config: DictConfig, task: str, model_name: str, methods: Sequence[str],
) -> Iterator[tuple[str, PurePosixPath, tuple[str, ...]]]:
    """Expand configured variants in the current task/model interpolation context."""
    context = OmegaConf.merge(config, {"task": {"name": task}, "model": {"name": model_name}})
    for variant in context.benchmark_suite.variants:
        if variant.method not in methods:
            continue
        values = variant.get("values", [None])
        if not values:
            raise ValueError(f"{variant.method}: empty sweep for {task}/{model_name}")
        for value in values:
            fields = {"task": task, "model": model_name, "seed": int(config.seed), "value": value}
            yield (
                str(variant.scorer),
                PurePosixPath(str(variant.checkpoint).format(**fields)),
                tuple(str(override).format(**fields) for override in variant.overrides),
            )


def collect_checkpoints(
    config: DictConfig,
    *,
    tasks: Sequence[str],
    model_sizes: Sequence[str],
    methods: Sequence[str] | None = None,
) -> list[BenchmarkSpec]:
    """Resolve every seed-42 checkpoint before launching any benchmark."""

    if int(config.seed) != 42:
        raise ValueError("serial benchmarking is fixed to seed 42 checkpoints")
    if not tasks or not model_sizes:
        raise ValueError("select at least one benchmark task and model")
    unknown_tasks = sorted(set(tasks) - {*DEFAULT_TASKS, "abs_pose"})
    unknown_sizes = sorted(set(model_sizes) - set(MODEL_NAMES))
    if unknown_tasks or unknown_sizes:
        raise ValueError(
            f"unsupported benchmark tasks {unknown_tasks} or models {unknown_sizes}"
        )

    available_methods = {variant.method for variant in config.benchmark_suite.variants}
    selected_methods = sorted(available_methods) if methods is None else methods
    if not selected_methods:
        raise ValueError("select at least one benchmark method")
    unknown_methods = sorted(set(selected_methods) - available_methods)
    if unknown_methods:
        raise ValueError(f"unsupported methods {unknown_methods}; available: {sorted(available_methods)}")

    specs: list[BenchmarkSpec] = []
    problems: list[str] = []
    staged = bool(config.staging.enabled)
    archive_root = Path(str(config.paths.archive_root)).expanduser().resolve()
    for task in tasks:
        for model_size in model_sizes:
            model_name = MODEL_NAMES[model_size]
            for scorer, experiment_dir, overrides in _variants(config, task, model_name, selected_methods):
                if staged:
                    try:
                        entries = _remote_listing(config, experiment_dir)
                    except subprocess.CalledProcessError as error:
                        problems.append(
                            f"{experiment_dir}: "
                            f"{(error.stderr or 'rsync listing failed').strip()}"
                        )
                        continue
                    run_names = sorted(
                        entry.rstrip("/")
                        for entry in entries
                        if entry != "." and "/" not in entry.rstrip("/")
                    )
                else:
                    local_dir = archive_root / experiment_dir
                    run_names = (
                        sorted(path.name for path in local_dir.iterdir() if path.is_dir())
                        if local_dir.is_dir()
                        else []
                    )
                if not run_names:
                    problems.append(f"{experiment_dir}: no run directories")
                    continue

                run_name = run_names[-1]
                relative_checkpoint = (
                    experiment_dir / run_name / "checkpoints" / "best.ckpt"
                )
                if staged:
                    expected = f"{run_name}/checkpoints/best.ckpt"
                    if expected not in entries:
                        problems.append(f"{experiment_dir}: missing {expected}")
                        continue
                    checkpoint = relative_checkpoint.as_posix()
                else:
                    checkpoint_path = archive_root / relative_checkpoint
                    if not checkpoint_path.is_file():
                        problems.append(f"{experiment_dir}: missing {checkpoint_path}")
                        continue
                    checkpoint = str(checkpoint_path.resolve())
                specs.append(BenchmarkSpec(task, model_name, scorer, checkpoint, overrides))

    if problems:
        raise ValueError("Checkpoint collection failed:\n- " + "\n- ".join(problems))
    return specs


def run(
    config: DictConfig,
    *,
    tasks: Sequence[str],
    model_sizes: Sequence[str],
    benchmark_overrides: Sequence[str],
    methods: Sequence[str] | None = None,
    dry_run: bool = False,
) -> None:
    specs = collect_checkpoints(
        config, tasks=tasks, model_sizes=model_sizes, methods=methods,
    )
    print(f"Discovered all {len(specs)} checkpoints.", flush=True)
    for index, spec in enumerate(specs, start=1):
        print(
            f"[{index}/{len(specs)}] {spec.task}, {spec.model_name}, {spec.scorer} "
            f"{' '.join(spec.overrides)}",
            flush=True,
        )
        command = [
            sys.executable,
            "-m",
            "src.benchmarking.run",
            *benchmark_overrides,
            f"task={spec.task}",
            f"scorer={spec.scorer}",
            *spec.overrides,
            f"model.name={spec.model_name}",
            f"checkpoint={spec.checkpoint}",
            "seed=42",
            "model.pretrained=false",
            "model.pretrained_normalization=true",
        ]
        if dry_run:
            print(shlex.join(command), flush=True)
        else:
            subprocess.run(command, check=True, cwd=str(PROJECT_ROOT))


def _comma_separated(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--models", help="comma-separated tiny,small,base,large; defaults to the suite's models")
    parser.add_argument("--suite", default="default", help="preset in configs/benchmark_suite (default, tome2, or beta)")
    parser.add_argument(
        "--methods",
        help="comma-separated subset of method names in the suite",
    )
    parser.add_argument("--dry-run", action="store_true", help="preflight checkpoints and print commands")
    arguments, overrides = parser.parse_known_args()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(
            config_name="benchmark_serial", overrides=[f"benchmark_suite={arguments.suite}", *overrides],
        )
    benchmark_overrides = [
        override for override in overrides
        if not override.lstrip("+~").startswith(("benchmark_suite=", "benchmark_suite."))
    ]
    run(
        config,
        tasks=_comma_separated(arguments.tasks),
        model_sizes=(
            _comma_separated(arguments.models)
            if arguments.models is not None else list(config.benchmark_suite.models)
        ),
        benchmark_overrides=benchmark_overrides,
        methods=None if arguments.methods is None else _comma_separated(arguments.methods),
        dry_run=arguments.dry_run,
    )


if __name__ == "__main__":
    main()
