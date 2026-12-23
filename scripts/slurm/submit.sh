#!/bin/bash

set -euo pipefail

usage() {
    printf 'Usage: %s [--dry-run] <train|test|train_test|drop_in> <task-config> <scorer-config> [Hydra overrides...]\n' \
        "${0##*/}" >&2
}

dry_run=false
if [[ ${1:-} == --dry-run ]]; then
    dry_run=true
    shift
fi
if (($# < 3)); then
    usage
    exit 2
fi

mode=$1
task_config=$2
scorer_config=$3
shift 3

case "$mode" in
    train) time_limit=4:00:00; mode_code=tr ;;
    train_test) time_limit=20:00:00; mode_code=trte ;;
    test | drop_in) time_limit=1:00:00; mode_code=te ;;
    *)
        printf 'Unsupported mode: %s\n' "$mode" >&2
        usage
        exit 2
        ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../.." && pwd)
if [[ ! -f "${repo_root}/configs/task/${task_config}.yaml" ]]; then
    printf 'Task config does not exist: configs/task/%s.yaml\n' "$task_config" >&2
    exit 2
fi
if [[ ! -f "${repo_root}/configs/scorer/${scorer_config}.yaml" ]]; then
    printf 'Scorer config does not exist: configs/scorer/%s.yaml\n' \
        "$scorer_config" >&2
    exit 2
fi

source "${script_dir}/_profiles.sh"
slurm_resolve_profile "$task_config" "$scorer_config" 0
array_size=$(slurm_profile_size "$scorer_config")

# Keep naming independent of Python/the training environment on the login node.
# These defaults and presets mirror configs/{train_task,experiment,study,tome}.
declare -A naming_overrides=()
for override in "$@"; do
    key=${override%%=*}
    key=${key#+}
    key=${key#+}
    case "$key" in
        experiment | study | tome | model.name | model.pretrained | \
            experiment.model_pretrained | tome.enabled)
            naming_overrides[$key]=${override#*=}
            ;;
    esac
done

model_name=vit_tiny_patch16_224
pretrained=true
tome_enabled=false
case "${naming_overrides[experiment]:-pretrain}" in
    pretrain) ;;
    scratch) pretrained=false ;;
    anytouch) model_name=anytouch_vit_large_patch14_224 ;;
    *)
        printf 'Unsupported experiment for job naming: %s\n' \
            "${naming_overrides[experiment]}" >&2
        exit 2
        ;;
esac
case "${naming_overrides[study]:-}" in
    tome)
        model_name=vit_tiny_patch16_224
        tome_enabled=true
        ;;
esac
case "${naming_overrides[tome]:-}" in
    enabled) tome_enabled=true ;;
    disabled) tome_enabled=false ;;
esac

# Hydra applies explicit fields after presets, irrespective of CLI order.
model_name=${naming_overrides[model.name]:-$model_name}
pretrained=${naming_overrides[experiment.model_pretrained]:-$pretrained}
tome_enabled=${naming_overrides[tome.enabled]:-$tome_enabled}
if [[ $mode == train || $mode == train_test ]]; then
    pretrained=${naming_overrides[model.pretrained]:-$pretrained}
fi
# Test/drop-in construction disables weight downloads; label the training regime.
case "${pretrained,,}" in
    true) pretrain_code=pt ;;
    false) pretrain_code=sc ;;
    *)
        printf 'Unsupported pretrained value for job naming: %s\n' "$pretrained" >&2
        exit 2
        ;;
esac

case "$model_name" in
    *_tiny_*) model_size=T ;;
    *_small_*) model_size=S ;;
    *_base_*) model_size=B ;;
    *_large_*) model_size=L ;;
    *)
        printf 'Unsupported model size for job naming: %s\n' "$model_name" >&2
        exit 2
        ;;
esac

task_code=$task_config
case "$task_config" in
    object_sitr) task_code=obj ;;
    pose_sitr) task_code=pos ;;
    abs_pose) task_code=abs ;;
    force_faf) task_code=fce ;;
    feeling_of_success) task_code=grp ;;
esac
scorer_code=$scorer_config
case "$scorer_config" in
    dense) scorer_code=dns ;;
    random) scorer_code=rnd ;;
    brightness_saturation) scorer_code=bs ;;
    fixed_threshold) scorer_code=fxd ;;
    otsu) scorer_code=ttp ;;
    otsu_beta) scorer_code=bttp2 ;;
esac

additional_info=-
if [[ $mode == drop_in ]]; then
    additional_info=drp
elif [[ ${tome_enabled,,} == true ]]; then
    additional_info=tome
fi
job_name="${mode_code}-${task_code}-${scorer_code}-${model_size}-${pretrain_code}-${additional_info}"

sbatch_command=(
    sbatch
    "--array=0-$((array_size - 1))"
    "--time=${time_limit}"
    "--job-name=${job_name}"
    "${script_dir}/run.slurm"
    "$mode"
    "$task_config"
    "$scorer_config"
    "$@"
)

if [[ $dry_run == true ]]; then
    printf 'cd %q\n' "$repo_root"
    printf '%q ' "${sbatch_command[@]}"
    printf '\n'
else
    cd "$repo_root"
    "${sbatch_command[@]}"
fi
