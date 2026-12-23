#!/bin/bash
#SBATCH --job-name=ttp
#SBATCH --output=slurm/%A_%a.out
#SBATCH --error=slurm/%A_%a.err
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=187000M
#SBATCH --time=1:00:00
#SBATCH --mail-user=max.haufe@tu-dresden.de
#SBATCH --mail-type=FAIL

set -euo pipefail

if (($# < 3)); then
    printf 'run.slurm requires mode, task config, and scorer config.\n' >&2
    exit 2
fi

mode=$1
task_config=$2
scorer_config=$3
shift 3
user_overrides=("$@")

repo_root=${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}
cd "$repo_root"
source scripts/slurm/_profiles.sh

task_id=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set}
slurm_resolve_profile "$task_config" "$scorer_config" "$task_id"

module load release/2026.lua
module load Anaconda3/2025.06-1.lua

python=/data/cat/ws/maha688h-ttp/e/ttp/bin/python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export LD_LIBRARY_PATH="/data/cat/ws/maha688h-ttp/e/ttp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

base_overrides=(
    paths=capella
    "${user_overrides[@]}"
    "${PROFILE_HYDRA_OVERRIDES[@]}"
    "loader.num_workers=${SLURM_CPUS_PER_TASK}"
    trainer.accelerator=cuda
    trainer.devices=1
)

printf '%s task %s: %s\n' "$mode" "$task_id" "${PROFILE_HYDRA_OVERRIDES[*]}"

resolve_training_identity() {
    local resolved_config
    resolved_config=$(
        "$python" -m src.train_task --cfg job --resolve "${base_overrides[@]}"
    )
    experiment_root=$(sed -n 's/^experiment_root: //p' <<< "$resolved_config")
    experiment_name=$(sed -n 's/^experiment_name: //p' <<< "$resolved_config")
}

case "$mode" in
    train)
        srun "$python" -m src.train_task "${base_overrides[@]}"
        ;;
    train_test)
        resolve_training_identity
        run_dir="\${experiment_root}/${experiment_name}/$(date +%Y-%m-%d_%H-%M-%S)"
        srun "$python" -m src.train_task \
            "${base_overrides[@]}" \
            "hydra.run.dir=${run_dir}"
        srun "$python" -m src.test_task \
            "${base_overrides[@]}" \
            evaluation_split=test \
            "checkpoint.dir=${run_dir}/checkpoints" \
            "hydra.run.dir=${run_dir}/test"
        ;;
    test)
        resolve_training_identity
        experiment_dir="${experiment_root}/${experiment_name}"
        shopt -s nullglob
        checkpoints=("$experiment_dir"/*/checkpoints/best.ckpt)
        shopt -u nullglob
        if ((${#checkpoints[@]} == 0)); then
            printf 'No checkpoint found under %s\n' "$experiment_dir" >&2
            exit 1
        fi
        checkpoint_path=${checkpoints[$((${#checkpoints[@]} - 1))]}
        checkpoint_dir=${checkpoint_path%/best.ckpt}
        run_dir=${checkpoint_dir%/checkpoints}
        printf 'Test checkpoint: %s\n' "$checkpoint_path"
        srun "$python" -m src.test_task \
            "${base_overrides[@]}" \
            evaluation_split=test \
            "checkpoint.dir=${checkpoint_dir}" \
            "hydra.run.dir=${run_dir}/test"
        ;;
    drop_in)
        srun "$python" -m src.drop_in_task \
            "${base_overrides[@]}" \
            evaluation_split=test
        ;;
    *)
        printf 'Unsupported mode: %s\n' "$mode" >&2
        exit 2
        ;;
esac
