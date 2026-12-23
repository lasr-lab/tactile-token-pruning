#!/bin/bash

IFS=' ' read -r -a SEEDS <<< "${SLURM_SEEDS:-41 42 43}"
GENERIC_PERCENTAGES=(99 95 90 80 50 20)
GENERIC_FIXED_THRESHOLDS=(5 10 15 20 25 30)

# Beta grids target 99%, 95%, 90%, 50%, 20% pruned, omitting the beta=0 Otsu anchor.

# Supplied Otsu mean true_pruned_tokens anchor: 151/196.
OBJECT_SITR_PERCENTAGES=(99 95 90 77.04081632653062 50 20)
OBJECT_SITR_FIXED_THRESHOLDS=(
    33.55895233154297
    21.809528350830078
    16.673160552978516
    11.027769088745117
    5.778472423553467
    2.9603047370910645
)
OBJECT_SITR_OTSU_BETAS=(
    0.955357139930129
    0.7765957340598106
    0.553571417927742
    -0.35185189545154577
    -0.7420381605625154
)

# Supplied Otsu mean true_pruned_tokens anchor: 162/196.
POSE_SITR_PERCENTAGES=(99 95 90 82.6530612244898 50 20)
POSE_SITR_FIXED_THRESHOLDS=(
    35.92072296142578
    22.539663314819336
    16.174640655517578
    10.524383544921875
    4.4431681632995605
    2.8830862045288086
)
POSE_SITR_OTSU_BETAS=(
    0.9531250018626451
    0.7499999850988387
    0.4531250298023225
    -0.34180788695812225
    -0.7011173665523528
)

# Measured single-frame Otsu mean: 172.10208333333333/196, rounded to 172.
ABS_POSE_PERCENTAGES=(99 95 90 87.75510204081633 50 20)
ABS_POSE_FIXED_THRESHOLDS=(
    32.642555236816406
    18.896194458007812
    12.382781982421875
    10.709477424621582
    4.125754356384277
    2.675023317337036
)
ABS_POSE_OTSU_BETAS=(
    0.9166666604578495
    0.5833332985639571
    0.16379305720329276
    -0.43055553734302526
    -0.7734375298023224
)

# Supplied Otsu mean true_pruned_tokens anchor: 238/300.
FORCE_FAF_PERCENTAGES=(99 95 90 79.33333333333333 50 20)
FORCE_FAF_FIXED_THRESHOLDS=(
    24.6541748046875
    14.905156135559082
    10.668503761291504
    6.311546325683594
    3.181812286376953
    2.3428592681884766
)
FORCE_FAF_OTSU_BETAS=(
    0.9513274375349284
    0.7562500163912773
    0.51242233812809
    -0.37096770107746124
    -0.7481884062290192
)

# Measured Otsu mean_gray test anchor: 143.16997/196 per view, rounded to 143.
FEELING_OF_SUCCESS_PERCENTAGES=(99 95 90 72.9591836734694 50 20)
FEELING_OF_SUCCESS_FIXED_THRESHOLDS=(
    47.35688781738281
    28.850996017456055
    20.225921630859375
    9.025222778320312
    3.986328125
    1.3098866939544678
)
FEELING_OF_SUCCESS_OTSU_BETAS=(
    0.9623655918985605
    0.8109756186604501
    0.6214285641908647
    -0.31557382643222814
    -0.7275862991809846
)

slurm_profile_size() {
    local configs_per_seed=1
    case "$1" in
        random | brightness_saturation)
            configs_per_seed=${#GENERIC_PERCENTAGES[@]}
            ;;
        fixed_threshold)
            configs_per_seed=${#GENERIC_FIXED_THRESHOLDS[@]}
            ;;
        otsu_beta)
            configs_per_seed=${#OBJECT_SITR_OTSU_BETAS[@]}
            ;;
    esac
    printf '%d\n' "$((${#SEEDS[@]} * configs_per_seed))"
}

slurm_resolve_profile() {
    local task=$1 scorer=$2 index=$3
    local size
    size=$(slurm_profile_size "$scorer")
    if [[ ! $index =~ ^[0-9]+$ ]] || ((index >= size)); then
        printf 'Array index %s is outside the %s profile (0-%s).\n' \
            "$index" "$scorer" "$((size - 1))" >&2
        return 1
    fi

    local seed_index grid_index seed
    local -a percentages fixed_thresholds betas=()
    percentages=("${GENERIC_PERCENTAGES[@]}")
    fixed_thresholds=("${GENERIC_FIXED_THRESHOLDS[@]}")
    case "$task" in
        object_sitr)
            percentages=("${OBJECT_SITR_PERCENTAGES[@]}")
            fixed_thresholds=("${OBJECT_SITR_FIXED_THRESHOLDS[@]}")
            betas=("${OBJECT_SITR_OTSU_BETAS[@]}")
            ;;
        pose_sitr)
            percentages=("${POSE_SITR_PERCENTAGES[@]}")
            fixed_thresholds=("${POSE_SITR_FIXED_THRESHOLDS[@]}")
            betas=("${POSE_SITR_OTSU_BETAS[@]}")
            ;;
        abs_pose)
            percentages=("${ABS_POSE_PERCENTAGES[@]}")
            fixed_thresholds=("${ABS_POSE_FIXED_THRESHOLDS[@]}")
            betas=("${ABS_POSE_OTSU_BETAS[@]}")
            ;;
        force_faf)
            percentages=("${FORCE_FAF_PERCENTAGES[@]}")
            fixed_thresholds=("${FORCE_FAF_FIXED_THRESHOLDS[@]}")
            betas=("${FORCE_FAF_OTSU_BETAS[@]}")
            ;;
        feeling_of_success)
            percentages=("${FEELING_OF_SUCCESS_PERCENTAGES[@]}")
            fixed_thresholds=("${FEELING_OF_SUCCESS_FIXED_THRESHOLDS[@]}")
            betas=("${FEELING_OF_SUCCESS_OTSU_BETAS[@]}")
            ;;
    esac

    PROFILE_HYDRA_OVERRIDES=("task=${task}" "scorer=${scorer}")
    case "$scorer" in
        random | brightness_saturation)
            seed_index=$((index / ${#percentages[@]}))
            grid_index=$((index % ${#percentages[@]}))
            PROFILE_HYDRA_OVERRIDES+=(
                "scorer.prune_percentage=${percentages[$grid_index]}"
            )
            ;;
        fixed_threshold)
            seed_index=$((index / ${#fixed_thresholds[@]}))
            grid_index=$((index % ${#fixed_thresholds[@]}))
            PROFILE_HYDRA_OVERRIDES+=(
                "scorer.threshold=${fixed_thresholds[$grid_index]}"
            )
            ;;
        otsu_beta)
            if ((${#betas[@]} == 0)); then
                printf 'No calibrated beta grid for %s.\n' "$task" >&2
                return 1
            fi
            seed_index=$((index / ${#betas[@]}))
            grid_index=$((index % ${#betas[@]}))
            PROFILE_HYDRA_OVERRIDES+=(
                "scorer.beta=${betas[$grid_index]}"
            )
            ;;
        *)
            seed_index=$index
            ;;
    esac
    seed=${SEEDS[$seed_index]}
    PROFILE_HYDRA_OVERRIDES+=("seed=${seed}")
}
