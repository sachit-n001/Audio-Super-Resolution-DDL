#!/bin/bash
#SBATCH --job-name=audio-advanced50
#SBATCH --account=m4431_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=audio-advanced50-%A_%a.out

set -euo pipefail
cd "$SCRATCH/audio-super-resolution"

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MODEL_LAYERS=6
export MODEL_WIDTH=256
export USE_CONDITION=1

study="${1:?Specify smoke, attention, accumulation, or augmentation}"

if [[ "$study" == "smoke" ]]; then
    export MODEL_SEED=61
    export RUN_LABEL=smoke
    export RUN_UPDATES=3
    export RUN_WARMUP=1

    for case_number in 0 1 2 3 4; do
        export EXPERIMENT_CASE="$case_number"
        srun "$SCRATCH/perlmutter-class/dist_dl/bin/python" \
            -u train_audio_advanced50.py
    done
else
    task="${SLURM_ARRAY_TASK_ID:?Array task required}"
    export RUN_LABEL=study
    export RUN_UPDATES=10000
    export RUN_WARMUP=50

    case "$study" in
        attention)
            export EXPERIMENT_CASE=$((task % 2))
            export MODEL_SEED=$((61 + task / 2))
            ;;
        accumulation)
            export EXPERIMENT_CASE=$((2 + task % 2))
            export MODEL_SEED=$((61 + task / 2))
            ;;
        augmentation)
            export EXPERIMENT_CASE=4
            export MODEL_SEED=$((61 + task))
            ;;
        *)
            echo "Unknown study: $study"
            exit 1
            ;;
    esac

    srun "$SCRATCH/perlmutter-class/dist_dl/bin/python" \
        -u train_audio_advanced50.py
fi
