#!/bin/bash
#SBATCH --job-name=audio-extended-ddp
#SBATCH --account=m4431_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=audio-extended-ddp-%A_%a.out

set -euo pipefail
cd "$SCRATCH/audio-super-resolution"

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MODEL_LAYERS=6
export MODEL_WIDTH=256
export USE_CONDITION=1

family="${1:?Specify scale8 or combined4}"
mode="${2:?Specify smoke or study}"

case "$family" in
    scale8)
        [[ "$SLURM_NNODES" -eq 2 ]]
        ;;
    combined4)
        [[ "$SLURM_NNODES" -eq 1 ]]
        ;;
    *)
        echo "Unknown study: $family"
        exit 1
        ;;
esac

mapfile -t allocated_nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export DDL_MASTER_ADDR="${allocated_nodes[0]}"
export DDL_MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

run_case() {
    srun --nodes="$SLURM_NNODES" \
      --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
      --gpus-per-node=4 --gpu-bind=none \
      --kill-on-bad-exit=1 \
      bash -c '
        exec "$SCRATCH/perlmutter-class/dist_dl/bin/python" \
          -m torch.distributed.run \
          --nnodes="$SLURM_NNODES" \
          --nproc_per_node=4 \
          --node_rank="$SLURM_NODEID" \
          --master_addr="$DDL_MASTER_ADDR" \
          --master_port="$DDL_MASTER_PORT" \
          train_audio_extended50_ddp.py
      '
}

if [[ "$mode" == "smoke" ]]; then
    export MODEL_SEED=61
    export RUN_LABEL="${family}_smoke"
    export RUN_UPDATES=3
    export RUN_WARMUP=1

    if [[ "$family" == "scale8" ]]; then
        cases=(2 3 4)
    else
        cases=(0 1)
    fi

    for case_number in "${cases[@]}"; do
        export EXPERIMENT_CASE="$case_number"
        run_case
    done

elif [[ "$mode" == "study" ]]; then
    task="${SLURM_ARRAY_TASK_ID:?Array task required}"

    if [[ "$family" == "scale8" ]]; then
        [[ "$task" -ge 0 && "$task" -le 8 ]]
        export EXPERIMENT_CASE=$((2 + task % 3))
        export MODEL_SEED=$((61 + task / 3))
    else
        [[ "$task" -ge 0 && "$task" -le 5 ]]
        export EXPERIMENT_CASE=$((task % 2))
        export MODEL_SEED=$((61 + task / 2))
    fi

    export RUN_LABEL="${family}_study"
    export RUN_UPDATES=10000
    export RUN_WARMUP=50
    run_case
else
    echo "Unknown mode: $mode"
    exit 1
fi
