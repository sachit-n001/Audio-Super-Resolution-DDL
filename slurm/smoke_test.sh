#!/bin/bash
#SBATCH -J audio_smoke
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH -t 00:15:00
#SBATCH -o logs/smoke_%j.out
#SBATCH -e logs/smoke_%j.err

set -e

cd "$SLURM_SUBMIT_DIR"

source ../dist_dl/bin/activate

export OMP_NUM_THREADS=4

echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "Allocated GPU: $SLURM_JOB_GPUS"

nvidia-smi -i "$SLURM_JOB_GPUS"

# Monitor allocated GPU
nvidia-smi -i "$SLURM_JOB_GPUS" \
    --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total \
    --format=csv \
    -l 1 > "logs/gpu_smoke_${SLURM_JOB_ID}.csv" &

MONITOR_PID=$!

trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

# Run short training test
srun python -u train.py \
    --batch_size 32 \
    --epochs 1 \
    --learning_rate 0.0003 \
    --num_workers 4 \
    --max_steps 50 \
    --max_val_steps 10 \
    --out_dir checkpoints/smoke

echo "Smoke test complete"
echo "End time: $(date)"