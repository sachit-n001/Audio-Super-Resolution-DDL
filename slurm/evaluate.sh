#!/bin/bash
#SBATCH -J audio_eval
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH -t 00:30:00
#SBATCH -o logs/evaluate_%j.out
#SBATCH -e logs/evaluate_%j.err

set -e

cd "$SLURM_SUBMIT_DIR"

source ../dist_dl/bin/activate

export OMP_NUM_THREADS=4

echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"

nvidia-smi

srun python -u evaluate.py \
    --checkpoint checkpoints/8gpu/best.pt \
    --data_dir data/processed \
    --out_dir outputs/evaluation \
    --num_samples 100

echo "Evaluation complete"
echo "End time: $(date)"
