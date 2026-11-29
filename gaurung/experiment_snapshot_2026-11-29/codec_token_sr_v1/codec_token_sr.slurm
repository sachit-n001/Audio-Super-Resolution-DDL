#!/bin/bash
#SBATCH --job-name=codec-token-sr
#SBATCH --account=m4431_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=codec-token-sr-%A_%a.out
set -euo pipefail
cd "$SCRATCH/audio-super-resolution"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
srun "$SCRATCH/audio-eval-env/bin/python" -u   "$SCRATCH/audio-super-resolution/codec_token_sr_v1/codec_token_sr.py" "${1:?Stage required}"
