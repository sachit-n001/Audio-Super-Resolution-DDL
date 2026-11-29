#!/bin/bash
#SBATCH --job-name=audio-clap-fad
#SBATCH --account=m4431_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=audio-clap-fad-%j.out

set -euo pipefail
cd "$SCRATCH/audio-super-resolution"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mode="${1:?Specify smoke or study}"
srun "$SCRATCH/audio-eval-env/bin/python" -u evaluate_audio_clap_fad.py "$mode"
