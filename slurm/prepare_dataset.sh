#!/bin/bash
#SBATCH -J audio_prepare
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -o logs/prepare_%j.out
#SBATCH -e logs/prepare_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source ../dist_dl/bin/activate

echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"

# Extract only the mixture audio files
echo "Extracting MUSDB18-HQ dataset..."

unzip -n data/musdb18hq.zip \
    'train/*/mixture.wav' \
    'test/*/mixture.wav' \
    -d data/musdb18hq

# Verify extracted song counts
echo "Training songs:"
find data/musdb18hq/train -name mixture.wav | wc -l

echo "Testing songs:"
find data/musdb18hq/test -name mixture.wav | wc -l

# Generate paired audio segments
echo "Starting dataset preprocessing..."

python -u scripts/prepare_dataset.py

# Verify processed segment counts
echo "Processed training segments:"
find data/processed/train -name '*.npz' | wc -l

echo "Processed testing segments:"
find data/processed/test -name '*.npz' | wc -l

echo "Dataset preparation complete"
echo "End time: $(date)"