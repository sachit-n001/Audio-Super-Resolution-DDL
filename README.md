# Audio Super-Resolution with Distributed Transformer Training

Rutgers University | ECE 534: Distributed Deep Learning | Fall 2026

## Project Overview

This project investigates audio super-resolution using a
modified nanoGPT Transformer and PyTorch Distributed Data
Parallel (DDP).

The objective is to reconstruct 44.1 kHz audio from 8 kHz
input while evaluating the performance and scalability
of distributed training on NERSC Perlmutter.

## Dataset

MUSDB18-HQ:
https://zenodo.org/records/3338373

- 150 songs
- 100 development songs and 50 held-out test songs
- 90 training songs and 10 validation songs
- Stereo audio converted to mono
- Audio divided into 2-second segments
- Input sample rate: 8,000 Hz
- Target sample rate: 44,100 Hz

| Dataset Split | Segments |
|---|---:|
| Training | 9,837 |
| Validation | 1,557 |
| Testing | 6,210 |
| Total | 17,604 |

## Model Architecture

The model adapts nanoGPT for continuous audio
reconstruction instead of text generation.

- 5,016,761 trainable parameters
- 6 Transformer blocks
- 8 bidirectional attention heads per block
- Embedding dimension: 256
- Patch size: 441 samples
- 200 patches per audio segment
- Residual waveform reconstruction
- L1 reconstruction loss

### Processing Pipeline

8 kHz input (16,000 samples)
-> Linear interpolation
-> 44.1 kHz waveform (88,200 samples)
-> Audio patch embedding
-> Transformer blocks
-> Residual prediction
-> Reconstructed 44.1 kHz audio

## Distributed Training

Experiments were conducted on NVIDIA A100 GPUs
using NERSC Perlmutter.

- PyTorch Distributed Data Parallel
- NCCL communication backend
- Slurm job scheduling
- Fixed global batch size: 32
- Training epochs: 10
- Learning rate: 0.0003
- Optimizer: AdamW
- FP32 training
- 3,070 training steps per configuration
- 98,240 processed training samples per configuration

## Performance Results

| Metric | 1 GPU | 4 GPUs | 8 GPUs |
|---|---:|---:|---:|
| Training time (seconds) | 3752.97 | 2166.77 | 1175.35 |
| Throughput (samples/s) | 26.18 | 45.34 | 83.58 |
| Speedup | 1.00x | 1.73x | 3.19x |
| Scaling efficiency | 100% | 43.30% | 39.91% |
| Best validation loss | 0.006152 | 0.006146 | 0.006139 |

Using eight GPUs reduced measured training time by
approximately 68.7% while maintaining similar
model convergence.

### Training Time

![Training Time](results/performance/training_time.png)

### Throughput

![Throughput](results/performance/throughput.png)

### Speedup

![Speedup](results/performance/speedup.png)

### Scaling Efficiency

![Scaling Efficiency](results/performance/scaling_efficiency.png)

### GPU Utilization

![GPU Utilization](results/performance/gpu_utilization.png)

Average logged GPU utilization:

- 1 GPU: 1.27% (separate one-epoch benchmark)
- 4 GPUs: 62.78% (10-epoch training)
- 8 GPUs: 66.40% (10-epoch training)

The original single-GPU monitoring command failed.
A separate benchmark was conducted to obtain its
utilization measurement. These utilization measurements
are therefore not strictly equivalent comparisons.

### Training Loss

![Training Loss](results/performance/train_loss.png)

### Validation Loss

![Validation Loss](results/performance/val_loss.png)

## Audio Reconstruction Evaluation

The best eight-GPU checkpoint was evaluated on
100 randomly selected held-out test segments.

| Metric | Linear Interpolation | Transformer |
|---|---:|---:|
| Waveform MAE | 0.019995 | 0.010450 |
| Spectral distance (dB) | 16.9133 | 20.6312 |

The Transformer reduced waveform reconstruction
error by approximately 47.74%.

However, spectral distance increased, indicating
limitations in frequency-domain reconstruction.

## GPU Resource Usage

- Total allocated GPU-hours: 12.20
- Main training experiments: 9.81 GPU-hours
- Dataset preparation: 1.81 GPU-hours
- Testing, benchmarking and evaluation: 0.57 GPU-hours

GPU-hours were calculated using Slurm job elapsed
time multiplied by the number of allocated GPUs.
These represent allocated resources, not active
GPU computation or NERSC billing hours.

## Audio Demonstration

A continuous 30-second section of the held-out song
Arise - Run Run Run was reconstructed using the
best eight-GPU checkpoint.

| Metric | Linear Interpolation | Transformer |
|---|---:|---:|
| Waveform MAE | 0.013160 | 0.005368 |
| Spectral distance (dB) | 19.6822 | 17.4774 |

The demonstration achieved a 59.21% reduction in
waveform error and a 2.20 dB reduction in spectral
distance.

Informal listening indicated improved clarity over
linear interpolation, although the reconstructed
audio remained below the original recording quality.

This individual example is not representative of
the entire test set and is reported separately from
the 100-sample evaluation.

## Repository Structure

- models/: Transformer architecture
- scripts/: Dataset preparation and performance analysis
- slurm/: NERSC training and evaluation job scripts
- results/: Experimental graphs and numerical summaries
- train.py: Single-GPU and distributed training
- evaluate.py: Held-out audio reconstruction evaluation
- demo.py: Continuous 30-second audio demonstration

## Reproducing the Experiments

The experiments used Python 3.12, PyTorch, NumPy,
SciPy, SoundFile, and Matplotlib.

Download MUSDB18-HQ from its official source and place
the archive at data/musdb18hq.zip.

The Slurm scripts assume a Python virtual environment
at ../dist_dl and an authorized NERSC GPU allocation.
Adjust these settings for your environment.

### Prepare the Dataset

```bash
mkdir -p data logs
sbatch --time=02:00:00 slurm/prepare_dataset.sh
```

Wait for dataset preparation to finish before training.

### Train the Model

```bash
sbatch slurm/train_1gpu.sh
sbatch slurm/train_4gpu.sh
sbatch slurm/train_8gpu.sh
```

### Evaluate the Model

After training completes:

```bash
sbatch slurm/evaluate.sh
```

### Run the GPU Utilization Benchmark

Run `sbatch slurm/benchmark_1gpu.sh` and wait for completion.

### Generate Performance Graphs

```bash
python scripts/plot_performance.py \
    --job_1gpu 62382852 \
    --job_4gpu 62382943 \
    --job_8gpu 62382976 \
    --benchmark_1gpu 62451509
```

Replace these job IDs with the corresponding IDs
when reproducing the experiments.

### Audio Demonstration

Run `python demo.py` after eight-GPU training, inside a GPU allocation with the virtual environment activated.

## Limitations

- Distributed training achieved sublinear scaling.
- Communication and data-loading bottlenecks were
  not independently measured.
- Single-GPU utilization was measured separately.
- Waveform reconstruction improved, but spectral
  reconstruction did not outperform interpolation.
- The model processes fixed two-second audio segments.
- Perceptual audio quality was not formally evaluated.

## Conclusion

The project successfully implemented and evaluated
distributed Transformer training for audio super-resolution.

Eight-GPU training achieved a 3.19x speedup over
single-GPU training while maintaining comparable
validation loss.

The results demonstrate the benefits of distributed
training and highlight the challenges of reconstructing
missing high-frequency audio information.

## References and Acknowledgments

- nanoGPT: https://github.com/karpathy/nanoGPT
- MUSDB18-HQ: https://zenodo.org/records/3338373
- PyTorch: https://pytorch.org/
- NERSC Perlmutter: https://docs.nersc.gov/

The nanoGPT license is retained in the models directory.

Dataset audio and trained model checkpoints are not
included in this public repository.
