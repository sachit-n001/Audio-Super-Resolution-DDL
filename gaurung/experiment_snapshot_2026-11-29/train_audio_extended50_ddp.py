import ast
import csv
import json
import math
import os
import subprocess
import sys
import time
import wave
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from contextlib import nullcontext
from torch.nn.attention import sdpa_kernel, SDPBackend

CASE = int(os.environ["EXPERIMENT_CASE"])
assert CASE in (0, 1, 2, 3, 4)
BACKEND = SDPBackend.FLASH_ATTENTION if CASE == 1 else SDPBackend.MATH
PRECISION = "bf16" if CASE in (0, 1) else "fp32"
MICROBATCH = None  # Set after distributed initialization.
AUGMENT = CASE == 4
CASE_NAME = [
    "math_bf16", "flash_bf16", "full_fp32",
    "accum_fp32", "augment_fp32"
][CASE]

repo = Path(os.environ['SCRATCH']) / 'audio-super-resolution-nanogpt'
sys.path.insert(0, str(repo))
from model import Block, GPTConfig
RATE, PATCH, PATCHES, WIDTH, STEPS = (44100, 128, 64, 128, 100)
WIDTH = int(os.environ.get('MODEL_WIDTH', '128'))
LAYERS = int(os.environ.get('MODEL_LAYERS', '3'))
HEADS = 4
SEED = int(os.environ.get('MODEL_SEED', '45'))
CONDITION_ENABLED = os.environ.get('USE_CONDITION', '1') == '1'
LENGTH = PATCH * PATCHES
BATCH = 128
UPDATES = int(os.environ.get("RUN_UPDATES", "10000"))
WARMUP = int(os.environ.get("RUN_WARMUP", "50"))
model_source = Path('train_audio_scaled.py').read_text()
assert model_source.count('n_layer=3,') == 1
assert model_source.count('n_head=4,') == 1
model_source = model_source.replace('n_layer=3,', 'n_layer=LAYERS,', 1)
model_source = model_source.replace('n_head=4,', 'n_head=HEADS,', 1)
tree = ast.parse(model_source)
model_class = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'AudioDenoiser'))
exec(compile(ast.Module(body=[model_class], type_ignores=[]), 'train_audio_scaled.py', 'exec'))
if not torch.cuda.is_available():
    raise RuntimeError('Run this script through the GPU batch job.')
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
local_rank = int(os.environ["LOCAL_RANK"])
assert world in (4, 8)
local_world = int(os.environ["LOCAL_WORLD_SIZE"])
assert local_world == 4
visible = torch.cuda.device_count()
assert visible >= local_world
gpu_index = 0 if visible == 1 else local_rank
torch.cuda.set_device(gpu_index)
device = torch.device("cuda", gpu_index)
dist.init_process_group(backend="nccl")
assert BATCH % world == 0
LOCAL_BATCH = BATCH // world
MICROBATCH = LOCAL_BATCH // 4 if CASE == 3 else LOCAL_BATCH
out = Path("runs") / f"extended50_ddp_w{world}_{os.environ.get('RUN_LABEL', 'study')}_{CASE_NAME}_seed{SEED}_{os.environ['SLURM_JOB_ID']}"
out.mkdir(parents=True, exist_ok=True)
data_dir = Path('data/multiclip_50songs')

def load_split(name):
    array = np.load(data_dir / f'{name}.npy', allow_pickle=False)
    if array.ndim != 2 or array.shape[1] != LENGTH:
        raise ValueError(f'Unexpected {name} shape: {array.shape}')
    if not np.isfinite(array).all():
        raise ValueError(f'Nonfinite samples in {name}')
    return torch.tensor(array, dtype=torch.float32, device=device)
train = load_split('train')
validation = load_split('validation')
manifest = json.loads((data_dir / 'manifest.json').read_text())
train_songs = {item['song'] for item in manifest['train']}
val_songs = {item['song'] for item in manifest['validation']}
assert train_songs.isdisjoint(val_songs), 'Song leakage!'
freqs = torch.fft.rfftfreq(LENGTH, d=1 / RATE, device=device)
high_mask = freqs >= RATE / 4

def highpass(x):
    return torch.fft.irfft(torch.fft.rfft(x) * high_mask, n=LENGTH)
train_high = highpass(train)
train_low = train - train_high
val_high = highpass(validation)
val_low = validation - val_high
residual_scale = train_high.square().mean().sqrt().clamp_min(1e-06)
condition_scale = train_low.square().mean().sqrt().clamp_min(1e-06)
clean_train = train_high / residual_scale
condition_train = train_low / condition_scale
grid = torch.linspace(0, STEPS, STEPS + 1, device=device) / STEPS
curve = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
curve = curve / curve[0]
beta = (1 - curve[1:] / curve[:-1]).clamp(1e-05, 0.999)
alpha = 1 - beta
alpha_bar = alpha.cumprod(0)
model = AudioDenoiser().to(device)
model = DDP(model, device_ids=[gpu_index])
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
print(f'GPU: {torch.cuda.get_device_name()}', flush=True)
print(f'Train clips: {len(train)}; validation clips: {len(validation)}')
print(f'Global batch: {BATCH}; updates: {UPDATES}; warmup: {WARMUP}')
print(f'Residual scale: {residual_scale.item():.9e}', flush=True)
assert 0 <= WARMUP < UPDATES
assert LOCAL_BATCH % MICROBATCH == 0

# Separate streams preserve matched data/noise draws across configurations.
draw_rng = torch.Generator(device=device).manual_seed(SEED + 1000)
augment_rng = torch.Generator(device=device).manual_seed(SEED + 2000)

print(f"Case={CASE_NAME} Seed={SEED} Precision={PRECISION} "
      f"Effective batch={BATCH} Microbatch={MICROBATCH}", flush=True)

model.train()
loss_rows = []
torch.cuda.synchronize()
training_start = time.perf_counter()

for step in range(UPDATES):
    if step == WARMUP:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        measured_start = time.perf_counter()

    indices = torch.randint(
        len(train), (BATCH,), device=device, generator=draw_rng
    )
    clean = clean_train[indices]
    condition = condition_train[indices]

    if AUGMENT:
        # Apply the same gain and polarity to target and conditioning.
        # Draw a new transform for each sampled clip at every update.
        gain_db = 6 * torch.rand(
            (BATCH, 1), device=device, generator=augment_rng
        ) - 3
        gain = torch.pow(10.0, gain_db / 20)
        polarity = 2 * torch.randint(
            0, 2, (BATCH, 1), device=device, generator=augment_rng
        ) - 1
        transform = gain * polarity
        clean = clean * transform
        condition = condition * transform

    t = torch.randint(
        STEPS, (BATCH,), device=device, generator=draw_rng
    )
    a = alpha_bar[t, None]
    noise = torch.randn(
        clean.shape, device=device, generator=draw_rng
    )
    noisy = a.sqrt() * clean + (1 - a).sqrt() * noise

    section_rank = slice(rank * LOCAL_BATCH, (rank + 1) * LOCAL_BATCH)
    noisy = noisy[section_rank]
    clean = clean[section_rank]
    condition = condition[section_rank]
    t = t[section_rank]

    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)

    for offset in range(0, LOCAL_BATCH, MICROBATCH):
        section = slice(offset, offset + MICROBATCH)
        sync_context = (
            model.no_sync()
            if offset + MICROBATCH < LOCAL_BATCH
            else nullcontext()
        )
        with sync_context:
            with sdpa_kernel(BACKEND):
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=PRECISION == "bf16"
                ):
                    prediction = model(
                        noisy[section], condition[section], t[section]
                    )
                    micro_loss = (
                        prediction.float() - clean[section]
                    ).square().mean()
                weighted_loss = micro_loss * (MICROBATCH / LOCAL_BATCH)
                weighted_loss.backward()
        total_loss += weighted_loss.detach()

    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step == 0 or (step + 1) % 100 == 0:
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        value = (total_loss / world).item()
        if not math.isfinite(value):
            raise RuntimeError("Non-finite training loss")
        loss_rows.append((step + 1, value))
        print(f"step={step + 1} loss={value:.8f}", flush=True)

torch.cuda.synchronize()
training_end = time.perf_counter()
measured_seconds = training_end - measured_start
peak_gib = torch.cuda.max_memory_allocated() / 2 ** 30
# Record the slowest worker's time and largest allocated-memory peak.
summary = torch.tensor(
    [measured_seconds, peak_gib, training_end - training_start],
    dtype=torch.float64, device=device
)
dist.all_reduce(summary, op=dist.ReduceOp.MAX)
measured_seconds, peak_gib, total_training_seconds = summary.tolist()
model = model.module
dist.barrier()
dist.destroy_process_group()
if rank != 0:
    sys.exit(0)

model.eval()
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
torch.manual_seed(1234)
torch.cuda.manual_seed_all(1234)
with torch.no_grad():
    condition = val_low / condition_scale
    x = torch.randn_like(val_low)
    for i in reversed(range(STEPS)):
        t = torch.full((len(validation),), i, device=device, dtype=torch.long)
        clean = model(x, condition if CONDITION_ENABLED else torch.zeros_like(condition), t)
        previous = alpha_bar[i - 1] if i > 0 else torch.ones((), device=device)
        denominator = 1 - alpha_bar[i]
        mean = previous.sqrt() * beta[i] / denominator * clean + alpha[i].sqrt() * (1 - previous) / denominator * x
        if i > 0:
            variance = beta[i] * (1 - previous) / denominator
            x = mean + variance.sqrt() * torch.randn_like(x)
        else:
            x = mean
    reconstructed = val_low + highpass(x * residual_scale)
    if not torch.isfinite(reconstructed).all():
        raise RuntimeError('Nonfinite validation output')
    baseline = (val_low - validation).square().mean().item()
    reconstruction = (reconstructed - validation).square().mean().item()
    low_error = (reconstructed - validation - highpass(reconstructed - validation)).square().mean().item()
revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
metrics = {'gpu': torch.cuda.get_device_name(), 'torch_version': str(torch.__version__), 'nanogpt_revision': revision, 'world_size': 1, 'conditioning_enabled': CONDITION_ENABLED, 'experiment': 'conditioning_ablation', 'layers': LAYERS, 'width': WIDTH, 'heads': HEADS, 'training_seed': SEED, 'parameters': sum((p.numel() for p in model.parameters())), 'global_batch': BATCH, 'updates': UPDATES, 'warmup_updates': WARMUP, 'measured_training_seconds': measured_seconds, 'mean_step_ms': 1000 * measured_seconds / (UPDATES - WARMUP), 'clips_per_second': BATCH * (UPDATES - WARMUP) / measured_seconds, 'training_seconds_including_warmup': training_end - training_start, 'peak_allocated_gib_after_warmup': peak_gib, 'train_clips': len(train), 'validation_clips': len(validation), 'validation_baseline_mse': baseline, 'validation_reconstruction_mse': reconstruction, 'validation_low_band_mse': low_error, 'validation_improvement_percent': 100 * (1 - reconstruction / baseline) if baseline > 0 else None, 'residual_scale': residual_scale.item(), 'condition_scale': condition_scale.item()}
metrics.update({
    "experiment": "advanced_optimizations_ddp",
    "world_size": world,
    "local_batch": LOCAL_BATCH,
    "training_seconds_including_warmup": total_training_seconds,
    "configuration": CASE_NAME,
    "training_precision": PRECISION,
    "attention_backend_requested": (
        "FLASH_ATTENTION" if CASE == 1 else "MATH"
    ),
    "microbatch": MICROBATCH,
    "gradient_accumulation_steps": LOCAL_BATCH // MICROBATCH,
    "augmentation": "paired_gain_3db_and_polarity" if AUGMENT else "none",
    "evaluation_precision": "fp32",
    "evaluation_attention_backend": "MATH",
    "run_label": os.environ.get("RUN_LABEL", "study")
})
(out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
(out / 'data_manifest.json').write_text(json.dumps(manifest, indent=2))
with (out / 'loss.csv').open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['step', 'training_loss'])
    writer.writerows(loss_rows)
torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'metrics': metrics, 'beta': beta.cpu(), 'config': {'rate': RATE, 'patch': PATCH, 'patches': PATCHES, 'width': WIDTH, 'diffusion_steps': STEPS, 'layers': LAYERS, 'heads': HEADS}}, out / 'checkpoint.pt')
for name, signal in [('validation_target', validation[0]), ('validation_degraded', val_low[0]), ('validation_reconstructed', reconstructed[0])]:
    pcm = (signal.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy()
    with wave.open(str(out / f'{name}.wav'), 'wb') as wav:
        wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        wav.writeframes(pcm.astype('<i2').tobytes())
print(json.dumps(metrics, indent=2), flush=True)
print(f'RUN COMPLETE: {out}', flush=True)
print('Quality must be assessed from validation metrics; completion is not a quality pass.')
