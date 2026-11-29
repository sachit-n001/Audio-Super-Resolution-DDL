#!/bin/bash
# Run this file on Perlmutter after SSH login, not in Windows Command Prompt.
set -euo pipefail
: "${SCRATCH:?SCRATCH must be set; connect to Perlmutter first}"
cd "$SCRATCH/audio-super-resolution"
work="$SCRATCH/audio-super-resolution/codec_token_sr_v1"
if [[ -e "$work" ]]; then
    echo "codec_token_sr_v1 already exists. Stop to avoid duplicate jobs."
    exit 1
fi
for required in data/multiclip_50songs/train.npy data/multiclip_50songs/validation.npy data/final_test/test.npy; do
    [[ -f "$required" ]] || { echo "Missing: $required"; exit 1; }
done
[[ -x "$SCRATCH/audio-eval-env/bin/python" ]]
[[ -f "$SCRATCH/audio-pretrained/encodec_48khz/config.json" ]]
mkdir "$work"
cat > "$work/codec_token_sr.py" <<'CODEC_PY'
"""Experimental conditional EnCodec-token reconstruction using nanoGPT blocks."""
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch import nn
import torch.nn.functional as F
from transformers import EncodecModel

ROOT = Path(os.environ['SCRATCH']) / 'audio-super-resolution'
WORK = ROOT / 'codec_token_sr_v1'
MODE = sys.argv[1]
assert MODE in ('prepare', 'smoke', 'train', 'evaluate')
assert torch.cuda.is_available(), 'Use the supplied GPU batch job.'
torch.set_num_threads(1)
DEVICE = torch.device('cuda')
RATE, LENGTH, BANDWIDTH = 44100, 8192, 6.0
CODEC_PATH = Path(os.environ['SCRATCH']) / 'audio-pretrained/encodec_48khz'
codec = EncodecModel.from_pretrained(str(CODEC_PATH), local_files_only=True)
codec = codec.eval().to(DEVICE)
for parameter in codec.parameters():
    parameter.requires_grad_(False)
assert codec.config.sampling_rate == 48000 and codec.config.audio_channels == 2

def highpass(x):
    mask = torch.fft.rfftfreq(LENGTH, d=1/RATE, device=x.device) >= RATE/4
    return torch.fft.irfft(torch.fft.rfft(x) * mask, n=LENGTH)

@torch.inference_mode()
def encode(waves):
    audio = resample_poly(waves.cpu().numpy(), 160, 147, axis=-1).astype(np.float32)
    stereo = torch.from_numpy(audio).to(DEVICE)[:, None, :].repeat(1, 2, 1)
    encoded = codec.encode(stereo, bandwidth=BANDWIDTH, return_dict=True)
    assert encoded.audio_codes.ndim == 4
    assert encoded.audio_codes.shape[:2] == (1, len(waves)), 'Expected one codec chunk.'
    return encoded, stereo.shape[-1]

@torch.inference_mode()
def decode(codes, encoded, n48):
    # Crucially, scales and padding come from degraded input, never reference audio.
    kwargs = dict(audio_codes=codes[None], audio_scales=encoded.audio_scales,
                  return_dict=True)
    if 'last_frame_pad_length' in inspect.signature(codec.decode).parameters:
        kwargs['last_frame_pad_length'] = getattr(encoded, 'last_frame_pad_length', 0) or 0
    result = codec.decode(**kwargs).audio_values
    assert result.shape[:2] == (len(codes), 2) and result.shape[-1] >= n48
    result = result[:, :, :n48].mean(1).float().cpu().numpy()
    result = resample_poly(result, 147, 160, axis=-1)[:, :LENGTH].copy()
    assert result.shape == (len(codes), LENGTH) and np.isfinite(result).all()
    return torch.from_numpy(result).to(DEVICE)

def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

if MODE == 'prepare':
    destination = WORK / 'cache.pt'
    assert not destination.exists(), 'Cache exists. Do not submit preparation twice.'
    folder = ROOT / 'data/multiclip_50songs'
    manifest = json.loads((folder/'manifest.json').read_text())
    assert {r['song'] for r in manifest['train']}.isdisjoint(
        {r['song'] for r in manifest['validation']})
    cached = {'manifest': manifest, 'bandwidth_kbps': BANDWIDTH,
              'codec_revision': (CODEC_PATH/'download_revision.txt').read_text().strip(),
              'source_hashes': {}, 'format_version': 1}
    for split in ('train', 'validation'):
        path = folder / f'{split}.npy'
        array = np.load(path, allow_pickle=False)
        assert array.shape == (len(manifest[split]), LENGTH)
        assert np.isfinite(array).all()
        cached['source_hashes'][split] = digest(path)
        source_codes, target_codes, low_rows = [], [], []
        for start in range(0, len(array), 16):
            reference = torch.from_numpy(array[start:start+16].copy()).float().to(DEVICE)
            low = reference - highpass(reference)
            encoded, n48 = encode(low)
            target, _ = encode(reference)
            assert encoded.audio_codes.shape == target.audio_codes.shape
            # Verify the encode/decode path on the first batch before continuing.
            if start == 0:
                roundtrip = decode(encoded.audio_codes[0], encoded, n48)
                assert torch.isfinite(roundtrip).all()
                print(f'{split} codec smoke check passed; shape={list(encoded.audio_codes.shape)}', flush=True)
            source_codes.append(encoded.audio_codes[0].cpu().clone())
            target_codes.append(target.audio_codes[0].cpu().clone())
            low_rows.append(low.cpu())
        cached[split] = {'input_codes': torch.cat(source_codes),
                         'target_codes': torch.cat(target_codes),
                         'reference': torch.from_numpy(array.copy()).float(),
                         'degraded': torch.cat(low_rows)}
        print(f'Cached {split}: {len(array)} clips', flush=True)
    _, q, t = cached['train']['input_codes'].shape
    cached['model_config'] = dict(q=q, t=t, vocab=codec.config.codebook_size,
                                  width=128, layers=4, heads=4)
    temporary = WORK/'cache.partial.pt'
    torch.save(cached, temporary)
    temporary.rename(destination)
    print(f'PREPARATION COMPLETE: {destination}', flush=True)
    sys.exit(0)

cache = torch.load(WORK/'cache.pt', map_location='cpu', weights_only=False)
sys.path.insert(0, str(Path(os.environ['SCRATCH'])/'audio-super-resolution-nanogpt'))
from model import Block, GPTConfig

class TokenSR(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.q, self.t, self.vocab = c['q'], c['t'], c['vocab']
        self.tables = nn.ModuleList([nn.Embedding(c['vocab'], c['width']) for _ in range(c['q'])])
        self.position = nn.Parameter(torch.zeros(1, c['t'], c['width']))
        config = GPTConfig(block_size=c['t'], n_layer=c['layers'], n_head=c['heads'],
                           n_embd=c['width'], dropout=0.0, bias=True)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(c['layers'])])
        self.norm = nn.LayerNorm(c['width'])
        self.head = nn.Linear(c['width'], c['q']*c['vocab'])
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, codes):
        x = sum(table(codes[:, i]) for i, table in enumerate(self.tables)) / math.sqrt(self.q)
        x = self.norm(self.blocks(x + self.position))
        logits = self.head(x).view(len(codes), self.t, self.q, self.vocab).permute(0,2,1,3)
        # A fixed copy preference starts from degraded-code reconstruction.
        return logits + 2.0 * F.one_hot(codes, self.vocab).to(logits.dtype)

@torch.inference_mode()
def assess(model, split, save_folder=None):
    model.eval()
    totals = {'degraded_mse': [], 'codec_copy_projected_mse': [],
              'predicted_tokens_projected_mse': [], 'high_band_mse': []}
    for start in range(0, len(split['reference']), 4):
        reference = split['reference'][start:start+4].to(DEVICE)
        low = split['degraded'][start:start+4].to(DEVICE)
        encoded, n48 = encode(low)
        inputs = encoded.audio_codes[0]
        predicted = model(inputs).argmax(-1)
        copied = low + highpass(decode(inputs, encoded, n48))
        result = low + highpass(decode(predicted, encoded, n48))
        assert torch.isfinite(result).all()
        signals = {'degraded_mse': low-reference,
                   'codec_copy_projected_mse': copied-reference,
                   'predicted_tokens_projected_mse': result-reference,
                   'high_band_mse': highpass(result-reference)}
        for key, error in signals.items():
            totals[key].extend(error.double().square().mean(-1).cpu().tolist())
        if save_folder is not None and start == 0:
            for name, signal in [('reference', reference), ('degraded', low),
                                 ('codec_copy_projected', copied), ('token_sr_projected', result)]:
                sf.write(save_folder/f'{name}.wav', signal[0].cpu().numpy(), RATE, subtype='FLOAT')
    return {key: float(np.mean(values)) for key, values in totals.items()}

if MODE in ('smoke', 'train'):
    seed = 61 + int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    run = WORK/'runs'/f'{MODE}_seed{seed}_{os.environ["SLURM_JOB_ID"]}'
    run.mkdir(parents=True, exist_ok=False)
    model = TokenSR(cache['model_config']).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    inputs = cache['train']['input_codes'].to(DEVICE)
    targets = cache['train']['target_codes'].to(DEVICE)
    assert inputs.shape == targets.shape
    assert inputs.min() >= 0 and inputs.max() < cache['model_config']['vocab']
    updates = 3 if MODE == 'smoke' else 10000
    batch = 32
    best = float('inf')
    history, losses = [], []
    training_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    phase_start = time.perf_counter()
    for step in range(1, updates+1):
        model.train()
        indices = torch.randint(len(inputs), (batch,), device=DEVICE)
        logits = model(inputs[indices])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets[indices].reshape(-1))
        assert torch.isfinite(loss), 'Nonfinite loss.'
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(norm), 'Nonfinite gradient.'
        optimizer.step()
        if step == 1 or step % 100 == 0:
            losses.append({'step': step, 'training_cross_entropy': loss.item()})
            print(f'step={step} cross_entropy={loss.item():.6f}', flush=True)
        if step == updates or step % 1000 == 0:
            torch.cuda.synchronize()
            training_seconds += time.perf_counter()-phase_start
            scores = assess(model, cache['validation'])
            history.append({'step': step, **scores})
            score = scores['predicted_tokens_projected_mse']
            if score < best:
                best = score
                torch.save({'model': model.state_dict(), 'model_config': cache['model_config'],
                            'seed': seed, 'step': step, 'validation': scores,
                            'codec_revision': cache['codec_revision']}, run/'checkpoint.pt')
            print(json.dumps({'step': step, 'validation': scores}), flush=True)
            torch.cuda.synchronize()
            phase_start = time.perf_counter()
    metadata = dict(mode=MODE, seed=seed, updates=updates, global_batch=batch,
                    parameters=sum(p.numel() for p in model.parameters()),
                    best_validation_mse=best, training_seconds_excluding_validation=training_seconds,
                    peak_gpu_gib_including_frozen_codec=torch.cuda.max_memory_allocated()/2**30,
                    model_config=cache['model_config'], validation_history=history,
                    codec_revision=cache['codec_revision'], torch_version=str(torch.__version__),
                    note='Token transformer plus frozen EnCodec; low frequencies copied from degraded input.')
    (run/'metrics.json').write_text(json.dumps(metadata, indent=2))
    with (run/'loss.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['step', 'training_cross_entropy'])
        writer.writeheader()
        writer.writerows(losses)
    print(f'{MODE.upper()} COMPLETE: {run}', flush=True)
else:
    candidates = []
    for path in (WORK/'runs').glob('train_seed*/metrics.json'):
        info = json.loads(path.read_text())
        if info['updates'] == 10000:
            candidates.append((info['best_validation_mse'], path.parent/'checkpoint.pt'))
    assert len(candidates) == 3, f'Expected three completed training runs, found {len(candidates)}'
    _, chosen = min(candidates, key=lambda pair: (pair[0], str(pair[1])))
    checkpoint = torch.load(chosen, map_location='cpu', weights_only=False)
    model = TokenSR(checkpoint['model_config']).to(DEVICE)
    model.load_state_dict(checkpoint['model'], strict=True)
    folder = WORK/f'evaluation_{os.environ["SLURM_JOB_ID"]}'
    folder.mkdir(exist_ok=False)
    selection = dict(checkpoint=str(chosen), criterion='lowest validation waveform MSE across seeds/checkpoints',
                     checkpoint_sha256=digest(chosen), test_data_used_for_selection=False)
    (folder/'selection.json').write_text(json.dumps(selection, indent=2))
    reference = torch.from_numpy(np.load(ROOT/'data/final_test/test.npy', allow_pickle=False)).float()
    manifest = json.loads((ROOT/'data/final_test/manifest.json').read_text())
    assert reference.shape == (len(manifest['test']), LENGTH) and torch.isfinite(reference).all()
    train_songs = {r['song'] for r in cache['manifest']['train']}
    assert train_songs.isdisjoint({r['song'] for r in manifest['test']})
    split = dict(reference=reference, degraded=reference-highpass(reference))
    scores = assess(model, split, folder)
    summary = dict(selection=selection, test_clips=len(reference), scores=scores,
                   codec_revision=cache['codec_revision'], bandwidth_kbps=BANDWIDTH,
                   limitations=['Exploratory short-clip study; eight validation clips from two songs.',
                                'Test split previously used for other fixed-model evaluations.',
                                'EnCodec normalized reference tokens are labels; decoding uses degraded-input scales only.',
                                'Left channel duplicated to stereo; decoded channels averaged.',
                                'Output retains degraded low band and uses only decoded high band.',
                                'GPU memory includes frozen codec; not a matched waveform-memory comparison.',
                                'Negative results must be reported; no quality improvement is guaranteed.'])
    (folder/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f'EVALUATION COMPLETE: {folder}', flush=True)

CODEC_PY
cat > "$work/codec_token_sr.slurm" <<'CODEC_SLURM'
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
CODEC_SLURM

"$SCRATCH/audio-eval-env/bin/python" -m py_compile "$work/codec_token_sr.py"
bash -n "$work/codec_token_sr.slurm"
prep=$(sbatch --parsable --time=00:20:00 "$work/codec_token_sr.slurm" prepare)
prep=${prep%%;*}
echo "Token preparation: $prep"
smoke=$(sbatch --parsable --time=00:15:00 --dependency=afterok:"$prep" "$work/codec_token_sr.slurm" smoke)
smoke=${smoke%%;*}
echo "Token training smoke test: $smoke"
training=$(sbatch --parsable --dependency=afterok:"$smoke" --array=0-2%1 "$work/codec_token_sr.slurm" train)
training=${training%%;*}
echo "Three-seed training array: $training"
evaluation=$(sbatch --parsable --time=00:20:00 --dependency=afterok:"$training" "$work/codec_token_sr.slurm" evaluate)
evaluation=${evaluation%%;*}
echo "Frozen-checkpoint evaluation: $evaluation"
printf '%s\n' "$prep" "$smoke" "$training" "$evaluation" > "$work/submitted_jobs.txt"
echo "Submission finished. Do not run this installer again."
