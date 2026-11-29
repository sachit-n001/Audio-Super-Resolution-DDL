import ast
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import transformers
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, ClapModel

mode = sys.argv[1]
assert mode in ("smoke", "study")
assert torch.cuda.is_available(), "Run through the GPU batch job."
torch.set_num_threads(1)
device = torch.device("cuda")
root = Path(os.environ["SCRATCH"]) / "audio-super-resolution"
out = root / "analysis" / f"clap_fad_{mode}_{os.environ['SLURM_JOB_ID']}"
out.mkdir(parents=True, exist_ok=False)

selection = json.loads((root / "analysis/selected_checkpoint.json").read_text())
checkpoint_path = Path(selection["checkpoint"])
if not checkpoint_path.is_absolute():
    checkpoint_path = root / checkpoint_path
checkpoint = torch.load(
    checkpoint_path, map_location="cpu", weights_only=False
)
config = checkpoint["config"]
RATE = int(config["rate"])
PATCH = int(config["patch"])
PATCHES = int(config["patches"])
WIDTH = int(config["width"])
STEPS = int(config["diffusion_steps"])
LAYERS = int(config["layers"])
HEADS = int(config["heads"])
LENGTH = PATCH * PATCHES
assert RATE == 44100

repo = Path(os.environ["SCRATCH"]) / "audio-super-resolution-nanogpt"
sys.path.insert(0, str(repo))
from model import Block, GPTConfig
from torch import nn

source_path = root / "train_audio_scaled.py"
tree = ast.parse(source_path.read_text())
model_class = next(
    node for node in tree.body
    if isinstance(node, ast.ClassDef) and node.name == "AudioDenoiser"
)

class ConfigureModel(ast.NodeTransformer):
    def visit_keyword(self, node):
        self.generic_visit(node)
        if node.arg == "n_layer":
            node.value = ast.Constant(LAYERS)
        elif node.arg == "n_head":
            node.value = ast.Constant(HEADS)
        return node

model_class = ConfigureModel().visit(model_class)
module = ast.Module(body=[model_class], type_ignores=[])
ast.fix_missing_locations(module)
exec(compile(module, str(source_path), "exec"))
model = AudioDenoiser().to(device)
model.load_state_dict(checkpoint["model"], strict=True)
model.eval()

residual_scale = float(checkpoint["metrics"]["residual_scale"])
condition_scale = float(checkpoint["metrics"]["condition_scale"])
assert residual_scale > 0 and condition_scale > 0
beta = checkpoint["beta"].float().to(device)
assert len(beta) == STEPS
alpha = 1 - beta
alpha_bar = alpha.cumprod(0)
mask = torch.fft.rfftfreq(LENGTH, d=1 / RATE, device=device) >= RATE / 4

def highpass(signal):
    return torch.fft.irfft(
        torch.fft.rfft(signal) * mask, n=LENGTH
    )

@torch.inference_mode()
def reconstruct(audio, seed):
    original_length = len(audio)
    padding = (-original_length) % LENGTH
    padded = np.pad(audio, (0, padding), mode="reflect")
    blocks = torch.from_numpy(
        padded.reshape(-1, LENGTH).copy()
    ).float().to(device)
    low = blocks - highpass(blocks)
    generated = []
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    for start in range(0, len(blocks), 16):
        low_batch = low[start:start + 16]
        condition = low_batch / condition_scale
        x = torch.randn_like(low_batch)
        for i in reversed(range(STEPS)):
            t = torch.full(
                (len(low_batch),), i, device=device, dtype=torch.long
            )
            clean = model(x, condition, t)
            previous = alpha_bar[i - 1] if i > 0 else torch.ones(
                (), device=device
            )
            denominator = 1 - alpha_bar[i]
            mean = (
                previous.sqrt() * beta[i] / denominator * clean
                + alpha[i].sqrt() * (1 - previous) / denominator * x
            )
            if i > 0:
                variance = beta[i] * (1 - previous) / denominator
                x = mean + variance.sqrt() * torch.randn_like(x)
            else:
                x = mean
        result = low_batch + highpass(x * residual_scale)
        assert torch.isfinite(result).all()
        generated.append(result.cpu().numpy())

    degraded = low.cpu().numpy().reshape(-1)[:original_length]
    reconstructed = np.concatenate(generated).reshape(-1)[:original_length]
    return degraded, reconstructed

clap_folder = (
    Path(os.environ["SCRATCH"]) / "audio-pretrained/clap-htsat-unfused"
)
extractor = AutoFeatureExtractor.from_pretrained(
    str(clap_folder), local_files_only=True
)
clap = ClapModel.from_pretrained(
    str(clap_folder), local_files_only=True
).eval().to(device)
assert extractor.sampling_rate == 48000

@torch.inference_mode()
def embed(audio):
    audio48 = resample_poly(audio, 160, 147).astype(np.float32)
    assert len(audio48) == 480000
    np.random.seed(1234)
    features = extractor(
        audio48, sampling_rate=48000, return_tensors="pt"
    )
    features = {key: value.to(device) for key, value in features.items()}
    result = clap.get_audio_features(**features)
    vector = result if isinstance(result, torch.Tensor) else result.pooler_output
    assert vector.ndim == 2 and vector.shape[0] == 1
    assert vector.shape[1] == clap.config.projection_dim
    # Explicit unit normalization makes the embedding convention reproducible.
    vector = torch.nn.functional.normalize(vector.float(), dim=-1)
    assert torch.isfinite(vector).all()
    return vector[0].cpu().numpy().astype(np.float64)

def frechet(a, b):
    assert a.ndim == b.ndim == 2 and a.shape[1] == b.shape[1]
    assert len(a) > 1 and len(b) > 1
    mean_a, mean_b = a.mean(0), b.mean(0)
    centered_a = (a - mean_a) / np.sqrt(len(a) - 1)
    centered_b = (b - mean_b) / np.sqrt(len(b) - 1)
    # Equivalent covariance trace formula using low-rank factors.
    # Supports singular sample covariance without adding a ridge term.
    cross_trace = np.linalg.svd(
        centered_a @ centered_b.T, compute_uv=False
    ).sum()
    value = (
        np.sum((mean_a - mean_b) ** 2)
        + np.sum(centered_a ** 2)
        + np.sum(centered_b ** 2)
        - 2 * cross_trace
    )
    assert np.isfinite(value) and value > -1e-7
    return float(max(value, 0))

rng = np.random.default_rng(7)
check = rng.normal(size=(12, 8))
shift = np.full(8, 0.1)
assert frechet(check, check) < 1e-8
assert abs(frechet(check, check + shift) - np.sum(shift ** 2)) < 1e-8
print("FRECHET NUMERICAL CHECKS PASSED", flush=True)

test_manifest = json.loads(
    (root / "data/final_test/manifest.json").read_text()
)
by_song = {}
for record in test_manifest["test"]:
    by_song.setdefault(record["song"], record)
records = [by_song[song] for song in sorted(by_song)]
assert len(records) == 50
training_songs = set()
for folder in ("multiclip_pilot", "multiclip_50songs"):
    manifest = json.loads((root / "data" / folder / "manifest.json").read_text())
    training_songs.update(record["song"] for record in manifest["train"])
assert training_songs.isdisjoint(by_song)

if mode == "smoke":
    records = records[:2]

embeddings = {"reference": [], "degraded": [], "reconstructed": []}
clip_metrics = []
with zipfile.ZipFile(root / "data/musdb18hq.zip") as archive:
    names = archive.namelist()
    for index, record in enumerate(records):
        song = record["song"]
        matches = [
            name for name in names
            if name == song or name.endswith("/" + song)
        ]
        assert len(matches) == 1, f"Missing/ambiguous ZIP member: {song}"
        with sf.SoundFile(io.BytesIO(archive.read(matches[0]))) as audio:
            assert audio.samplerate == RATE
            audio.seek(round(float(record["offset_seconds"]) * RATE))
            reference = audio.read(
                10 * RATE, dtype="float32", always_2d=True
            )[:, 0]
        assert len(reference) == 10 * RATE
        assert np.isfinite(reference).all()

        degraded, reconstructed = reconstruct(reference, 1234 + index)
        signals = {
            "reference": reference,
            "degraded": degraded,
            "reconstructed": reconstructed,
        }
        for name, signal in signals.items():
            embeddings[name].append(embed(signal))
            if index < 2:
                sf.write(
                    out / f"example_{index}_{name}.wav",
                    signal, RATE, subtype="FLOAT"
                )

        clip_metrics.append({
            **record,
            "sampling_seed": 1234 + index,
            "degraded_mse": float(np.mean(
                (degraded.astype(np.float64) - reference) ** 2
            )),
            "reconstructed_mse": float(np.mean(
                (reconstructed.astype(np.float64) - reference) ** 2
            )),
        })
        print(f"Finished song {index + 1}/{len(records)}: {song}", flush=True)

embeddings = {name: np.stack(values) for name, values in embeddings.items()}
np.savez_compressed(out / "embeddings.npz", **embeddings)
self_distance = frechet(embeddings["reference"], embeddings["reference"])
assert self_distance < 1e-7

summary = {
    "mode": mode,
    "metric": "Frechet distance on unit-normalized CLAP projected audio embeddings",
    "embedding_model": "laion/clap-htsat-unfused",
    "embedding_revision": (
        clap_folder / "download_revision.txt"
    ).read_text().strip(),
    "embedding_dimension": int(embeddings["reference"].shape[1]),
    "checkpoint_selection": selection,
    "checkpoint_sha256": hashlib.file_digest(
        checkpoint_path.open("rb"), "sha256"
    ).hexdigest(),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(),
    "songs": len(records),
    "seconds_per_song": 10,
    "channel": "left",
    "diffusion_steps": STEPS,
    "block_samples": LENGTH,
    "reference_self_distance": self_distance,
    "degraded_clap_fad": frechet(
        embeddings["reference"], embeddings["degraded"]
    ),
    "reconstructed_clap_fad": frechet(
        embeddings["reference"], embeddings["reconstructed"]
    ),
    "clip_metrics": clip_metrics,
    "limitations": [
        "Exploratory finite-sample CLAP-based FAD; not VGGish FAD.",
        "Only 50 songs in study mode; covariance is rank deficient.",
        "Test data was previously evaluated; no model tuning in this job.",
        "Nonoverlapping short-block reconstruction can introduce boundary artifacts.",
        "Final short block uses reflection padding, removed before embedding.",
        "Degradation applies the existing ideal frequency cutoff per model block.",
        "CLAP distance alone does not establish high-frequency fidelity.",
        "Smoke-mode scores are diagnostic and must not be reported as study results.",
    ],
}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({
    key: summary[key] for key in (
        "mode", "songs", "reference_self_distance",
        "degraded_clap_fad", "reconstructed_clap_fad"
    )
}), flush=True)
print(f"COMPLETE: {out}", flush=True)
