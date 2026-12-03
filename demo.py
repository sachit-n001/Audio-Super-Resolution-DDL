from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from models.audio_transformer import GPT, GPTConfig
from evaluate import spectral_distance

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    "checkpoints/8gpu/best.pt",
    map_location="cpu",
    weights_only=True
)

config = GPTConfig(**checkpoint["config"])
model = GPT(config).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()

song_dir = Path(
    "data/processed/test/Arise - Run Run Run"
)

output_dir = Path("outputs/demo")
output_dir.mkdir(parents=True, exist_ok=True)

original_parts = []
low_parts = []
baseline_parts = []
reconstructed_parts = []

print(f"Device: {device}")
print(f"Song: {song_dir.name}")

with torch.inference_mode():
    for i in range(15, 30):

        path = song_dir / f"segment_{i:05d}.npz"

        with np.load(path) as data:
            low = torch.from_numpy(
                data["low"]
            ).float().unsqueeze(0).to(device)

            high = data["high"].copy()

        reconstructed, _ = model(low)

        baseline = F.interpolate(
            low.unsqueeze(1),
            size=len(high),
            mode="linear",
            align_corners=False
        ).squeeze(1)

        original_parts.append(high)
        low_parts.append(low.squeeze().cpu().numpy())
        baseline_parts.append(
            baseline.squeeze().cpu().numpy()
        )
        reconstructed_parts.append(
            reconstructed.squeeze().cpu().numpy()
        )

        print(f"Processed segment {i:05d}")

original = np.concatenate(original_parts)
low = np.concatenate(low_parts)
baseline = np.concatenate(baseline_parts)
reconstructed = np.concatenate(reconstructed_parts)

for name, audio, sr in [
    ("original", original, config.high_sr),
    ("low_resolution", low, config.low_sr),
    ("interpolated", baseline, config.high_sr),
    ("reconstructed", reconstructed, config.high_sr)
]:
    sf.write(
        output_dir / f"{name}.wav",
        audio,
        sr,
        subtype="FLOAT"
    )

    print(f"{name}: {len(audio) / sr:.2f} seconds")

results = (
    f"Song: {song_dir.name}\n"
    f"Section: 30-60 seconds\n"
    f"Baseline MAE: "
    f"{np.mean(np.abs(original - baseline)):.6f}\n"
    f"Model MAE: "
    f"{np.mean(np.abs(original - reconstructed)):.6f}\n"
    f"Baseline spectral distance: "
    f"{spectral_distance(original, baseline, config.high_sr):.4f} dB\n"
    f"Model spectral distance: "
    f"{spectral_distance(original, reconstructed, config.high_sr):.4f} dB\n"
)

(output_dir / "results.txt").write_text(results)

print(results)
print(f"Demo saved to {output_dir}")
