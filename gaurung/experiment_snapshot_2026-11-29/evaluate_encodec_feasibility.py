import csv
import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
import torch
import transformers
from scipy.signal import resample_poly
from transformers import AutoProcessor, EncodecModel

ROOT = Path(os.environ["SCRATCH"]) / "audio-super-resolution"
MODEL = Path(os.environ["SCRATCH"]) / "audio-pretrained/encodec_48khz"
OUT = ROOT / "analysis" / f"encodec_feasibility_{os.environ['SLURM_JOB_ID']}"
OUT.mkdir(parents=True, exist_ok=False)

assert torch.cuda.is_available(), "Run through the GPU batch job."
torch.set_num_threads(1)
device = torch.device("cuda")

manifest = json.loads(
    (ROOT / "data/multiclip_50songs/manifest.json").read_text()
)
records = manifest["validation"]
assert records, "Empty validation split."
assert set(x["song"] for x in manifest["train"]).isdisjoint(
    x["song"] for x in records
), "Training/validation song overlap."

model = EncodecModel.from_pretrained(
    str(MODEL), local_files_only=True
).eval().to(device)
processor = AutoProcessor.from_pretrained(
    str(MODEL), local_files_only=True
)
assert model.config.sampling_rate == 48000
assert model.config.audio_channels == 2

bandwidths = [3.0, 6.0, 24.0]
assert all(x in model.config.target_bandwidths for x in bandwidths)
seconds = 5
rows = []

def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b) ** 2))

def high_band_mse(a, b):
    error = a.astype(np.float64) - b
    spectrum = np.fft.rfft(error)
    spectrum[np.fft.rfftfreq(len(error), 1 / 44100) < 11025] = 0
    return float(np.mean(np.fft.irfft(spectrum, n=len(error)) ** 2))

with zipfile.ZipFile(ROOT / "data/musdb18hq.zip") as archive:
    names = archive.namelist()
    for index, record in enumerate(records):
        song = record["song"]
        matches = [
            name for name in names
            if name == song or name.endswith("/" + song)
        ]
        assert len(matches) == 1, f"Ambiguous/missing ZIP member: {song}"

        with sf.SoundFile(io.BytesIO(archive.read(matches[0]))) as audio:
            assert audio.samplerate == 44100
            audio.seek(round(float(record["offset_seconds"]) * 44100))
            original = audio.read(
                seconds * 44100, dtype="float32", always_2d=True
            )[:, 0]
        assert len(original) == seconds * 44100
        assert np.isfinite(original).all()

        # Preserve the left-channel convention of the existing experiments.
        # Duplicate mono into two channels for the stereo codec.
        signal48 = resample_poly(original, 160, 147).astype(np.float32)
        stereo48 = np.stack([signal48, signal48])
        baseline = resample_poly(signal48, 147, 160)[:len(original)]
        assert baseline.shape == original.shape

        inputs = processor(
            raw_audio=stereo48,
            sampling_rate=48000,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        assert inputs["input_values"].shape[1] == 2

        for bandwidth in bandwidths:
            # Warm up each configuration before its first measurement.
            if index == 0:
                with torch.inference_mode():
                    warmup = model(**inputs, bandwidth=bandwidth)
                assert torch.isfinite(warmup.audio_values).all()
                del warmup
                torch.cuda.synchronize()
                print(f"SMOKE CHECK PASSED: {bandwidth} kbps", flush=True)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                result = model(**inputs, bandwidth=bandwidth)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated() / 2**30

            decoded = result.audio_values.detach().float().cpu().numpy()
            assert decoded.ndim == 3 and decoded.shape[:2] == (1, 2)
            assert decoded.shape[-1] >= len(signal48)
            decoded = decoded[0, :, :len(signal48)].mean(axis=0)
            reconstructed = resample_poly(decoded, 147, 160)[:len(original)]
            assert reconstructed.shape == original.shape
            assert np.isfinite(reconstructed).all()

            codes = result.audio_codes
            shape = list(codes.shape)
            assert len(shape) == 4 and shape[1] == 1
            # Includes code entries from overlapping chunks.
            code_entries = codes.numel()
            temporal_positions = shape[0] * shape[-1]

            row = {
                "clip": index,
                "song": song,
                "offset_seconds": record["offset_seconds"],
                "duration_seconds": seconds,
                "bandwidth_kbps": bandwidth,
                "resampling_baseline_mse": mse(original, baseline),
                "codec_reconstruction_mse": mse(original, reconstructed),
                "codec_high_band_mse_above_11025hz": high_band_mse(
                    original, reconstructed
                ),
                "code_shape": json.dumps(shape),
                "code_entries_including_chunk_overlap": code_entries,
                "temporal_positions_including_chunk_overlap": temporal_positions,
                "original_128_sample_patch_count": int(
                    np.ceil(len(original) / 128)
                ),
                "codec_forward_seconds": elapsed,
                "peak_allocated_gpu_gib": peak,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

            if index == 0:
                sf.write(
                    OUT / f"codec_{bandwidth:g}kbps.wav",
                    reconstructed, 44100, subtype="FLOAT"
                )
            del result

        if index == 0:
            sf.write(OUT / "reference.wav", original, 44100, subtype="FLOAT")
            sf.write(
                OUT / "resampling_baseline.wav",
                baseline, 44100, subtype="FLOAT"
            )

with (OUT / "clip_metrics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "experiment": "pretrained_codec_feasibility",
    "model": "facebook/encodec_48khz",
    "model_revision": (MODEL / "download_revision.txt").read_text().strip(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "scipy": scipy.__version__,
    "gpu": torch.cuda.get_device_name(),
    "validation_records": records,
    "channel_policy": "left channel duplicated to stereo; decoded channels averaged",
    "clip_duration_seconds": seconds,
    "limitations": [
        "Codec reconstruction, not super-resolution training.",
        "Only existing validation songs; exploratory feasibility evidence.",
        "Code counts include overlapping chunks.",
        "Token counts do not establish transformer memory savings.",
        "GPU memory measures codec inference only.",
    ],
    "results": {},
}
for bandwidth in bandwidths:
    subset = [row for row in rows if row["bandwidth_kbps"] == bandwidth]
    summary["results"][str(bandwidth)] = {
        key: float(np.mean([row[key] for row in subset]))
        for key in (
            "resampling_baseline_mse",
            "codec_reconstruction_mse",
            "codec_high_band_mse_above_11025hz",
            "code_entries_including_chunk_overlap",
            "temporal_positions_including_chunk_overlap",
            "codec_forward_seconds",
            "peak_allocated_gpu_gib",
        )
    }
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"COMPLETE: {OUT}", flush=True)
