"""Capture Beat This! real-checkpoint fixtures from pinned upstream sources.

Requires local read-only clones of CPJKU/beat_this and openmirlab/madmom-infer.
The OpenMIRLab Beat This! package is deliberately never imported here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torchaudio

UPSTREAM_REVISION = "b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c"
CHECKPOINT_SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"
FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "beat_this_real"
SAMPLE_RATE = 22050


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _revision(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor()


def make_audio(path: Path) -> None:
    """Generate a copyright-free 12-second 120-BPM groove with tonal context."""
    length = SAMPLE_RATE * 12
    signal = np.zeros(length, dtype=np.float64)
    rng = np.random.default_rng(20261003)
    for beat in range(24):
        start = int(beat * 0.5 * SAMPLE_RATE)
        size = min(int(0.17 * SAMPLE_RATE), length - start)
        time = np.arange(size) / SAMPLE_RATE
        frequency = 65 - 25 * np.minimum(time / 0.17, 1)
        signal[start : start + size] += (
            0.7 * np.sin(2 * np.pi * frequency * time) * np.exp(-28 * time)
        )
        if beat % 4 in (1, 3):
            signal[start : start + size] += (
                rng.standard_normal(size) * 0.18 + 0.10 * np.sin(2 * np.pi * 180 * time)
            ) * np.exp(-35 * time)
    for step in range(48):
        start = int(step * 0.25 * SAMPLE_RATE)
        size = min(int(0.05 * SAMPLE_RATE), length - start)
        time = np.arange(size) / SAMPLE_RATE
        signal[start : start + size] += rng.standard_normal(size) * 0.055 * np.exp(-100 * time)
    for note, start_seconds in [
        (110, 0), (146.83, 2), (130.81, 4), (164.81, 6), (110, 8), (146.83, 10)
    ]:
        start = int(start_seconds * SAMPLE_RATE)
        size = min(2 * SAMPLE_RATE, length - start)
        time = np.arange(size) / SAMPLE_RATE
        envelope = (1 - np.exp(-60 * time)) * np.exp(-1.2 * time)
        signal[start : start + size] += 0.065 * np.sin(2 * np.pi * note * time) * envelope
    sf.write(path, np.clip(signal, -0.95, 0.95), SAMPLE_RATE, subtype="PCM_16")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--madmom-infer", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    upstream_revision = _revision(args.upstream)
    if upstream_revision != UPSTREAM_REVISION:
        parser.error(f"upstream must be {UPSTREAM_REVISION}, got {upstream_revision}")
    checkpoint_hash = _sha256(args.checkpoint)
    if checkpoint_hash != CHECKPOINT_SHA256:
        parser.error(f"final0 checkpoint SHA-256 mismatch: {checkpoint_hash}")

    sys.path.insert(0, str(args.upstream))
    sys.path.insert(0, str(args.madmom_infer))
    from beat_this.inference import Audio2Beats, Audio2Frames
    from madmom_infer.features.downbeats import DBNDownBeatTrackingProcessor

    FIXTURES.mkdir(parents=True, exist_ok=True)
    audio_path = FIXTURES / "groove.wav"
    make_audio(audio_path)
    audio, sample_rate = sf.read(audio_path, dtype="float64")
    torch.set_num_threads(1)
    kwargs = {"checkpoint_path": str(args.checkpoint), "device": "cpu", "float16": False}
    beat_logits, downbeat_logits = Audio2Frames(**kwargs)(audio, sample_rate)
    beats, downbeats = Audio2Beats(**kwargs, dbn=False)(audio, sample_rate)
    np.savez_compressed(
        FIXTURES / "upstream_reference.npz",
        beat_logits=beat_logits.numpy(),
        downbeat_logits=downbeat_logits.numpy(),
        beats=np.asarray(beats),
        downbeats=np.asarray(downbeats),
    )

    epsilon = 1e-5
    beat_prob = beat_logits.double().sigmoid().numpy() * (1 - epsilon) + epsilon / 2
    downbeat_prob = downbeat_logits.double().sigmoid().numpy() * (1 - epsilon) + epsilon / 2
    activations = np.stack((np.maximum(beat_prob - downbeat_prob, epsilon / 2), downbeat_prob), axis=1)
    dbn = DBNDownBeatTrackingProcessor(
        beats_per_bar=[3, 4], min_bpm=55.0, max_bpm=215.0, fps=50, transition_lambda=100
    )
    dbn_output = dbn(activations)
    np.savez_compressed(
        FIXTURES / "dbn_reference.npz",
        beats_dbn=dbn_output[:, 0],
        downbeats_dbn=dbn_output[dbn_output[:, 1] == 1][:, 0],
    )
    metadata = {
        "upstream_revision": upstream_revision,
        "madmom_infer_revision": _revision(args.madmom_infer),
        "checkpoint_sha256": checkpoint_hash,
        "audio_sha256": _sha256(audio_path),
        "sample_rate": SAMPLE_RATE,
        "audio_subtype": "PCM_16",
        "float_exact_profile": {
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "numpy": np.__version__,
            "soxr": soxr.__version__,
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
            "torch_build_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        },
    }
    (FIXTURES / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
