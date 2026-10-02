"""Real `final0` regression against committed, pinned upstream outputs.

Run with ``pytest -q -m golden -o addopts=''``. The official checkpoint is
downloaded and SHA-verified on first use; no weights are stored in this repo.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import soxr
import torch
import torchaudio

from beat_this_infer import BeatThisTracker
from beat_this_infer.download import ensure_checkpoint
from beat_this_infer.inference import Audio2Beats, Audio2Frames

pytestmark = pytest.mark.golden
FIXTURES = Path(__file__).parent / "fixtures" / "beat_this_real"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor()


@pytest.fixture(scope="module")
def real_result():
    metadata = json.loads((FIXTURES / "metadata.json").read_text())
    audio_path = FIXTURES / "groove.wav"
    assert _sha256(audio_path) == metadata["audio_sha256"]
    checkpoint = ensure_checkpoint("final0")
    assert _sha256(checkpoint) == metadata["checkpoint_sha256"]
    signal, sample_rate = sf.read(audio_path, dtype="float64")
    assert sample_rate == metadata["sample_rate"]
    with np.load(FIXTURES / "upstream_reference.npz") as data:
        upstream = {key: data[key] for key in data.files}
    with np.load(FIXTURES / "dbn_reference.npz") as data:
        dbn = {key: data[key] for key in data.files}

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        framewise = Audio2Frames(checkpoint_path=str(checkpoint), device="cpu")
        beat_logits, downbeat_logits = framewise(signal, sample_rate)
        minimal = Audio2Beats(checkpoint_path=str(checkpoint), device="cpu", dbn=False)
        minimal_beats, minimal_downbeats = minimal(signal, sample_rate)
        with BeatThisTracker(checkpoint=str(checkpoint), device="cpu") as tracker:
            assert tracker.dbn is True
            dbn_beats, dbn_downbeats = tracker.infer_file(audio_path)
        profile = {
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "numpy": np.__version__,
            "soxr": soxr.__version__,
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
            "torch_build_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        }
    finally:
        torch.set_num_threads(old_threads)
    return {
        "upstream": upstream,
        "dbn": dbn,
        "metadata": metadata,
        "profile": profile,
        "beat_logits": beat_logits.numpy(),
        "downbeat_logits": downbeat_logits.numpy(),
        "minimal_beats": np.asarray(minimal_beats),
        "minimal_downbeats": np.asarray(minimal_downbeats),
        "dbn_beats": np.asarray(dbn_beats),
        "dbn_downbeats": np.asarray(dbn_downbeats),
    }


def test_real_checkpoint_discrete_outputs_match_upstream(real_result):
    """All public beat/downbeat outputs stay identical across CPU builds."""
    np.testing.assert_array_equal(real_result["minimal_beats"], real_result["upstream"]["beats"])
    np.testing.assert_array_equal(
        real_result["minimal_downbeats"], real_result["upstream"]["downbeats"]
    )
    np.testing.assert_array_equal(real_result["dbn_beats"], real_result["dbn"]["beats_dbn"])
    np.testing.assert_array_equal(
        real_result["dbn_downbeats"], real_result["dbn"]["downbeats_dbn"]
    )
    assert len(real_result["minimal_beats"]) == 25
    assert len(real_result["dbn_downbeats"]) == 7


def test_real_checkpoint_frame_logits_are_exact_on_recording_profile(real_result):
    """Float equality is meaningful only under the recorded Torch/CPU profile."""
    if real_result["profile"] != real_result["metadata"]["float_exact_profile"]:
        pytest.skip("float-exact fixture requires its recorded Torch build and CPU profile")
    np.testing.assert_array_equal(real_result["beat_logits"], real_result["upstream"]["beat_logits"])
    np.testing.assert_array_equal(
        real_result["downbeat_logits"], real_result["upstream"]["downbeat_logits"]
    )
