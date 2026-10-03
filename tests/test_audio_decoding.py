"""The package must be able to decode audio with nothing but its own declared dependencies.

Upstream leaves decoding to `torchaudio` and keeps `madmom` as a third fallback. This package
drops the madmom branch, and modern torchaudio delegates decoding to TorchCodec rather than
shipping a backend -- so with upstream's dependency set alone every `load_audio` call raises
`RuntimeError: Could not load audio`. That was shipped and only caught by running a real file
through the package: the unit tests all passed, because none of them decoded anything. These
tests are the floor that stops it recurring, and they synthesise their own signal so no
third-party audio is committed.

Reads: numpy · soundfile · beat_this_infer.preprocessing
"""

from pathlib import Path

import numpy as np
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

soundfile = pytest.importorskip("soundfile")


def _write_tone(path, seconds=0.5, rate=44100, channels=1):
    t = np.linspace(0.0, seconds, int(rate * seconds), endpoint=False)
    wave = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    data = wave if channels == 1 else np.stack([wave, wave], axis=1)
    soundfile.write(path, data, rate)
    return path


@pytest.mark.parametrize("channels", [1, 2])
def test_load_audio_decodes_with_declared_dependencies_only(tmp_path, channels):
    from beat_this_infer.preprocessing import load_audio

    path = _write_tone(tmp_path / f"tone_{channels}ch.wav", channels=channels)
    waveform, rate = load_audio(str(path))

    assert rate == 44100
    assert waveform.dtype == np.float64
    assert len(waveform) == 22050
    assert np.isfinite(waveform).all()


def test_soundfile_is_a_declared_runtime_dependency():
    """Not a style check: `soundfile` is the only decoder this package still has, so leaving it
    out of `dependencies` makes a fresh install unable to read any file at all."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    assert any(name.startswith("soundfile") for name in declared)
