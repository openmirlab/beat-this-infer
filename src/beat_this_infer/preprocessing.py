"""Audio loading and log-mel spectrogram extraction for the Beat This! model.

Vendored verbatim from upstream `beat_this/preprocessing.py`
(CPJKU/beat_this@b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c, MIT) with one
change: `load_audio`'s third fallback branch tried `import madmom` -- since
this package's entire reason to exist is having no runtime dependency on
madmom (see the package `__init__.py` and NOTICE), that branch is removed
rather than left as dead weight that references a package we deliberately
never install.

Reads: numpy · torch · torchaudio
"""

import numpy as np
import torch
import torchaudio


def load_audio(path, dtype="float64"):
    try:
        waveform, samplerate = torchaudio.load(path, channels_first=False)
        waveform = np.asanyarray(waveform.squeeze().numpy(), dtype=dtype)
        return waveform, samplerate
    except Exception:
        # in case torchaudio fails, try soundfile
        try:
            import soundfile as sf

            return sf.read(path, dtype=dtype)
        except Exception:
            raise RuntimeError(f'Could not load audio from "{path}".')


class LogMelSpect(torch.nn.Module):
    def __init__(
        self,
        sample_rate=22050,
        n_fft=1024,
        hop_length=441,
        f_min=30,
        f_max=11000,
        n_mels=128,
        mel_scale="slaney",
        normalized="frame_length",
        power=1,
        log_multiplier=1000,
        device="cpu",
    ):
        super().__init__()
        self.spect_class = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            mel_scale=mel_scale,
            normalized=normalized,
            power=power,
        ).to(device)
        self.log_multiplier = log_multiplier

    def forward(self, x):
        """Input is a waveform as a monodimensional array of shape T,
        output is a 2D log mel spectrogram of shape (F,128)."""
        return torch.log1p(self.log_multiplier * self.spect_class(x).T)
