"""Explicit lifecycle facade for the Beat This! beat/downbeat tracker.

Same `load()/infer()/release()/close()/status/cache_info()` + context-manager
surface as `rosvot_infer.clean_api.RosvotTranscriptionSession` (states
`new`/`loading`/`ready`/`failed`/`released`/`closed`, a failed `load()`
stays visibly `failed`, `close()` is idempotent and terminal), so any host
that manages model residency -- a serving layer that must load lazily and
release on demand, for instance -- can drive it without reaching inside.
Named `BeatThisTracker` rather than the more obvious `BeatThisSession` to
leave that name free for a wrapper: a host's own session type usually wants
it. `infer()`
returns `(beats, downbeats)` as arrays of times in seconds -- call
`beat_this_infer.utils.save_beat_tsv` on the result if a `.beats` file is
wanted.

Reads: .devices (resolve_device) · .inference (Audio2Beats, File2Beats) · .checkpoints (checkpoint_artifact, default_checkpoint_path)
"""

from __future__ import annotations

from pathlib import Path

from .checkpoints import DEFAULT_CHECKPOINT, checkpoint_artifact, default_checkpoint_path
from .devices import resolve_device


class BeatThisTracker:
    """Explicit load/infer/release lifecycle around one Beat This! model instance.

    Parameters mirror `inference.Audio2Beats`/`File2Beats`: `checkpoint`
    selects a shortname (default `"final0"`), a local path, or an
    `http(s)://` URL; `dbn=True` (the default here, unlike upstream) routes
    postprocessing through the native `bar_tracking` DBN instead of the
    over-triggering "minimal" peak-picker.
    """

    def __init__(self, *, checkpoint="final0", device="auto", float16=False, dbn=True,
                 cache_dir=None, **kwargs):
        self.checkpoint = checkpoint
        self._device_request = device
        self.device = None
        self.float16 = float16
        self.dbn = dbn
        self.cache_dir = cache_dir
        self._kwargs = kwargs
        self._runtime = None
        self._status = "new"

    @property
    def status(self) -> str:
        return self._status

    def load(self) -> "BeatThisTracker":
        if self._status == "ready":
            return self
        if self._status == "closed":
            raise RuntimeError("cannot load a closed BeatThisTracker")
        self._status = "loading"
        try:
            from .inference import Audio2Beats

            device = resolve_device(self._device_request)
            self._runtime = Audio2Beats(
                checkpoint_path=self.checkpoint,
                device=device,
                float16=self.float16,
                dbn=self.dbn,
            )
            self.device = device
            self._status = "ready"
            return self
        except Exception:
            self._status = "failed"
            raise

    def infer(self, signal, sr, **kwargs):
        """Run beat/downbeat tracking on an already-loaded audio signal.

        `signal` is a 1D or 2D (channels-last) numpy array/tensor at
        sample rate `sr`; use `.preprocessing.load_audio` first if you only
        have a file path. Returns `(beats, downbeats)`, each an array of
        times in seconds.
        """
        if self._status != "ready" or self._runtime is None:
            raise RuntimeError("BeatThisTracker must be ready; call load() before infer()")
        return self._runtime(signal, sr)

    def infer_file(self, audio_path, **kwargs):
        """Run beat/downbeat tracking directly on an audio file path."""
        if self._status != "ready" or self._runtime is None:
            raise RuntimeError("BeatThisTracker must be ready; call load() before infer_file()")
        from .preprocessing import load_audio

        signal, sr = load_audio(audio_path)
        return self._runtime(signal, sr)

    def release(self) -> "BeatThisTracker":
        if self._status == "closed":
            return self
        self._runtime = None
        self._status = "released"
        return self

    def close(self) -> "BeatThisTracker":
        if self._status != "closed":
            self.release()
            self._status = "closed"
        return self

    def cache_info(self) -> dict:
        name = self.checkpoint if isinstance(self.checkpoint, str) else DEFAULT_CHECKPOINT
        is_shortname = isinstance(self.checkpoint, str) and not (
            self.checkpoint.startswith("http://")
            or self.checkpoint.startswith("https://")
            or Path(self.checkpoint).exists()
        )
        info = {
            "status": self._status,
            "model_loaded": self._runtime is not None,
            "checkpoint": self.checkpoint,
            "device": str(self.device) if self.device is not None else None,
            "dbn": self.dbn,
        }
        if is_shortname:
            artifact = checkpoint_artifact(name)
            path = default_checkpoint_path(name, cache_dir=self.cache_dir)
            info.update({
                "checkpoint_path": str(path),
                "checkpoint_cached": path.is_file(),
                "checkpoint_sha256": artifact.get("sha256", ""),
            })
        else:
            path = Path(self.checkpoint) if not str(self.checkpoint).startswith("http") else None
            info.update({
                "checkpoint_path": str(path) if path else self.checkpoint,
                "checkpoint_cached": path.is_file() if path else None,
                "checkpoint_sha256": "",
            })
        return info

    def __enter__(self) -> "BeatThisTracker":
        return self.load()

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


__all__ = ["BeatThisTracker"]
