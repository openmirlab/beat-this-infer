"""Beat This! -- transformer beat/downbeat tracker (inference only).

Based on: https://github.com/CPJKU/beat_this
(commit b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c, MIT)
Paper: Foscarin, F., Schlüter, J., and Widmer, G., "Beat this! Accurate beat
tracking without DBN postprocessing," ISMIR 2024.

Two substantive changes over upstream: (a) training code is not vendored at
all; (b) upstream's optional DBN postprocessing, which imports the real
`madmom` package, is replaced by `beat_this_infer.bar_tracking` -- a native,
numpy-only, already-verified-bit-identical port of the same Böck et al. DBN
-- and the DBN is the DEFAULT postprocessor here (upstream defaults to the
"minimal" peak-picker). That default flip is the whole point of this
package: the minimal postprocessor over-triggers downbeats badly (measured:
40 downbeats for 80 beats on a 64s track; 10 downbeats for 12 beats on a 6s
clip), while routing the same activations through the DBN yields a clean,
correct 4/4. `dbn=False` still selects the minimal postprocessor. This
package therefore has no runtime dependency on madmom or scipy -- see
`tests/test_import.py`.

Public surface: `BeatThisTracker` (session.py) for the explicit
load/infer/release/close lifecycle; `Audio2Beats`/`File2Beats`/`Spect2Frames`
(inference.py) for upstream's original stateless classes; `ensure_checkpoint`
(download.py) for checkpoint retrieval. `__version__` is single-sourced from
`__about__.py`.

Usage:
    from beat_this_infer import BeatThisTracker

    with BeatThisTracker(checkpoint="final0", device="auto") as tracker:
        beats, downbeats = tracker.infer_file("path/to/audio.wav")

Reads: __about__.py · .session (BeatThisTracker) · .inference · .download
"""

from .__about__ import __version__
from .download import ensure_checkpoint
from .inference import Audio2Beats, Audio2Frames, File2Beats, File2File, Spect2Frames
from .session import BeatThisTracker

__all__ = [
    "BeatThisTracker",
    "Audio2Beats",
    "Audio2Frames",
    "File2Beats",
    "File2File",
    "Spect2Frames",
    "ensure_checkpoint",
    "__version__",
]
