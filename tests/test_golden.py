"""Golden regression test: real inference on a reference audio file vs a recorded baseline.

Opt-in only, like the other real-checkpoint tests in this repo: runs the real
`BeatThisTracker` over an audio file pointed at by
`$BEAT_THIS_INFER_GOLDEN_AUDIO`, and diffs the resulting beat/downbeat times
against a `.npz` reference pointed at by `$BEAT_THIS_INFER_GOLDEN_REF`
(arrays `beats` and `downbeats`, seconds). Neither env var is set in CI or by
default locally, so this test is skipped rather than downloading checkpoints
or bundling audio. Does NOT install or import upstream `beat_this` -- the
reference `.npz` is captured once, offline, by whatever tool produced it (see
this repo's `tools/` if a capture script exists) and then just diffed here.
"""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.golden


def _golden_paths():
    audio = os.environ.get("BEAT_THIS_INFER_GOLDEN_AUDIO")
    ref = os.environ.get("BEAT_THIS_INFER_GOLDEN_REF")
    if not audio or not ref:
        return None, None
    audio_path, ref_path = Path(audio), Path(ref)
    if not audio_path.exists() or not ref_path.exists():
        return None, None
    return audio_path, ref_path


@pytest.mark.skipif(
    _golden_paths() == (None, None),
    reason=(
        "set BEAT_THIS_INFER_GOLDEN_AUDIO and BEAT_THIS_INFER_GOLDEN_REF "
        "to a real audio file and a reference .npz to run this test"
    ),
)
def test_infer_matches_golden_reference():
    import numpy as np

    from beat_this_infer import BeatThisTracker

    audio_path, ref_path = _golden_paths()
    reference = np.load(ref_path)

    with BeatThisTracker(checkpoint="final0", device="cpu") as tracker:
        beats, downbeats = tracker.infer_file(audio_path)

    np.testing.assert_allclose(
        np.asarray(beats), reference["beats"], atol=1e-3,
        err_msg="beat times diverged from golden reference",
    )
    np.testing.assert_allclose(
        np.asarray(downbeats), reference["downbeats"], atol=1e-3,
        err_msg="downbeat times diverged from golden reference",
    )
