"""Synthetic activations through `BarTracker` must recover a stable, regular bar structure.

`bar_tracking/` is a frozen, verified-bit-identical port of madmom's DBN (see
that package's `__init__.py` and `CLAUDE.md`) -- this test does not probe its
internals, only its end-to-end behavior: feed it a clean, regular 4/4
activation function (beats every 0.5s at 120 BPM, a downbeat every 4th beat)
built the same way `Postprocessor.postp_dbn` builds `combined_act`, and check
the decoded output is a stable, correctly-spaced 4/4 bar structure.
"""

import numpy as np

from beat_this_infer.bar_tracking import BarTracker

FPS = 50


def _synthetic_activations(bpm=120.0, beats_per_bar=4, num_bars=8, fps=FPS, peak_width=2):
    """Build a (num_frames, 2) activation array in the same shape/semantics
    `Postprocessor.postp_dbn` feeds the DBN: column 0 is
    `max(beat_prob - downbeat_prob, floor)` (beat-but-not-downbeat), column 1
    is `downbeat_prob`. Sharp peaks at the exact beat/downbeat frames, low
    floor elsewhere.
    """
    beat_period_frames = 60.0 * fps / bpm
    num_beats = beats_per_bar * num_bars
    beat_frames = np.round(np.arange(num_beats) * beat_period_frames).astype(int)
    num_frames = beat_frames[-1] + int(beat_period_frames) + 10

    floor = 1e-5 / 2
    beat_prob = np.full(num_frames, floor)
    downbeat_prob = np.full(num_frames, floor)
    for i, frame in enumerate(beat_frames):
        for offset in range(-peak_width, peak_width + 1):
            f = frame + offset
            if 0 <= f < num_frames:
                weight = max(0.0, 1.0 - abs(offset) / (peak_width + 1))
                peak = 0.05 + 0.9 * weight
                if i % beats_per_bar == 0:
                    downbeat_prob[f] = max(downbeat_prob[f], peak)
                else:
                    beat_prob[f] = max(beat_prob[f], peak)
    combined_act = np.vstack((np.maximum(beat_prob - downbeat_prob, floor), downbeat_prob)).T
    return combined_act, beat_frames, beat_period_frames


def test_bar_tracker_recovers_regular_4_4_structure():
    activations, beat_frames, beat_period_frames = _synthetic_activations(
        bpm=120.0, beats_per_bar=4, num_bars=8
    )
    tracker = BarTracker(beats_per_bar=[3, 4], min_bpm=55.0, max_bpm=215.0, fps=FPS)

    result = tracker(activations)

    assert result.shape[1] == 2
    assert len(result) > 0

    times, beat_numbers = result[:, 0], result[:, 1]

    # beat numbers must cycle 1..4 (natural counting) with the downbeat = 1
    assert set(np.unique(beat_numbers)).issubset({1.0, 2.0, 3.0, 4.0})
    assert 1.0 in beat_numbers

    # detected beats should be regularly spaced at ~0.5s (120 BPM)
    intervals = np.diff(times)
    expected_interval = beat_period_frames / FPS
    assert np.allclose(intervals, expected_interval, atol=0.03)

    # downbeats occur exactly every 4th detected beat
    downbeat_positions = np.nonzero(beat_numbers == 1.0)[0]
    assert len(downbeat_positions) >= 2
    downbeat_gaps = np.diff(downbeat_positions)
    assert np.all(downbeat_gaps == 4)


def test_bar_tracker_is_deterministic():
    activations, _, _ = _synthetic_activations(bpm=100.0, beats_per_bar=3, num_bars=6)
    tracker_a = BarTracker(beats_per_bar=[3, 4], min_bpm=55.0, max_bpm=215.0, fps=FPS)
    tracker_b = BarTracker(beats_per_bar=[3, 4], min_bpm=55.0, max_bpm=215.0, fps=FPS)

    result_a = tracker_a(activations)
    result_b = tracker_b(activations)

    np.testing.assert_array_equal(result_a, result_b)


def test_bar_tracker_no_activations_returns_empty():
    tracker = BarTracker(beats_per_bar=[3, 4], min_bpm=55.0, max_bpm=215.0, fps=FPS)
    empty_activations = np.full((100, 2), 1e-5 / 2)
    result = tracker(empty_activations)
    assert result.shape == (0, 2)
