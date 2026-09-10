"""`Postprocessor.postp_dbn` must build `combined_act` exactly as upstream does.

Asserts the DBN input construction on the array itself (not by reading the
source): given known beat/downbeat logits, compute the expected
`combined_act` independently with the load-bearing formula from the brief --
`prob = sigmoid(logits.double())`, `eps = 1e-5`,
`prob = prob*(1-eps) + eps/2`, then
`combined_act = np.vstack((np.maximum(beat_prob - downbeat_prob, eps/2), downbeat_prob)).T`
-- and compare it against what `Postprocessor` actually hands to the DBN, by
substituting a capturing double for the real DBN so no bar-tracking logic
needs to run.
"""

import numpy as np
import torch

from beat_this_infer.model.postprocessor import Postprocessor


class _CapturingDBN:
    """Records the `combined_act` array it was called with; returns no beats."""

    def __init__(self):
        self.calls = []

    def __call__(self, combined_act):
        self.calls.append(np.array(combined_act, copy=True))
        return np.empty((0, 2))


def _expected_combined_act(beat_logits: np.ndarray, downbeat_logits: np.ndarray) -> np.ndarray:
    """Independent re-derivation of the formula (not the code under test)."""

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    eps = 1e-5
    beat_prob = sigmoid(beat_logits.astype(np.float64))
    downbeat_prob = sigmoid(downbeat_logits.astype(np.float64))
    beat_prob = beat_prob * (1 - eps) + eps / 2
    downbeat_prob = downbeat_prob * (1 - eps) + eps / 2
    return np.vstack((np.maximum(beat_prob - downbeat_prob, eps / 2), downbeat_prob)).T


def test_postp_dbn_builds_combined_act_per_upstream_formula():
    rng = np.random.default_rng(42)
    num_frames = 200
    beat_logits = rng.normal(scale=4.0, size=num_frames).astype(np.float32)
    downbeat_logits = rng.normal(scale=4.0, size=num_frames).astype(np.float32)

    postp = Postprocessor(type="dbn", fps=50)
    capturing_dbn = _CapturingDBN()
    postp.dbn = capturing_dbn

    beat = torch.from_numpy(beat_logits).unsqueeze(0)
    downbeat = torch.from_numpy(downbeat_logits).unsqueeze(0)
    mask = torch.ones_like(beat, dtype=torch.bool)

    postp.postp_dbn(beat, downbeat, mask)

    assert len(capturing_dbn.calls) == 1
    actual = capturing_dbn.calls[0]
    expected = _expected_combined_act(beat_logits, downbeat_logits)

    assert actual.shape == (num_frames, 2)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected)


def test_postp_dbn_respects_padding_mask():
    rng = np.random.default_rng(7)
    num_frames = 50
    valid = 30
    beat_logits = rng.normal(size=num_frames).astype(np.float32)
    downbeat_logits = rng.normal(size=num_frames).astype(np.float32)

    postp = Postprocessor(type="dbn", fps=50)
    capturing_dbn = _CapturingDBN()
    postp.dbn = capturing_dbn

    beat = torch.from_numpy(beat_logits).unsqueeze(0)
    downbeat = torch.from_numpy(downbeat_logits).unsqueeze(0)
    mask = torch.zeros_like(beat, dtype=torch.bool)
    mask[:, :valid] = True

    postp.postp_dbn(beat, downbeat, mask)

    actual = capturing_dbn.calls[0]
    expected = _expected_combined_act(beat_logits[:valid], downbeat_logits[:valid])
    assert actual.shape == (valid, 2)
    np.testing.assert_allclose(actual, expected)
