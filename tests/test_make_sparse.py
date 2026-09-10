"""Pin `TransitionModel.make_sparse`'s numpy CSR builder against real scipy.

`bar_tracking/hmm.py::TransitionModel.make_sparse` builds CSR arrays by hand
instead of round-tripping through `scipy.sparse.csr_matrix(...)`, precisely
so this package has no runtime dependency on scipy (see that method's
docstring). This test is the guarantee that the hand-rolled version really
is equivalent: it feeds randomised, duplicate-heavy (row, col) pairs -- the
exact case the docstring calls out ("duplicate entries summed") -- through
both implementations and asserts identical CSR content.

scipy is a dev-only dependency (see `pyproject.toml`'s `[project.optional-
dependencies].dev`); this test is skipped cleanly if it is not installed.
"""

import numpy as np
import pytest

from beat_this_infer.bar_tracking.hmm import TransitionModel

scipy_sparse = pytest.importorskip("scipy.sparse")


def _random_duplicate_heavy_transitions(rng, num_states, num_transitions):
    """Every state must appear at least once as a `prev_state` (see
    `make_sparse`'s docstring: "there *must* be a transition *from* every
    state"), so seed one transition per state first, then pile randomised,
    likely-duplicate (states, prev_states) pairs on top.
    """
    states = rng.integers(0, num_states, size=num_states)
    # a permutation guarantees every state appears at least once as a
    # `prev_state`, satisfying that requirement regardless of num_transitions
    prev_states = rng.permutation(num_states)
    probabilities = rng.uniform(0.1, 1.0, size=num_states)

    extra = max(0, num_transitions - num_states)
    if extra:
        # small ranges relative to num_states to force lots of duplicate
        # (state, prev_state) pairs, exercising the "sum duplicate entries" path
        states = np.concatenate([states, rng.integers(0, num_states, size=extra)])
        prev_states = np.concatenate(
            [prev_states, rng.integers(0, num_states, size=extra)]
        )
        probabilities = np.concatenate(
            [probabilities, rng.uniform(0.1, 1.0, size=extra)]
        )

    # normalize so every prev_state's outgoing probabilities sum to 1
    # (make_sparse requires this -- "Not a probability distribution" otherwise)
    sums = np.bincount(prev_states, weights=probabilities, minlength=num_states)
    probabilities = probabilities / sums[prev_states]
    return states, prev_states, probabilities


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("num_states,num_transitions", [(5, 40), (20, 300), (50, 50)])
def test_make_sparse_matches_scipy_csr(seed, num_states, num_transitions):
    rng = np.random.default_rng(seed)
    states, prev_states, probabilities = _random_duplicate_heavy_transitions(
        rng, num_states, num_transitions
    )

    got_states, got_pointers, got_probabilities = TransitionModel.make_sparse(
        states, prev_states, probabilities
    )

    expected = scipy_sparse.csr_matrix(
        (probabilities, (states, prev_states)), shape=(num_states, num_states)
    )

    assert np.array_equal(got_pointers, expected.indptr.astype(got_pointers.dtype))
    assert np.array_equal(got_states, expected.indices.astype(got_states.dtype))
    assert np.allclose(got_probabilities, expected.data)


def test_make_sparse_rejects_non_probability_distribution():
    states = np.array([0, 1])
    prev_states = np.array([0, 0])
    probabilities = np.array([0.5, 0.2])  # sums to 0.7, not 1
    with pytest.raises(ValueError):
        TransitionModel.make_sparse(states, prev_states, probabilities)
