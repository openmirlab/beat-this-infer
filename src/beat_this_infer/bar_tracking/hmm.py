"""Sparse-transition Viterbi HMM core for bar tracking.

Verbatim extraction (Viterbi path only) from madmom-infer's numpy
reimplementation of madmom's Cython Viterbi decoder (`madmom_infer/ml/hmm.py`),
itself a port of Böck et al.'s bar-tracking DBN. It lives here rather than as
a dependency so beat-this-infer's bar tracking has no runtime dependency on
madmom or madmom_infer.

Reads: numpy
"""

import warnings

import numpy as np


def _segment_reduce(ufunc, values, pointers, identity):
    """
    Segment-reduce `values` over the ragged CSR row ranges defined by `pointers`.

    Parameters
    ----------
    ufunc : numpy ufunc
        Reduction ufunc, e.g. ``np.maximum`` or ``np.add``.
    values : numpy array, shape (pointers[-1],)
        Flat array to reduce, indexed the same way as ``TransitionModel.states``/
        ``probabilities`` (i.e. row ``s``'s entries are ``values[pointers[s]:
        pointers[s + 1]]``).
    pointers : numpy array, shape (num_states + 1,)
        CSR row pointers (see :class:`TransitionModel`).
    identity : float
        Value to use for rows with zero entries (``-inf`` for max, ``0.0`` for sum).

    Returns
    -------
    numpy array, shape (num_states,)
        Per-row reduction, with `identity` substituted for empty rows.

    """
    num_states = len(pointers) - 1
    seg_start = pointers[:-1]
    if len(values) == 0:
        return np.full(num_states, identity, dtype=float)
    # pad with a sentinel so a trailing empty segment (seg_start == len(values))
    # doesn't raise IndexError inside reduceat; the sentinel's own value never
    # survives, since we overwrite every empty-segment result explicitly below
    padded = np.append(values, identity)
    result = ufunc.reduceat(padded, seg_start)
    # reduceat's "copy the element" shortcut for zero-length segments does not
    # give the reduction identity -- overwrite those rows explicitly
    empty = pointers[:-1] == pointers[1:]
    if empty.any():
        result = np.asarray(result, dtype=float).copy()
        result[empty] = identity
    return result


class TransitionModel(object):
    """
    Transition model class for a HMM.

    The transition model is defined similar to a scipy compressed sparse row
    matrix and holds all transition probabilities from one state to another.
    This allows an efficient Viterbi decoding of the HMM.

    Parameters
    ----------
    states : numpy array
        All states transitioning to state s are stored in:
        states[pointers[s]:pointers[s+1]]
    pointers : numpy array
        Pointers for the `states` array for state s.
    probabilities : numpy array
        The corresponding transition are stored in:
        probabilities[pointers[s]:pointers[s+1]].

    Notes
    -----
    This class should be either used for loading saved transition models or
    being sub-classed to define a specific transition model.

    See Also
    --------
    scipy.sparse.csr_matrix

    """

    def __init__(self, states, pointers, probabilities):
        self.states = states
        self.pointers = pointers
        self.probabilities = probabilities

    @property
    def num_states(self):
        """Number of states."""
        return len(self.pointers) - 1

    @property
    def num_transitions(self):
        """Number of transitions."""
        return len(self.probabilities)

    @property
    def log_probabilities(self):
        """Transition log probabilities."""
        return np.log(self.probabilities)

    @staticmethod
    def make_sparse(states, prev_states, probabilities):
        """
        Return a sparse representation of dense transitions.

        This method removes all duplicate states and thus allows an efficient
        Viterbi decoding of the HMM.

        Parameters
        ----------
        states : numpy array, shape (num_transitions,)
            Array with states (i.e. destination states).
        prev_states : numpy array, shape (num_transitions,)
            Array with previous states (i.e. origination states).
        probabilities : numpy array, shape (num_transitions,)
            Transition probabilities.

        Returns
        -------
        states : numpy array
            All states transitioning to state s are returned in:
            states[pointers[s]:pointers[s+1]]
        pointers : numpy array
            Pointers for the `states` array for state s.
        probabilities : numpy array
            The corresponding transition are returned in:
            probabilities[pointers[s]:pointers[s+1]].

        See Also
        --------
        :class:`TransitionModel`

        """
        states = np.asarray(states)
        prev_states = np.asarray(prev_states, dtype=int)
        probabilities = np.asarray(probabilities)
        if not np.allclose(np.bincount(prev_states, weights=probabilities), 1):
            raise ValueError('Not a probability distribution.')
        # Build the CSR arrays directly instead of round-tripping through
        # `scipy.sparse.csr_matrix((probabilities, (states, prev_states)))`. Same result --
        # row-major order, column indices sorted within each row, duplicate (row, column)
        # entries summed -- but it keeps this package's runtime dependency set to numpy alone,
        # which matters because the provider image consuming it ships no scipy.
        # `tests/test_make_sparse.py` pins the equivalence against real scipy.
        # Looking through prev_states is enough to size the matrix, because there *must* be a
        # transition *from* every state.
        num_states = int(max(prev_states)) + 1
        order = np.lexsort((prev_states, states))
        rows, cols, values = states[order], prev_states[order], probabilities[order]
        if len(rows):
            starts = np.empty(len(rows), dtype=bool)
            starts[0] = True
            np.logical_or(rows[1:] != rows[:-1], cols[1:] != cols[:-1], out=starts[1:])
            group_starts = np.flatnonzero(starts)
            rows, cols = rows[group_starts], cols[group_starts]
            values = np.add.reduceat(values, group_starts)
        pointers = np.zeros(num_states + 1, dtype=np.uint32)
        np.cumsum(np.bincount(rows, minlength=num_states), out=pointers[1:])
        return cols.astype(np.uint32), pointers, values.astype(dtype=float)

    @classmethod
    def from_dense(cls, states, prev_states, probabilities):
        """
        Instantiate a TransitionModel from dense transitions.

        Parameters
        ----------
        states : numpy array, shape (num_transitions,)
            Array with states (i.e. destination states).
        prev_states : numpy array, shape (num_transitions,)
            Array with previous states (i.e. origination states).
        probabilities : numpy array, shape (num_transitions,)
            Transition probabilities.

        Returns
        -------
        :class:`TransitionModel` instance
            TransitionModel instance.

        """
        transitions = cls.make_sparse(states, prev_states, probabilities)
        return cls(*transitions)


class ObservationModel(object):
    """
    Observation model class for a HMM.

    The observation model is defined as a plain 1D numpy array `pointers` and
    the methods `log_densities()` and `densities()` which return 2D numpy
    arrays with the (log) densities of the observations.

    Parameters
    ----------
    pointers : numpy array (num_states,)
        Pointers from HMM states to the correct densities. The length of the
        array must be equal to the number of states of the HMM and pointing
        from each state to the corresponding column of the array returned
        by one of the `log_densities()` or `densities()` methods. The
        `pointers` type must be np.uint32.

    """

    def __init__(self, pointers):
        self.pointers = pointers

    def log_densities(self, observations):
        """
        Log densities (or probabilities) of the observations for each state.

        Parameters
        ----------
        observations : numpy array
            Observations.

        Returns
        -------
        numpy array
            Log densities as a 2D numpy array with the number of rows being
            equal to the number of observations and the columns representing
            the different observation log probability densities.

        """
        raise NotImplementedError('must be implemented by subclass')

    def densities(self, observations):
        """
        Densities (or probabilities) of the observations for each state.

        This defaults to computing the exp of the `log_densities`.
        You can provide a special implementation to speed-up everything.

        Parameters
        ----------
        observations : numpy array
            Observations.

        Returns
        -------
        numpy array
            Densities as a 2D numpy array with the number of rows being equal
            to the number of observations and the columns representing the
            different observation log probability densities.

        """
        return np.exp(self.log_densities(observations))


class HiddenMarkovModel(object):
    """
    Hidden Markov Model

    To search for the best path through the state space with the Viterbi
    algorithm, the following parameters must be defined.

    Parameters
    ----------
    transition_model : :class:`TransitionModel` instance
        Transition model.
    observation_model : :class:`ObservationModel` instance
        Observation model.
    initial_distribution : numpy array, optional
        Initial state distribution; if 'None' a uniform distribution is
        assumed.

    """

    def __init__(self, transition_model, observation_model,
                 initial_distribution=None):
        self.transition_model = transition_model
        self.observation_model = observation_model
        if initial_distribution is None:
            initial_distribution = np.ones(transition_model.num_states,
                                           dtype=float) / \
                                   transition_model.num_states
        if not np.allclose(initial_distribution.sum(), 1):
            raise ValueError('Initial distribution is not a probability '
                             'distribution.')
        self.initial_distribution = initial_distribution
        # attributes needed for stateful processing (i.e. forward())
        self._prev = self.initial_distribution.copy()

    def reset(self, initial_distribution=None):
        """
        Reset the HMM to its initial state.

        Parameters
        ----------
        initial_distribution : numpy array, optional
            Reset to this initial state distribution.

        """
        self._prev = initial_distribution or self.initial_distribution.copy()

    def viterbi(self, observations):
        """
        Determine the best path with the Viterbi algorithm.

        Parameters
        ----------
        observations : numpy array
            Observations to decode the optimal path for.

        Returns
        -------
        path : numpy array
            Best state-space path sequence.
        log_prob : float
            Corresponding log probability.

        """
        tm = self.transition_model
        tm_states = np.asarray(tm.states, dtype=np.uint32)
        tm_pointers = np.asarray(tm.pointers, dtype=np.uint32)
        tm_log_probabilities = np.asarray(tm.log_probabilities, dtype=float)
        num_states = tm.num_states

        om = self.observation_model
        num_observations = len(observations)
        om_pointers = np.asarray(om.pointers, dtype=np.uint32)
        om_densities = np.asarray(om.log_densities(observations), dtype=float)
        # density_matrix[frame, state] = om_densities[frame, om_pointers[state]]
        density_matrix = om_densities[:, om_pointers]

        # back-tracking pointers, one row per frame
        bt_pointers = np.zeros((num_observations, num_states), dtype=np.uint32)

        # previous viterbi variables, init with the initial state distribution
        previous_viterbi = np.log(self.initial_distribution).astype(float)

        seg_start = tm_pointers[:-1]
        seg_end = tm_pointers[1:]
        empty_segment = seg_start == seg_end
        segment_lengths = seg_end - seg_start
        num_transitions = tm.num_transitions
        idx_full = np.arange(num_transitions)

        for frame in range(num_observations):
            # score of every transition (destination-state density added later,
            # since it is a constant offset per destination state and doesn't
            # change which candidate attains the row max)
            candidate = previous_viterbi[tm_states] + tm_log_probabilities

            # np.fmax (NaN-ignoring), not np.maximum (NaN-propagating): pyx's
            # sequential `if transition_prob > current_viterbi[state]:` scan
            # (hmm.pyx:552) never lets a NaN transition_prob win a comparison,
            # so a single poisoned predecessor (e.g. from a NaN density a few
            # frames back) doesn't stop a state from picking up its true max
            # among the *other*, still-valid predecessors. np.maximum would
            # propagate that NaN across the whole segment instead.
            seg_max = _segment_reduce(np.fmax, candidate, tm_pointers, -np.inf)

            if num_transitions > 0:
                # recover, per row, the index of the *first* transition
                # attaining the row max (madmom's hmm.pyx:552 uses strict `>`,
                # so ties keep the earliest-encountered predecessor -- this
                # matches np.argmax's own first-occurrence tie-break)
                seg_max_per_transition = np.repeat(seg_max, segment_lengths)
                # NaN != NaN, so a NaN candidate (poisoned predecessor) never
                # matches here either -- it can't become the backtrack target
                match = candidate == seg_max_per_transition
                candidate_pos = np.where(match, idx_full, num_transitions)
                seg_argmin = _segment_reduce(np.minimum,
                                             candidate_pos.astype(float),
                                             tm_pointers, float(num_transitions))
                seg_argmin = seg_argmin.astype(np.int64)
                # a segment is only safely indexable if it's non-empty AND a
                # match was actually found (a segment where every candidate is
                # NaN -- e.g. NaN density -- has no match, and seg_argmin
                # stays at the num_transitions sentinel)
                safe = (~empty_segment) & (seg_argmin < num_transitions)
                bt_pointers[frame, safe] = tm_states[seg_argmin[safe]]

            current_viterbi = seg_max + density_matrix[frame]
            # a NaN density (or an all-NaN candidate segment) must decode to
            # -inf, exactly like pyx's reset value survives when nothing ever
            # wins the `>` comparison -- not propagate as NaN
            nan_result = np.isnan(current_viterbi)
            if nan_result.any():
                current_viterbi[nan_result] = -np.inf
            previous_viterbi = current_viterbi

        state = int(np.argmax(previous_viterbi))
        log_probability = float(previous_viterbi[state])

        if np.isinf(log_probability):
            warnings.warn('-inf log probability during Viterbi decoding '
                          'cannot find a valid path', RuntimeWarning)
            return np.empty(0, dtype=np.uint32), log_probability

        path = np.empty(num_observations, dtype=np.uint32)
        for frame in range(num_observations - 1, -1, -1):
            path[frame] = state
            state = int(bt_pointers[frame, state])

        return path, log_probability


# alias
HMM = HiddenMarkovModel
