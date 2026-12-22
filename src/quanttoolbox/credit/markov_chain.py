"""Expected hitting times for discrete-time Markov chains.

Solve the first-step linear system for the expected time to reach a target
rating set.
"""

from __future__ import annotations

import numpy as np


def expected_hitting_time(p: np.ndarray, target_states: np.ndarray) -> np.ndarray:
    """Expected number of steps to reach any state in `target_states`
    (0-indexed) from each state of the time-homogeneous discrete-time
    Markov chain with transition matrix `p`. Entries for target states
    are 0 (already there). States that do not reach the target with
    probability one have infinite expected hitting time, even when a path
    to the target exists. An empty target set gives infinity everywhere.

    Solved via first-step analysis: for each non-target state `i`,
    ``h[i] = 1 + sum_j p[i,j] * h[j]`` restricted to the non-target
    states that reach the target almost surely. The matrix must be finite,
    nonnegative, square and row-stochastic; target indices must be valid
    integers.
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] == 0:
        raise ValueError("p must be a nonempty square transition matrix")
    if (
        np.any(~np.isfinite(p))
        or np.any(p < 0)
        or not np.allclose(p.sum(axis=1), 1.0, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("p must contain nonnegative finite probabilities with row sums one")
    n = p.shape[0]
    target = np.asarray(target_states)
    if target.ndim != 1 or (target.size and not np.issubdtype(target.dtype, np.integer)):
        raise ValueError("target_states must be a one-dimensional sequence of integer indices")
    if np.any((target < 0) | (target >= n)):
        raise ValueError("target state indices are outside the transition matrix")
    target = target.astype(int)
    is_target = np.zeros(n, dtype=bool)
    is_target[target] = True

    def predecessors(seeds: np.ndarray, stop_at_target: bool = False) -> np.ndarray:
        reached = seeds.copy()
        pending = list(np.flatnonzero(seeds))
        while pending:
            state = pending.pop()
            previous = (p[:, state] > 0) & ~reached
            if stop_at_target:
                previous &= ~is_target
            found = np.flatnonzero(previous)
            reached[found] = True
            pending.extend(found)
        return reached

    # In a finite chain, avoiding the target forever means entering a closed
    # non-target class. Any positive chance of reaching such a class makes
    # the unconditional expected hitting time infinite.
    can_reach_target = predecessors(is_target)
    infinite = predecessors(~can_reach_target, stop_at_target=True)
    finite = np.flatnonzero(~infinite & ~is_target)
    h = np.full(n, np.inf)
    h[is_target] = 0.0
    if finite.size:
        a = -p[np.ix_(finite, finite)]
        # Sum exit probabilities instead of subtracting an almost-one
        # self-transition probability, which can erase rare arrivals.
        exits = p[finite].copy()
        exits[np.arange(finite.size), finite] = 0.0
        np.fill_diagonal(a, exits.sum(axis=1))
        h[finite] = np.linalg.solve(a, np.ones(finite.size))
    return h


def transition_curves(generator, times, *, order=0):
    """Continuous-time transition matrices or time derivatives on a time grid.

    Returns ``(len(times), states, states)`` for exp(t Q), or Q**order @ exp(t Q).
    Q uses row-generator convention: nonnegative off-diagonals and zero row sums.
    Times must be finite and nonnegative. Derivatives are signed, not probabilities.
    No projection or clipping of an invalid generator is performed.
    """
    from scipy.linalg import expm

    q = np.asarray(generator, dtype=float)
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if q.ndim != 2 or not q.size or q.shape[0] != q.shape[1] or not np.isfinite(q).all():
        raise ValueError("generator must be a finite nonempty square matrix")
    off_diagonal = q.copy()
    np.fill_diagonal(off_diagonal, 0)
    if (
        np.any(off_diagonal < 0)
        or np.any(np.diag(q) > 0)
        or not np.allclose(q.sum(axis=1), 0, atol=1e-10, rtol=0)
    ):
        raise ValueError("generator must have nonnegative off-diagonals and zero row sums")
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("times must be a finite nonnegative scalar or one-dimensional grid")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("order must be a nonnegative integer")
    power = np.linalg.matrix_power(q, order)
    return np.array([power @ expm(t * q) for t in times]).reshape(len(times), len(q), len(q))


def group_migration(generator, times, source, target, order=0):
    """Probability of a destination set from each selected origin, or derivative.

    source is a sequence of state indices; target is one index or a sequence of
    distinct indices. The result is ``(len(times), len(source))``. Empty state
    selections are allowed; duplicates and out-of-range indices are rejected.
    """
    curves = transition_curves(generator, times, order=order)
    n = curves.shape[-1]

    def indices(values):
        a = np.atleast_1d(np.asarray(values))
        if a.ndim != 1 or (a.size and not np.issubdtype(a.dtype, np.integer)):
            raise ValueError("states must be integer indices")
        if np.any((a < 0) | (a >= n)) or len(np.unique(a)) != a.size:
            raise ValueError("state indices must be distinct and in range")
        return a.astype(int)

    origins, destinations = indices(source), indices(target)
    return curves[:, origins][:, :, destinations].sum(axis=2)
