"""Linear-Gaussian state-space models and the Kalman filter.

Ported from QuantToolBox/ects/{state_space_model,ssm_set,ssm_steady_state,
Kalman_filtering}.m

Model convention (matching the original):

    measurement:  y_t = Z_t @ a_t + d_t + eps_t,   eps_t ~ N(0, H_t)
    transition:   a_t = T_t @ a_{t-1} + c_t + R_t @ eta_t,   eta_t ~ N(0, Q_t)

Translation notes:

- ``state_space_model``/``ssm_set`` (construct and validate a state-space
  model, optionally time-varying via 3-D arrays) are consolidated into
  the ``StateSpaceModel`` dataclass, whose ``__post_init__`` performs the
  same dimension-consistency checks the original returned as a
  ``retcode`` flag.
- Singular innovation covariances use their positive-eigenvalue subspace.
  Likelihoods are evaluated on that support; impossible observations are
  rejected instead of receiving an artificial determinant floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quanttoolbox.linalg.special_matrices import reshapec, vec


@dataclass
class StateSpaceModel:
    """Linear-Gaussian state-space model. Pass time-invariant matrices (2-D
    arrays) for a constant model, or time-varying matrices (3-D arrays,
    last axis = time) for a time-varying one.

    Original: ects/state_space_model.m (+ ects/ssm_set.m for allocating
    empty time-varying matrix blocks -- just use ``np.zeros((n, m, nobs))``
    etc. directly in Python instead of a dedicated allocator function)
    """

    z: np.ndarray  # (n, m) or (n, m, nobs) -- measurement loading
    d: np.ndarray  # (n,) or (n, nobs) -- measurement intercept
    h: np.ndarray  # (n, n) or (n, n, nobs) -- measurement noise covariance
    t: np.ndarray  # (m, m) or (m, m, nobs) -- transition matrix
    c: np.ndarray  # (m,) or (m, nobs) -- transition intercept
    r: np.ndarray  # (m, g) or (m, g, nobs) -- state noise loading
    q: np.ndarray  # (g, g) or (g, g, nobs) -- state noise covariance

    time_varying: bool = field(init=False)
    n: int = field(init=False)
    m: int = field(init=False)
    g: int = field(init=False)
    nobs: int | None = field(init=False)

    def __post_init__(self) -> None:
        self.time_varying = self.z.ndim == 3
        if not self.time_varying:
            self.n, self.m = self.z.shape
            self.g = self.r.shape[1]
            self.nobs = None
            ok = (
                self.d.shape == (self.n,)
                and self.h.shape == (self.n, self.n)
                and self.t.shape == (self.m, self.m)
                and self.c.shape == (self.m,)
                and self.r.shape == (self.m, self.g)
                and self.q.shape == (self.g, self.g)
            )
        else:
            self.n, self.m, self.nobs = self.z.shape
            self.g = self.r.shape[1]
            ok = (
                self.d.shape == (self.n, self.nobs)
                and self.h.shape == (self.n, self.n, self.nobs)
                and self.t.shape == (self.m, self.m, self.nobs)
                and self.c.shape == (self.m, self.nobs)
                and self.r.shape == (self.m, self.g, self.nobs)
                and self.q.shape == (self.g, self.g, self.nobs)
            )
        if not ok:
            raise ValueError("StateSpaceModel: inconsistent matrix dimensions")


def steady_state(ssm: StateSpaceModel) -> tuple[np.ndarray, np.ndarray]:
    """Steady-state (unconditional) mean and covariance of the state, for a
    time-invariant, stable state-space model: a_bar = (I-T)^-1 c,
    vec(P_bar) = (I - T ⊗ T)^-1 vec(R Q R').

    Original: ects/ssm_steady_state.m
    """
    if ssm.time_varying:
        raise ValueError("steady_state: model is time-varying")

    if not np.isfinite(ssm.t).all() or np.any(np.abs(np.linalg.eigvals(ssm.t)) >= 1):
        raise ValueError("steady_state: the model must be stable (all transition roots inside 1)")
    m = ssm.m
    a_bar = np.linalg.solve(np.eye(m) - ssm.t, ssm.c)
    w = np.eye(m * m) - np.kron(ssm.t, ssm.t)
    p_bar = reshapec(np.linalg.solve(w, vec(ssm.r @ ssm.q @ ssm.r.T)), m, m)
    return a_bar, (p_bar + p_bar.T) / 2


@dataclass
class KalmanFilterResult:
    y_pred: np.ndarray  # (nobs, n) predicted observations y(t|t-1)
    v: np.ndarray  # (nobs, n) innovations
    f: np.ndarray  # (n, n, nobs) innovation covariance
    a_pred: np.ndarray  # (nobs, m) predicted state a(t|t-1)
    p_pred: np.ndarray  # (m, m, nobs) predicted state covariance
    a_filt: np.ndarray  # (nobs, m) filtered state a(t|t)
    p_filt: np.ndarray  # (m, m, nobs) filtered state covariance
    log_l: np.ndarray  # (nobs,) per-observation log-likelihood contribution


def kalman_filter(
    ssm: StateSpaceModel, y: np.ndarray, a0: np.ndarray, p0: np.ndarray
) -> KalmanFilterResult:
    """Run the Kalman filter for the given state-space model, observations
    y, and initial state mean/covariance (a0, P0).

    Singular innovation covariances use the Gaussian density on their
    support, with numerical rank and pseudo-determinant. A fully deterministic
    observation matching its prediction has log mass zero. An observation
    outside the support raises ValueError because its conditional state is
    undefined. Indefinite innovation covariances are also rejected.

    Original: ects/Kalman_filtering.m
    """
    y = np.asarray(y, dtype=float)
    n, m = ssm.n, ssm.m
    nobs = ssm.nobs if ssm.nobs is not None else y.shape[0]

    if y.shape != (nobs, n):
        raise ValueError("kalman_filter: y has the wrong dimensions")

    if not ssm.time_varying:
        zt, dt, ht, tt, ct, rt, qt = ssm.z, ssm.d, ssm.h, ssm.t, ssm.c, ssm.r, ssm.q
        rqr = rt @ qt @ rt.T

    at, pt = np.asarray(a0, dtype=float).copy(), np.asarray(p0, dtype=float).copy()

    y_pred = np.zeros((nobs, n))
    v = np.zeros((nobs, n))
    f = np.zeros((n, n, nobs))
    a_pred = np.zeros((nobs, m))
    p_pred = np.zeros((m, m, nobs))
    a_filt = np.zeros((nobs, m))
    p_filt = np.zeros((m, m, nobs))
    log_l = np.zeros(nobs)

    for i in range(nobs):
        yt = y[i]

        if ssm.time_varying:
            zt, dt, ht = ssm.z[:, :, i], ssm.d[:, i], ssm.h[:, :, i]
            tt, ct, rt, qt = ssm.t[:, :, i], ssm.c[:, i], ssm.r[:, :, i], ssm.q[:, :, i]
            rqr = rt @ qt @ rt.T

        # prediction
        at1 = tt @ at + ct
        pt1 = tt @ pt @ tt.T + rqr

        # innovation
        yt1 = zt @ at1 + dt
        vt = yt - yt1

        # updating
        ft = zt @ pt1 @ zt.T + ht
        ft = (ft + ft.T) / 2
        eigenvalues, eigenvectors = np.linalg.eigh(ft)
        scale = np.max(np.abs(eigenvalues))
        tolerance = 100 * np.finfo(float).eps * n * scale
        if np.any(eigenvalues < -tolerance):
            raise ValueError("kalman_filter: innovation covariance must be positive semidefinite")
        positive = eigenvalues > tolerance
        basis = eigenvectors[:, positive]
        projected = basis.T @ vt
        outside = vt - basis @ projected
        support_tolerance = (
            100 * np.finfo(float).eps * (np.linalg.norm(yt) + np.linalg.norm(yt1) + np.sqrt(scale))
        )
        if np.linalg.norm(outside) > support_tolerance:
            raise ValueError(f"kalman_filter: observation {i} is outside the innovation support")
        inv_ft = (basis / eigenvalues[positive]) @ basis.T
        log_det = np.log(eigenvalues[positive]).sum()
        rank = int(positive.sum())

        a_mat = pt1 @ zt.T
        b_mat = a_mat @ inv_ft
        at = at1 + b_mat @ vt
        residual_loading = np.eye(m) - b_mat @ zt
        pt = residual_loading @ pt1 @ residual_loading.T + b_mat @ ht @ b_mat.T
        pt = (pt + pt.T) / 2

        y_pred[i] = yt1
        v[i] = vt
        f[:, :, i] = ft
        a_pred[i] = at1
        p_pred[:, :, i] = pt1
        a_filt[i] = at
        p_filt[:, :, i] = pt

        log_l[i] = -(rank / 2) * np.log(2 * np.pi) - 0.5 * log_det - 0.5 * vt @ inv_ft @ vt

    return KalmanFilterResult(
        y_pred=y_pred,
        v=v,
        f=f,
        a_pred=a_pred,
        p_pred=p_pred,
        a_filt=a_filt,
        p_filt=p_filt,
        log_l=log_l,
    )
