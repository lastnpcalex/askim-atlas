"""Coupling calibration, external bath fields and circadian-detrended dynamics.

Row-Receiver / Column-Driver convention: ``M[i, j]`` is causal pull FROM ``j`` INTO ``i``.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def build_quenched_couplings(A_VV, W_int=None, alpha_follow=1.0, alpha_int=0.6, gamma=0.5):
    """Quenched directed coupling J with beta_c = 1 calibration.

    ``J_ij`` = causal pull of driver ``j`` on receiver ``i``.
    """
    A = np.asarray(A_VV, dtype=np.float64)
    n = A.shape[0]
    if W_int is None:
        W = np.zeros_like(A)
    else:
        W = np.asarray(W_int, dtype=np.float64)

    J_tilde = alpha_follow * A + alpha_int * np.log1p(W)
    np.fill_diagonal(J_tilde, 0.0)

    d_in = J_tilde.sum(axis=1)
    J_hat = J_tilde / (np.maximum(d_in, 1.0)[:, None] ** gamma)

    if n == 0:
        z = np.zeros((0, 0))
        return {"J": z, "J_hat": z, "d_in": np.zeros(0), "rho": 0.0, "lam_sym": 0.0, "lam_ref": 1.0}

    J_sym = 0.5 * (J_hat + J_hat.T)
    lam_sym = float(np.linalg.eigvalsh(J_sym)[-1])
    rho = float(np.max(np.abs(np.linalg.eigvals(J_hat))))
    # Recurrent beta_c = 1 anchor: normalise by the spectral radius rho of the
    # directed matrix so strongly asymmetric graphs keep rho(J_quench) = 1.0
    # (dividing by a larger lam_sym would push rho below 1 and shift the
    # isolated-core bifurcation above the operating beta).  Pure feed-forward
    # DAGs (rho = 0) stay bounded through the 0.25 * lam_sym guard.
    lam_ref = max(rho, 0.25 * lam_sym, 1e-6)
    J_quench = J_hat / lam_ref
    return {
        "J": J_quench,
        "J_hat": J_hat,
        "d_in": d_in,
        "rho": rho,
        "lam_sym": lam_sym,
        "lam_ref": lam_ref,
    }


def compute_bath_fields(A_VV, A_VH, bath_is_shell, d_in, gamma=0.5):
    """External-bath local field h_bath, bath ratio and top bath hubs."""
    A_VV = np.asarray(A_VV, dtype=np.float64)
    A_VH = np.asarray(A_VH, dtype=np.float64)
    n_v = A_VV.shape[0]
    n_h = A_VH.shape[1] if A_VH.ndim == 2 else 0
    bath_is_shell = np.asarray(bath_is_shell, dtype=bool).reshape(-1)

    if n_h == 0:
        return {
            "h_bath": np.zeros(n_v, dtype=np.float64),
            "bath_ratio": np.zeros(n_v, dtype=np.float64),
            "bath_follow_counts": np.zeros(n_v, dtype=np.float64),
            "hub_order": np.zeros(0, dtype=int),
        }

    if bath_is_shell.size != n_h:
        tmp = np.zeros(n_h, dtype=bool)
        m = min(n_h, bath_is_shell.size)
        tmp[:m] = bath_is_shell[:m]
        bath_is_shell = tmp

    w_bath = np.where(bath_is_shell, 1.0, 0.5)
    denom = np.maximum(np.asarray(d_in, dtype=np.float64) + A_VH.sum(axis=1), 1.0) ** gamma
    h_raw = (A_VH @ w_bath) / denom
    if h_raw.size and np.any(h_raw > 0):
        scale = max(float(np.percentile(h_raw, 95)), 1e-6)
    else:
        scale = 1.0
    h_bath = 0.35 * (h_raw / scale)

    bath_follow_counts = A_VH.sum(axis=1)
    bath_ratio = bath_follow_counts / np.maximum(A_VV.sum(axis=1) + bath_follow_counts, 1.0)
    hub_order = np.argsort(-A_VH.sum(axis=0), kind="stable")
    return {
        "h_bath": h_bath,
        "bath_ratio": bath_ratio,
        "bath_follow_counts": bath_follow_counts,
        "hub_order": hub_order,
    }


def fit_dynamical_couplings_detrended(A_VV, W_int, S_v, J_quench=None,
                                       ridge=0.05, include_common_mode=True,
                                       top_k=60):
    """Graph-masked ridge regression with platform common-mode circadian detrending.

    Returns dict with J_dyn, J_dyn_raw, delta_J, circadian_lock and anomaly edge lists.
    """
    A = np.asarray(A_VV, dtype=np.float64)
    W = np.asarray(W_int, dtype=np.float64) if W_int is not None else np.zeros_like(A)
    S = np.asarray(S_v, dtype=np.float64)
    T, N = S.shape
    J_dyn_raw = np.zeros((N, N), dtype=np.float64)
    circadian_lock = np.zeros(N, dtype=np.float64)
    if T < 3 or N == 0:
        return {
            "J_dyn": J_dyn_raw, "J_dyn_raw": J_dyn_raw,
            "delta_J": None if J_quench is None else -np.asarray(J_quench, dtype=np.float64),
            "circadian_lock": circadian_lock,
            "ghost_mutual_edges": [], "live_driver_edges": [],
        }

    c_wave = S.mean(axis=1)
    penalty = ridge * (T - 1)

    for i in range(N):
        nbrs = np.where((A[i] > 0) | (W[i] > 0))[0]
        nbrs = nbrs[nbrs != i]
        k = nbrs.size
        if k == 0:
            continue
        if include_common_mode:
            X = np.column_stack([S[:-1, nbrs], c_wave[1:], np.ones(T - 1)])
            P = np.diag([penalty] * (k + 1) + [0.0])
        else:
            X = np.column_stack([S[:-1, nbrs], np.ones(T - 1)])
            P = np.diag([penalty] * k + [0.0])
        y = S[1:, i]
        try:
            w = np.linalg.solve(X.T @ X + P, X.T @ y)
        except np.linalg.LinAlgError:  # pragma: no cover - defensive
            w = np.linalg.lstsq(X.T @ X + P, X.T @ y, rcond=None)[0]
        m_bar = float(np.mean(y))
        denom = max(1.0 - m_bar * m_bar, 0.05)
        J_dyn_raw[i, nbrs] = w[:k] / denom
        if include_common_mode:
            circadian_lock[i] = float(w[k])

    rho = float(np.max(np.abs(np.linalg.eigvals(J_dyn_raw)))) if N > 0 else 0.0
    if rho > 0:
        J_dyn = J_dyn_raw / max(rho, 1e-6)
    else:
        J_dyn = J_dyn_raw.copy()

    delta_J = None
    ghost, live = [], []
    if J_quench is not None:
        Jq = np.asarray(J_quench, dtype=np.float64)
        delta_J = J_dyn - Jq

        # Ghost mutuals: mutual follow pairs (A[i,j]>0 and A[j,i]>0) with most negative delta_J[i,j]
        mutual = (A > 0) & (A.T > 0)
        np.fill_diagonal(mutual, False)
        cand = np.argwhere(mutual)
        if cand.size:
            vals = delta_J[cand[:, 0], cand[:, 1]]
            order = np.argsort(vals)
            for idx in order[:top_k]:
                i, j = int(cand[idx, 0]), int(cand[idx, 1])
                ghost.append({"i": i, "j": j, "delta": float(delta_J[i, j])})

        # Live drivers: ordered pairs (i, j) with largest positive delta_J[i, j]
        flat = delta_J.copy()
        np.fill_diagonal(flat, -np.inf)
        order = np.argsort(flat, axis=None)[::-1][:top_k]
        for idx in order:
            i, j = np.unravel_index(int(idx), flat.shape)
            if delta_J[i, j] > 0:
                live.append({"i": int(i), "j": int(j), "delta": float(delta_J[i, j])})

    return {
        "J_dyn": J_dyn,
        "J_dyn_raw": J_dyn_raw,
        "delta_J": delta_J,
        "circadian_lock": circadian_lock,
        "ghost_mutual_edges": ghost,
        "live_driver_edges": live,
    }
