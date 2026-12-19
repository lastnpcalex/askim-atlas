"""Directed spectral geometry: weighted Helmholtz-Hodge, U(1) Magnetic Laplacian, Mutual-PCA."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _connected_components(W):
    """Connected components of the symmetric support graph W > 0."""
    n = W.shape[0]
    adj = (W > 0)
    seen = np.zeros(n, dtype=bool)
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        stack = [s]
        seen[s] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.where(adj[u] & ~seen)[0]:
                seen[v] = True
                stack.append(int(v))
        comps.append(np.array(sorted(comp), dtype=int))
    return comps


def helmholtz_hodge_coords(J):
    """Magnitude-weighted Helmholtz-Hodge decomposition of the antisymmetric flow.

    W_ij = 0.5 (|J_ij| + |J_ji|), Y_ij = (J_ij - J_ji) / (|J_ij| + |J_ji| + eps).
    Solves L_W phi = b with b_k = sum_j W_kj Y_jk (positive for net drivers).
    """
    J = np.asarray(J, dtype=np.float64)
    n = J.shape[0]
    if n == 0:
        z = np.zeros((0, 0))
        return {"phi": np.zeros(0), "W": z, "Y": z, "Y_grad": z, "Y_cyc": z,
                "curl_energy": np.zeros(0), "cyclic_ratio": 0.0}

    W = 0.5 * (np.abs(J) + np.abs(J.T))
    np.fill_diagonal(W, 0.0)
    Y = (J - J.T) / (np.abs(J) + np.abs(J.T) + EPS)
    np.fill_diagonal(Y, 0.0)

    L_W = np.diag(W.sum(axis=1)) - W
    b = np.sum(W * Y.T, axis=1)
    phi = np.linalg.pinv(L_W, rcond=1e-10) @ b

    # zero-mean phi within every connected component of W > 0
    for comp in _connected_components(W):
        if comp.size:
            phi[comp] = phi[comp] - phi[comp].mean()

    Y_grad = phi[None, :] - phi[:, None]
    Y_cyc = np.where(W > 0, Y - Y_grad, 0.0)
    curl_energy = np.sqrt(np.sum(W * (Y_cyc ** 2), axis=1))
    denom = max(float(np.sum(W * (Y ** 2))), 1e-12)
    cyclic_ratio = float(np.sqrt(float(np.sum(W * (Y_cyc ** 2))) / denom))
    return {
        "phi": phi,
        "W": W,
        "Y": Y,
        "Y_grad": Y_grad,
        "Y_cyc": Y_cyc,
        "curl_energy": curl_energy,
        "cyclic_ratio": cyclic_ratio,
    }


def magnetic_laplacian_coords(J, q=0.15):
    """U(1) gauge-covariant Hermitian Magnetic Laplacian eigenmode coordinates."""
    J = np.asarray(J, dtype=np.float64)
    n = J.shape[0]
    if n == 0:
        return {"psi_re": np.zeros(0), "psi_im": np.zeros(0), "phase": np.zeros(0),
                "evals": np.zeros(0)}
    W = 0.5 * (np.abs(J) + np.abs(J.T))
    np.fill_diagonal(W, 0.0)
    Y = (J - J.T) / (np.abs(J) + np.abs(J.T) + EPS)
    theta = 2.0 * np.pi * q * Y
    deg = W.sum(axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_q = np.eye(n, dtype=np.complex128) - (
        inv_sqrt_d[:, None] * (W * np.exp(1j * theta))) * inv_sqrt_d[None, :]
    # Hermitise against round-off
    L_q = 0.5 * (L_q + L_q.conj().T)
    evals, evecs = np.linalg.eigh(L_q)
    if n > 1:
        psi1 = evecs[:, 1].copy()
    else:
        psi1 = evecs[:, 0].copy()
    phase_shift = np.exp(-1j * np.angle(psi1.sum() + 1e-12))
    psi1 = psi1 * phase_shift
    return {
        "psi_re": psi1.real,
        "psi_im": psi1.imag,
        "phase": np.angle(psi1),
        "evals": evals.real,
    }


def mutual_pca_baseline(A_VV):
    """Conventional mutual-follow PCA baseline (rank-2, column-centred SVD)."""
    A = np.asarray(A_VV, dtype=np.float64)
    n = A.shape[0]
    if n == 0:
        return np.zeros((0, 2))
    A_mut = ((A > 0) & (A.T > 0)).astype(np.float64)
    centred = A_mut - A_mut.mean(axis=0, keepdims=True)
    try:
        U, S, _Vt = np.linalg.svd(centred, full_matrices=False)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return np.zeros((n, 2))
    k = min(2, U.shape[1])
    xy = np.zeros((n, 2), dtype=np.float64)
    xy[:, :k] = U[:, :k] * S[:k][None, :]
    return xy
