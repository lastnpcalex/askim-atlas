"""Mean-field physics engine for ``askim-atlas``.

Everything in this module obeys the **Row-Receiver / Column-Driver** convention:
``J[i, j]`` is causal pull FROM driver ``j`` INTO receiver ``i``.

Main pieces
-----------
* ``gaussian_tanh_moments``        -- 31-point Gauss-Hermite moments (m, a, c).
* ``solve_gaussian_mft``           -- exact Gaussian mean-field fixed point.
* ``compute_susceptibility_resolvent`` -- Stein-lemma (I - T)^{-1} susceptibility.
* ``classify_roles``               -- 4-role taxonomy from the |g| vs sqrt(Delta) plane.
* ``housekeeping_entropy``          -- non-equilibrium entropy-production proxy.
* ``bessel_ratio_vmf``             -- I_{D/2}(k)/I_{D/2-1}(k) backward continued fraction.
* ``anneal_superparamagnetic``     -- deterministic S^{D-1} beta-annealing.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12
RESOLVENT_MAX_RHO = 0.98

# ---------------------------------------------------------------------------
# 31-point Gauss-Hermite quadrature for E_z[f(mu + sigma z)], z ~ N(0, 1)
# ---------------------------------------------------------------------------
_GH_T, _GH_W = np.polynomial.hermite.hermgauss(31)
GH_Z = np.sqrt(2.0) * _GH_T
GH_W = _GH_W / np.sqrt(np.pi)

ROLE_NAMES = [
    "Frozen Core",
    "Critical Amplifier",
    "Frustrated Broker",
    "Paramagnetic Independent",
]

DOMAIN_BETAS = np.round(np.linspace(0.10, 2.50, 25), 3)


# ---------------------------------------------------------------------------
# Gaussian MFT moments
# ---------------------------------------------------------------------------
def gaussian_tanh_moments(mu, var):
    """Return (m, a, c) = (E[tanh X], E[sech^2 X], E[tanh X sech^2 X]) for X ~ N(mu, var)."""
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    sigma = np.sqrt(np.maximum(var, 0.0))
    x = mu[:, None] + sigma[:, None] * GH_Z[None, :]
    th = np.tanh(x)
    sech2 = 1.0 - th * th
    m = (th * GH_W).sum(axis=-1)
    a = (sech2 * GH_W).sum(axis=-1)
    c = (th * sech2 * GH_W).sum(axis=-1)
    return m, a, c


def _symmetry_breaking_seed(J):
    """Top eigenvector of 0.5 * (J + J.T), oriented and inf-norm normalised."""
    n = J.shape[0]
    M = 0.5 * (J + J.T)
    if n < 2 or not np.any(M != 0.0):
        return np.zeros(n, dtype=np.float64)
    try:
        _vals, vecs = np.linalg.eigh(M)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return np.zeros(n, dtype=np.float64)
    v1 = np.array(vecs[:, -1], dtype=np.float64)
    if v1.sum() < 0:
        v1 = -v1
    mx = float(np.max(np.abs(v1)))
    if mx > 0:
        v1 = v1 / mx
    return v1


def solve_gaussian_mft(J, h, beta, max_iter=200, mix=0.5, tol=1e-7):
    """Solve the exact Gaussian mean-field self-consistency equation.

    m_i = E_z[tanh(beta * (h_i + (J m)_i) + beta * sqrt(Delta_i(m)) * z)]

    Returns a dict with ``m``, ``a``, ``c``, ``converged``, ``iters``, ``error``.
    """
    J = np.asarray(J, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    n = h.size
    if n == 0:
        return {"m": np.zeros(0), "a": np.zeros(0), "c": np.zeros(0),
                "converged": True, "iters": 0, "error": 0.0}

    h_eff = np.array(h, dtype=np.float64, copy=True)
    if float(np.max(np.abs(h_eff))) < 1e-6:
        h_eff = h_eff + 1e-3 * _symmetry_breaking_seed(J)

    m = np.zeros(n, dtype=np.float64)
    a = np.ones(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    err = np.inf
    iters = 0
    converged = False
    for it in range(int(max_iter)):
        g = J @ m
        delta = (J * J) @ np.maximum(1.0 - m * m, 0.0)
        m_hat, a, c = gaussian_tanh_moments(beta * (h_eff + g), (beta * beta) * delta)
        m_next = (1.0 - mix) * m + mix * m_hat
        err = float(np.max(np.abs(m_next - m)))
        m = m_next
        iters = it + 1
        if err < tol:
            converged = True
            break

    # refresh moments at the returned magnetisation
    g = J @ m
    delta = (J * J) @ np.maximum(1.0 - m * m, 0.0)
    m_hat, a, c = gaussian_tanh_moments(beta * (h_eff + g), (beta * beta) * delta)
    err = float(np.max(np.abs(m_hat - m)))
    return {"m": m, "a": a, "c": c, "converged": converged, "iters": iters, "error": err}


# ---------------------------------------------------------------------------
# Exact Stein-lemma linear response
# ---------------------------------------------------------------------------
def compute_susceptibility_resolvent(J, m, a, c, beta):
    """Exact Gaussian-MFT susceptibility resolvent chi_mf = (I - T)^{-1} diag(beta a).

    T_ij = beta a_i J_ij + 2 beta^2 c_i J_ij^2 m_j   (Stein-lemma Onsager term).
    """
    J = np.asarray(J, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    beta = float(beta)
    n = m.size
    if n == 0:
        z = np.zeros((0, 0))
        return {"chi_mf": z, "T": z, "T_reg": z, "rho_T": 0.0, "bifurcation_flag": False,
                "bare_chi": np.zeros(0), "echo_return": np.zeros(0), "echo_ratio": np.zeros(0),
                "reach_out": np.zeros(0), "receptivity_in": np.zeros(0)}

    T = (beta * a)[:, None] * J + (2.0 * beta * beta * c)[:, None] * (J * J) * m[None, :]
    rho_T = float(np.max(np.abs(np.linalg.eigvals(T)))) if n > 0 else 0.0
    if rho_T >= RESOLVENT_MAX_RHO and rho_T > 0:
        T_reg = (RESOLVENT_MAX_RHO / rho_T) * T
        bifurcation_flag = True
    else:
        T_reg = T
        bifurcation_flag = False

    bare_chi = beta * a
    chi_mf = np.linalg.solve(np.eye(n) - T_reg, np.diag(bare_chi))
    diag = np.diag(chi_mf)
    echo_return = diag - bare_chi
    echo_ratio = diag / np.maximum(bare_chi, 1e-12)
    abs_chi = np.abs(chi_mf)
    reach_out = np.sum(abs_chi, axis=0) - np.abs(diag)
    receptivity_in = np.sum(abs_chi, axis=1) - np.abs(diag)
    return {
        "chi_mf": chi_mf,
        "T": T,
        "T_reg": T_reg,
        "rho_T": rho_T,
        "bifurcation_flag": bifurcation_flag,
        "bare_chi": bare_chi,
        "echo_return": echo_return,
        "echo_ratio": echo_ratio,
        "reach_out": reach_out,
        "receptivity_in": receptivity_in,
    }


# ---------------------------------------------------------------------------
# Local-field / frustration plane, roles, open bath, entropy production
# ---------------------------------------------------------------------------
def frustration_index(g_pull, volatility):
    g_pull = np.asarray(g_pull, dtype=np.float64)
    volatility = np.asarray(volatility, dtype=np.float64)
    return volatility / (np.abs(g_pull) + volatility + 1e-6)


def classify_roles(g_pull, volatility, a_open, reach_out, frustration=None):
    """4-role taxonomy (0=Frozen Core, 1=Critical Amplifier, 2=Frustrated Broker, 3=Independent)."""
    g_pull = np.asarray(g_pull, dtype=np.float64)
    volatility = np.asarray(volatility, dtype=np.float64)
    a_open = np.asarray(a_open, dtype=np.float64)
    reach_out = np.asarray(reach_out, dtype=np.float64)
    n = g_pull.size
    if frustration is None:
        frustration = frustration_index(g_pull, volatility)
    frustration = np.asarray(frustration, dtype=np.float64)
    if n == 0:
        return np.zeros(0, dtype=int)
    med_vol = float(np.median(volatility))
    med_g = float(np.median(np.abs(g_pull)))
    med_a = float(np.median(a_open))
    med_reach = float(np.median(reach_out))
    roles = np.full(n, 3, dtype=int)
    for i in range(n):
        if frustration[i] >= 0.60 and volatility[i] >= med_vol:
            roles[i] = 2
        elif abs(g_pull[i]) >= med_g and a_open[i] < med_a:
            roles[i] = 0
        elif a_open[i] >= med_a and reach_out[i] >= med_reach:
            roles[i] = 1
        else:
            roles[i] = 3
    return roles


def housekeeping_entropy(J, m, a, c, beta):
    """Mean-field housekeeping entropy production proxy (per node / total)."""
    J = np.asarray(J, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    beta = float(beta)
    T = (beta * a)[:, None] * J + (2.0 * beta * beta * c)[:, None] * (J * J) * m[None, :]
    D1 = T @ np.diag(1.0 - m * m)
    J_anti = 0.5 * (J - J.T)
    D_anti = 0.5 * (D1 - D1.T)
    edge_ep = 2.0 * beta * J_anti * D_anti
    sigma_node = edge_ep.sum(axis=1)
    return {
        "edge_ep": edge_ep,
        "sigma_hk_node": sigma_node,
        "sigma_hk_total": float(edge_ep.sum()),
        "D1": D1,
    }


def endogenous_coherence_ratio(J, h_bath, beta, m_open=None, **solver_kwargs):
    """||m_isolated|| / ||m_open||: how much coherence survives without the bath."""
    J = np.asarray(J, dtype=np.float64)
    h_bath = np.asarray(h_bath, dtype=np.float64)
    if m_open is None:
        m_open = solve_gaussian_mft(J, h_bath, beta, **solver_kwargs)["m"]
    m_iso = solve_gaussian_mft(J, np.zeros_like(h_bath), beta, **solver_kwargs)["m"]
    return float(np.linalg.norm(m_iso) / max(np.linalg.norm(m_open), 1e-6)), m_iso


# ---------------------------------------------------------------------------
# von Mises-Fisher (S^{D-1}) superparamagnetic annealing
# ---------------------------------------------------------------------------
def bessel_ratio_vmf(kappa, dim=16, depth=28):
    """I_{D/2}(kappa) / I_{D/2-1}(kappa) via Gauss's backward continued fraction."""
    kappa = float(kappa)
    if kappa <= 0.0:
        return 0.0
    nu = 0.5 * float(dim)
    r = 0.0
    for k in range(int(depth), -1, -1):
        r = kappa / (2.0 * (nu + k) + kappa * r)
    return float(r)


def vmf_response(kappa, dim=16):
    """Vectorised A_D(kappa) = I_{D/2}(kappa) / I_{D/2-1}(kappa)."""
    kappa = np.asarray(kappa, dtype=np.float64)
    out = np.zeros_like(kappa)
    flat = kappa.ravel()
    res = out.ravel()
    for i in range(flat.size):
        k = float(flat[i])
        if k > 0.0:
            res[i] = bessel_ratio_vmf(k, dim=dim)
    return out


def _laplacian_seeds(S, n_components):
    """Leading nontrivial eigenvectors of the symmetric normalised Laplacian."""
    n = S.shape[0]
    if n <= 1 or n_components <= 0:
        return np.zeros((n, 0))
    d = S.sum(axis=1)
    inv_sqrt = np.where(d > 1e-12, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    L = np.eye(n) - (inv_sqrt[:, None] * S) * inv_sqrt[None, :]
    try:
        _vals, vecs = np.linalg.eigh(L)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return np.zeros((n, 0))
    k = min(n - 1, n_components)
    if k <= 0:
        return np.zeros((n, 0))
    return vecs[:, 1:1 + k]


def _fnv1a(text):
    h = 2166136261
    for ch in text.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def hashed_3gram_tfidf(texts, buckets=256):
    """Deterministic hashed 3-gram TF-IDF matrix (n_docs x buckets)."""
    n = len(texts)
    counts = np.zeros((n, buckets), dtype=np.float64)
    for i, text in enumerate(texts):
        s = " " + " ".join(str(text).lower().split()) + " "
        if len(s) < 3:
            continue
        for j in range(len(s) - 2):
            counts[i, _fnv1a(s[j:j + 3]) % buckets] += 1.0
    df = (counts > 0).sum(axis=0).astype(np.float64)
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    return tf * idf


def build_annealing_seeds(A_VV, W_int=None, actor_texts=None, dim=16):
    """Deterministic unit seeds U (N, dim) for superparamagnetic beta-annealing."""
    A = np.asarray(A_VV, dtype=np.float64)
    n = A.shape[0]
    U = np.zeros((n, dim), dtype=np.float64)
    if n == 0:
        return U

    S = 0.5 * (A + A.T)
    if W_int is not None:
        W = np.asarray(W_int, dtype=np.float64)
        S = S + 0.5 * np.log1p(W + W.T)
    np.fill_diagonal(S, 0.0)

    n_text = 0
    if actor_texts is not None and any(str(t).strip() for t in actor_texts):
        n_text = min(4, max(1, dim // 4))

    lap = _laplacian_seeds(S, dim - n_text)
    U[:, :lap.shape[1]] = lap

    if n_text:
        tfidf = hashed_3gram_tfidf(actor_texts, buckets=256)
        if np.any(tfidf):
            try:
                U_txt, s_txt, _vt = np.linalg.svd(tfidf, full_matrices=False)
                k = min(n_text, U_txt.shape[1])
                U[:, dim - k:] = U_txt[:, :k] * s_txt[:k][None, :]
            except np.linalg.LinAlgError:  # pragma: no cover - defensive
                pass

    norms = np.linalg.norm(U, axis=1)
    zero = norms <= 1e-12
    if np.any(zero):
        # deterministic fallback direction for isolated / empty rows
        for i in np.where(zero)[0]:
            vec = np.zeros(dim)
            vec[_fnv1a(f"seed-{i}") % dim] = 1.0
            U[i] = vec
        norms = np.linalg.norm(U, axis=1)
    U = U / np.maximum(norms, 1e-12)[:, None]
    return U


def _components_from_adjacency(adj):
    n = adj.shape[0]
    seen = np.zeros(n, dtype=bool)
    comps = []
    for start in range(n):
        if seen[start] or not np.any(adj[start]):
            continue
        stack = [start]
        seen[start] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.where(adj[u] & ~seen)[0]:
                seen[v] = True
                stack.append(int(v))
        comps.append(sorted(comp))
    return comps


def extract_domains(M, q, J, q_min=0.22, cos_thresh=0.82):
    """Superparamagnetic domains at one beta.

    Nodes with q < q_min -> -1 (paramagnetic gas). Active nodes are connected
    when (|J_ij| + |J_ji| > 0) and cosine similarity >= cos_thresh.
    Components of size >= 2 get ids 0, 1, ... ordered by descending size.
    """
    M = np.asarray(M, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)
    n = q.size
    labels = -np.ones(n, dtype=int)
    if n == 0:
        return labels
    active = q >= q_min
    if not np.any(active):
        return labels
    A = (np.abs(J) + np.abs(J.T)) > 0.0
    denom = np.maximum(q[:, None] * q[None, :], 1e-12)
    cos = (M @ M.T) / denom
    conn = A & (cos >= cos_thresh) & active[:, None] & active[None, :]
    np.fill_diagonal(conn, False)
    comps = _components_from_adjacency(conn)
    comps = [c for c in comps if len(c) >= 2]
    comps.sort(key=lambda c: (-len(c), c[0]))
    for cid, comp in enumerate(comps):
        for i in comp:
            labels[i] = cid
    return labels


def count_domains(labels):
    labels = np.asarray(labels)
    return int(len({int(x) for x in labels[labels >= 0]}))


def anneal_superparamagnetic(J, U, h_bath=None, betas=None, dim=16, mix=0.6,
                             n_steps=60, q_min=0.22, cos_thresh=0.82,
                             pin_strength=0.03):
    """Deterministic S^{D-1} superparamagnetic beta-annealing.

    On the unit sphere S^{D-1} the small-kappa vMF response is A_D(k) ~ k / D,
    so the coupling enters the vMF field with the spherical factor D:

        Theta_i = beta_m * (H_pin_i + H_bath_i + D (J M)_i),
        M_i     = A_D(|Theta_i|) Theta_hat_i

    With J normalised to rho(J) = 1 (``couplings.build_quenched_couplings``)
    this places the nucleation transition at beta ~ 1.  Also returns the
    state trajectory ``magnetization_by_beta`` (one (N, dim) array per beta).
    """
    J = np.asarray(J, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    n = J.shape[0]
    if betas is None:
        betas = DOMAIN_BETAS.copy()
    betas = np.asarray(betas, dtype=np.float64)

    H_pin = pin_strength * U
    if h_bath is None:
        h_bath = np.zeros(n, dtype=np.float64)
    h_bath = np.asarray(h_bath, dtype=np.float64)
    if np.any(h_bath != 0.0):
        u_bath = (h_bath[:, None] * U).sum(axis=0)
        nrm = float(np.linalg.norm(u_bath))
        if nrm > 0:
            u_bath = u_bath / nrm
        H_bath = h_bath[:, None] * u_bath[None, :]
    else:
        H_bath = np.zeros_like(H_pin)

    M = np.zeros((n, dim), dtype=np.float64)
    order_Q = []
    q_by_beta = []
    domains_by_beta = []
    magnetization_by_beta = []
    for beta in betas:
        for _ in range(int(n_steps)):
            theta = beta * (H_pin + H_bath + float(dim) * (J @ M))
            kappa = np.linalg.norm(theta, axis=1)
            amp = np.where(kappa > 0.0, vmf_response(kappa, dim) / np.maximum(kappa, 1e-300), 0.0)
            m_hat = theta * amp[:, None]
            M = (1.0 - mix) * M + mix * m_hat
        q = np.linalg.norm(M, axis=1)
        q = np.minimum(q, 1.0)
        order_Q.append(float(np.mean(q * q)))
        q_by_beta.append(q.copy())
        magnetization_by_beta.append(M.copy())
        domains_by_beta.append(extract_domains(M, q, J, q_min=q_min, cos_thresh=cos_thresh))

    order_Q = np.asarray(order_Q, dtype=np.float64)
    chi_coll = np.gradient(order_Q, betas) if betas.size > 1 else np.zeros_like(order_Q)
    critical_betas = []
    for i in range(1, betas.size - 1):
        if chi_coll[i] > chi_coll[i - 1] and chi_coll[i] >= chi_coll[i + 1] and chi_coll[i] > 0:
            critical_betas.append(float(betas[i]))

    return {
        "betas": betas,
        "order_Q": order_Q,
        "chi_coll": chi_coll,
        "critical_betas": critical_betas,
        "domains_by_beta": domains_by_beta,
        "q_by_beta": np.asarray(q_by_beta),
        "magnetization_by_beta": magnetization_by_beta,
        "final_magnetization": M,
        "final_q": np.linalg.norm(M, axis=1),
    }


def vector_frustration(J, M):
    """Vector-spin multi-scene frustration from a vMF magnetization state M (N, D).

    With ``q_j = ||M_j||_2``, actual vector pull ``G_i = (J M)_i`` and the
    aligned pull ``Gmax_i = (J q)_i`` (what the pull would be if every
    neighbour pointed the same way):

        sigma_vec_i = sqrt( sum_j J_ij^2 (1 - q_j^2)
                            + max(Gmax_i^2 - ||G_i||_2^2, 0) )
        Phi_i       = sigma_vec_i / (||G_i||_2 + sigma_vec_i + 1e-6)

    The first variance term is thermal fluctuation; the second is directional
    (multi-scene) cancellation, which appears even for purely ferromagnetic
    ``J_ij >= 0`` graphs once distinct scenes magnetise along orthogonal
    directions on S^{D-1} (D = 16).
    """
    J = np.asarray(J, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    q2 = np.sum(M * M, axis=1)
    q = np.sqrt(np.maximum(q2, 0.0))
    g_vec = J @ M
    g_pull = np.linalg.norm(g_vec, axis=1)
    g_aligned = J @ q
    sigma_vec = np.sqrt(np.maximum(
        (J * J) @ np.maximum(1.0 - q2, 0.0)
        + np.maximum(g_aligned ** 2 - g_pull ** 2, 0.0), 0.0))
    frustration = sigma_vec / (g_pull + sigma_vec + 1e-6)
    return {
        "q": q,
        "g_pull": g_pull,
        "g_aligned": g_aligned,
        "volatility": sigma_vec,
        "frustration": frustration,
    }


def frustration_from_vector_magnetization(J, M):
    """Tuple form of :func:`vector_frustration`: (frustration, g_pull, sigma_vec)."""
    vf = vector_frustration(J, M)
    return vf["frustration"], vf["g_pull"], vf["volatility"]
