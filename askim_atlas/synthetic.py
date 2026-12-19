"""Deterministic synthetic benchmarks for ``askim-atlas``.

All graphs follow the Row-Receiver / Column-Driver convention:
``A[i, j] = 1`` means ``i`` follows ``j`` (``i`` reads ``j``'s feed).
"""

from __future__ import annotations

import numpy as np

_TID_ALPHABET = np.array(list("234567abcdefghijklmnopqrstuvwxyz"))


def _rand_dids(rng, n, prefix="did:plc:"):
    out = []
    seen = set()
    while len(out) < n:
        body = "".join(str(c) for c in rng.choice(_TID_ALPHABET, size=24))
        did = prefix + body
        if did not in seen:
            seen.add(did)
            out.append(did)
    return out


# ---------------------------------------------------------------------------
# Tiny toy graphs (used by the invariant tests)
# ---------------------------------------------------------------------------
def build_two_node_follower():
    """Node 0 follows node 1; node 1 follows nobody."""
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    return {"A_VV": A, "W_int": np.zeros((2, 2))}


def build_four_node_dag():
    """Directed 4-node chain 0 <- 1 <- 2 <- 3 (A[i, i+1] = 1)."""
    A = np.zeros((4, 4))
    for i in range(3):
        A[i, i + 1] = 1.0
    return {"A_VV": A, "W_int": np.zeros((4, 4))}


def build_four_node_clique():
    """4-node fully mutual clique."""
    A = np.ones((4, 4)) - np.eye(4)
    return {"A_VV": A, "W_int": np.zeros((4, 4))}


def build_three_cycle():
    """Directed 3-cycle 0 -> 1 -> 2 -> 0 (A[i, i+1 mod 3] = 1)."""
    A = np.zeros((3, 3))
    A[0, 1] = A[1, 2] = A[2, 0] = 1.0
    return {"A_VV": A, "W_int": np.zeros((3, 3))}


# ---------------------------------------------------------------------------
# 3-clique + 4-bridge superparamagnetic benchmark
# ---------------------------------------------------------------------------
def build_clique_bridge_benchmark(n_cliques=3, clique_size=8, n_bridges=4,
                                   w_in=1.0, w_bridge=0.08):
    """Planted 3-clique + 4-bridge benchmark for vMF superparamagnetic annealing.

    Three disjoint cliques (uniform internal coupling ``w_in``) plus ``n_bridges``
    bridge nodes that connect to two or more cliques with coupling ``w_bridge``.
    Returns the symmetric coupling ``J`` normalised to ``lambda_max(J) = 1``
    (the same beta_c = 1 convention as ``couplings.build_quenched_couplings``;
    ``mft.anneal_superparamagnetic`` supplies the spherical factor D = 16
    internally), the binary adjacency ``A_VV`` and the clique / bridge lists.
    """
    n_clq = n_cliques * clique_size
    n = n_clq + n_bridges
    J = np.zeros((n, n), dtype=np.float64)
    cliques = []
    for c in range(n_cliques):
        idx = list(range(c * clique_size, (c + 1) * clique_size))
        cliques.append(idx)
        for i in idx:
            for j in idx:
                if i != j:
                    J[i, j] = w_in

    bridges = list(range(n_clq, n))
    # deterministic bridge wiring: bridge b connects to cliques (b, (b+1)%3) and
    # the final bridge connects to all three cliques.
    wiring = []
    for b_idx, b in enumerate(bridges):
        if b_idx == n_bridges - 1:
            targets = list(range(n_cliques))
        else:
            targets = [b_idx % n_cliques, (b_idx + 1) % n_cliques]
        wiring.append(targets)
        for c in targets:
            for j in cliques[c]:
                J[b, j] = w_bridge
                J[j, b] = w_bridge

    A = (J > 0).astype(np.float64)
    np.fill_diagonal(A, 0.0)

    # Normalise the symmetric coupling to lambda_max(J) = 1: the beta_c = 1
    # convention shared with couplings.build_quenched_couplings.  The S^{D-1}
    # small-kappa factor (A_D(k) ~ k / D) lives inside
    # mft.anneal_superparamagnetic, which multiplies the coupling term by dim.
    J_raw = J.copy()
    lam_max = float(np.linalg.eigvalsh(J)[-1]) if n > 1 else 0.0
    scale = 1.0 / lam_max if lam_max > 1e-12 else 1.0
    J = J_raw * scale

    return {
        "J": J,
        "J_raw": J_raw,
        "lam_max": lam_max,
        "scale": scale,
        "A_VV": A,
        "W_int": np.zeros_like(J),
        "cliques": cliques,
        "bridges": bridges,
        "wiring": wiring,
        "w_in": w_in,
        "w_bridge": w_bridge,
    }


# ---------------------------------------------------------------------------
# Uncoupled circadian spins (spurious synchrony test)
# ---------------------------------------------------------------------------
def build_uncoupled_circadian_spins(n=20, T=500, seed=0, amplitude=1.2, period=48.0):
    """20 uncoupled spins driven only by a shared sinusoidal field h0(t).

    The candidate-neighbour graph is a directed ring: node i's only structural
    neighbour is (i + 1) mod n.  There is no actual spin-spin coupling in the
    data-generating process.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64)
    h0 = amplitude * np.sin(2.0 * np.pi * t / period)
    p_plus = 0.5 * (1.0 + np.tanh(h0))
    u = rng.random((T, n))
    S = np.where(u < p_plus[:, None], 1.0, -1.0)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i + 1) % n] = 1.0
    return {"S_v": S, "A_VV": A, "W_int": np.zeros((n, n)), "h0": h0}


# ---------------------------------------------------------------------------
# Full offline simcluster + simfriends + outer-bath benchmark
# ---------------------------------------------------------------------------
def build_simcluster_poc_synthetic(n_vis=229, n_shell=308, n_outer=600,
                                    hours=168, seed=20261218):
    """Offline planted benchmark: 229 visible core + 308 shell + 600 outer bath."""
    rng = np.random.default_rng(seed)
    n_v = int(n_vis)
    n_h = int(n_shell) + int(n_outer)

    # --- community structure (5 latent sub-scenes) ------------------------
    n_comm = 5
    sizes = [n_v // n_comm + (1 if i < n_v % n_comm else 0) for i in range(n_comm)]
    node_comm = np.repeat(np.arange(n_comm), sizes)
    rng.shuffle(node_comm)

    # broadcast hubs: a few heavily-followed insiders per community
    hubs = set()
    for c in range(n_comm):
        members = np.where(node_comm == c)[0]
        if members.size:
            hubs.update(int(x) for x in rng.choice(members, size=min(4, members.size), replace=False))

    # --- directed follow graph A_VV ---------------------------------------
    u = rng.random((n_v, n_v))
    same = node_comm[:, None] == node_comm[None, :]
    p = np.where(same, 0.30, 0.02)
    hub_mask = np.zeros(n_v, dtype=bool)
    hub_mask[list(hubs)] = True
    p[:, hub_mask] = np.minimum(0.92, p[:, hub_mask] + 0.45)
    A_VV = (u < p).astype(np.float64)
    np.fill_diagonal(A_VV, 0.0)

    # --- interaction counts W_int -----------------------------------------
    W_int = np.zeros((n_v, n_v), dtype=np.float64)
    lam = np.where(same, 1.1, 0.12)
    W_int = rng.poisson(lam).astype(np.float64) * A_VV
    np.fill_diagonal(W_int, 0.0)
    # cyclic sub-communities: 6-node directed rings with strong recurring interactions
    np.fill_diagonal(W_int, 0.0)
    for c in range(n_comm):
        members = np.where(node_comm == c)[0]
        if members.size >= 6:
            cyc = rng.choice(members, size=6, replace=False)
            for k in range(6):
                a, b = int(cyc[k]), int(cyc[(k + 1) % 6])
                W_int[a, b] = max(W_int[a, b], 0.0) + 3.0

    # --- external bath ------------------------------------------------------
    pop = rng.lognormal(0.0, 0.9, size=n_h)
    pop = pop / max(pop.mean(), 1e-9)
    p_bath = np.empty(n_h, dtype=np.float64)
    p_bath[:n_shell] = np.clip(0.09 * pop[:n_shell], 0.0, 0.95)
    p_bath[n_shell:] = np.clip(0.025 * pop[n_shell:], 0.0, 0.9)

    # community-specific favourite shell accounts (induce shared forcing)
    pref = {}
    for c in range(n_comm):
        if n_shell >= 4:
            pref[c] = rng.choice(n_shell, size=4, replace=False)
            p_bath[pref[c]] = np.minimum(0.95, p_bath[pref[c]] + 0.35)

    A_VH = (rng.random((n_v, n_h)) < p_bath[None, :]).astype(np.float64)
    bath_is_shell = np.zeros(n_h, dtype=bool)
    bath_is_shell[:n_shell] = True

    # --- activity time series S_v in {-1, +1} ------------------------------
    T = int(hours)
    t = np.arange(T, dtype=np.float64)
    circadian = np.sin(2.0 * np.pi * t / 24.0)
    comm_field = np.zeros((T, n_comm))
    for c in range(n_comm):
        phase = rng.uniform(0.0, 24.0)
        period = rng.uniform(28.0, 52.0)
        comm_field[:, c] = np.sin(2.0 * np.pi * (t + phase) / period)
    node_phase = rng.uniform(0.0, 2.0 * np.pi, size=n_v)
    h = (1.05 * comm_field[:, node_comm]
         + 0.45 * circadian[:, None]
         + 0.35 * np.sin(2.0 * np.pi * t[:, None] / 24.0 + node_phase[None, :]))
    prob_plus = 0.5 * (1.0 + np.tanh(h))
    S_v = np.where(rng.random((T, n_v)) < prob_plus, 1.0, -1.0)

    # --- identifiers & text -------------------------------------------------
    visible_dids = _rand_dids(rng, n_v)
    bath_dids = _rand_dids(rng, n_h)
    visible_handles = [f"sim{i:03d}.bsky.social" for i in range(n_v)]
    bath_handles = [f"{'shell' if i < n_shell else 'outer'}{i:03d}.bsky.social" for i in range(n_h)]

    shared_words = ["bluesky", "timeline", "posts", "thread", "reply", "community", "phase"]
    community_pools = [
        [f"comm{c}word{k}" for k in range(18)] + shared_words for c in range(n_comm)
    ]
    actor_texts = []
    for i in range(n_v):
        pool = community_pools[int(node_comm[i])]
        words = rng.choice(pool, size=28, replace=True)
        actor_texts.append(" ".join(str(w) for w in words)[:2000])

    meta = {
        "mode": "labeler",
        "dataset": "synthetic_simcluster_poc",
        "labeler": "mods.ver.ooo",
        "visible_labels": ["simcluster"],
        "shell_labels": ["simfriends"],
        "hours": int(hours),
        "synthetic": True,
        "seed": int(seed),
        "n_visible": n_v,
        "n_shell": int(n_shell),
        "n_outer": int(n_outer),
    }

    return {
        "A_VV": A_VV,
        "W_int": W_int,
        "A_VH": A_VH,
        "bath_is_shell": bath_is_shell,
        "S_v": S_v,
        "visible_dids": visible_dids,
        "bath_dids": bath_dids,
        "visible_handles": visible_handles,
        "bath_handles": bath_handles,
        "actor_texts": actor_texts,
        "focal_index": -1,
        "node_communities": node_comm,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# 3-clique + 4-bridge benchmark as a dataset dict (web/demo_cliques.json)
# ---------------------------------------------------------------------------
def build_clique_bridge_dataset(n_cliques=3, clique_size=8, n_bridges=4,
                                w_in=1.0, w_bridge=0.08):
    """Dataset dict for ``analyze_dataset`` from the clique-bridge benchmark.

    ``A_VV`` keeps the benchmark's weighted couplings (``w_in`` inside cliques,
    ``w_bridge`` on bridge edges) so the quenched coupling recovers the same
    multi-domain + frustrated-bridge structure as the invariant benchmark.
    """
    bench = build_clique_bridge_benchmark(n_cliques=n_cliques, clique_size=clique_size,
                                          n_bridges=n_bridges, w_in=w_in, w_bridge=w_bridge)
    J_raw = np.asarray(bench["J_raw"], dtype=np.float64)
    n = J_raw.shape[0]
    A_VV = np.array(J_raw, copy=True)
    np.fill_diagonal(A_VV, 0.0)

    visible_dids = []
    visible_handles = []
    for c in range(n_cliques):
        for k in range(clique_size):
            visible_dids.append(f"did:plc:clique{c:02d}node{k:02d}")
            visible_handles.append(f"clique{c}-node{k}.demo")
    for b in range(n_bridges):
        visible_dids.append(f"did:plc:bridge{b:02d}")
        visible_handles.append(f"bridge{b}.demo")

    meta = {
        "mode": "demo",
        "dataset": "clique_bridge_benchmark",
        "visible_labels": ["clique"],
        "shell_labels": [],
        "hours": 0,
        "synthetic": True,
        "n_cliques": int(n_cliques),
        "clique_size": int(clique_size),
        "n_bridges": int(n_bridges),
        "w_in": float(w_in),
        "w_bridge": float(w_bridge),
    }
    return {
        "A_VV": A_VV,
        "W_int": np.zeros_like(A_VV),
        "A_VH": np.zeros((n, 0), dtype=np.float64),
        "bath_is_shell": np.zeros(0, dtype=bool),
        "S_v": None,
        "visible_dids": visible_dids,
        "bath_dids": [],
        "visible_handles": visible_handles,
        "bath_handles": [],
        "actor_texts": [""] * n,
        "focal_index": -1,
        "meta": meta,
    }
