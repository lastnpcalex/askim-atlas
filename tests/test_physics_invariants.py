"""Mandatory physics & ingestion invariant tests for ``askim-atlas``.

Implements the 8 verification gates of ``SPEC.md`` section 6.2:

1. test_causal_direction_and_no_transpose_bug
2. test_resolvent_matches_finite_difference_jacobian
3. test_echo_return_positive_on_mutual_clique_and_zero_on_dag
4. test_detailed_balance_zero_housekeeping_entropy
5. test_weighted_hodge_orthogonality_and_noise_stability
6. test_vmf_bessel_ratio_limits_and_superparamagnetic_nucleation
7. test_circadian_detrending_rejects_spurious_synchrony
8. test_offline_atproto_labeler_tid_and_ego_partition

All tests are 100% offline (mocked HTTP transports only).
"""

from __future__ import annotations

import numpy as np

from askim_atlas import synthetic as syn
from askim_atlas.couplings import (build_quenched_couplings, compute_bath_fields,
                                   fit_dynamical_couplings_detrended)
from askim_atlas.geometry import helmholtz_hodge_coords
from askim_atlas.ingest import (CONSTELLATION_SOURCES, ConstellationClient,
                                decode_tid_timestamp, encode_tid_timestamp,
                                ingest_ego, ingest_labeler)
from askim_atlas.mft import (anneal_superparamagnetic, bessel_ratio_vmf,
                             build_annealing_seeds,
                             compute_susceptibility_resolvent, count_domains,
                             housekeeping_entropy, solve_gaussian_mft,
                             vector_frustration)


# ---------------------------------------------------------------------------
# 1. Causal direction litmus test (two-node follower)
# ---------------------------------------------------------------------------
def test_causal_direction_and_no_transpose_bug():
    """Row-Receiver / Column-Driver: J[i, j] is causal pull FROM j INTO i."""
    g = syn.build_two_node_follower()
    assert g["A_VV"].tolist() == [[0.0, 1.0], [0.0, 0.0]]

    q = build_quenched_couplings(g["A_VV"], g["W_int"])
    J = q["J"]

    # 0 follows 1  =>  1 drives 0: J[0, 1] > 0, J[1, 0] == 0.
    assert J[0, 1] > 0.0
    assert J[1, 0] == 0.0

    beta = 0.8
    res = solve_gaussian_mft(J, np.zeros(2), beta)
    chi = compute_susceptibility_resolvent(J, res["m"], res["a"], res["c"], beta)

    # reach_out[j] > 0 for the driver (1); exactly 0 for the pure receiver (0).
    assert chi["reach_out"][1] > 0.0
    assert abs(chi["reach_out"][0]) < 1e-12

    hodge = helmholtz_hodge_coords(J)
    # Net drivers get higher hierarchy potential than net receivers.
    assert hodge["phi"][1] > hodge["phi"][0]

    # A DAG cannot echo back to itself and has no directed cycles.
    assert np.allclose(chi["echo_return"], [0.0, 0.0], atol=1e-12)
    assert np.all(hodge["curl_energy"] < 1e-10)

    # Transposing the adjacency would flip every sign above.
    J_T = build_quenched_couplings(g["A_VV"].T, g["W_int"].T)["J"]
    assert J_T[0, 1] == 0.0 and J_T[1, 0] > 0.0


# ---------------------------------------------------------------------------
# 2. Exact Stein-lemma Onsager Jacobian vs central finite differences
# ---------------------------------------------------------------------------
def test_resolvent_matches_finite_difference_jacobian():
    """Analytical chi_mf must match central finite-difference dm*/dh to < 1e-4."""
    rng = np.random.default_rng(12345)
    n = 15

    A = (rng.random((n, n)) < 0.28).astype(np.float64)
    np.fill_diagonal(A, 0.0)
    W_int = rng.poisson(0.6, (n, n)).astype(np.float64) * A
    np.fill_diagonal(W_int, 0.0)

    q = build_quenched_couplings(A, W_int)
    J = q["J"]

    A_VH = (rng.random((n, 8)) < 0.25).astype(np.float64)
    bath_is_shell = np.array([True] * 4 + [False] * 4)
    bath = compute_bath_fields(A, A_VH, bath_is_shell, q["d_in"])
    h = bath["h_bath"]
    assert np.max(np.abs(h)) > 1e-3, "bath field must be nonzero for the derivative test"

    beta = 0.85
    res = solve_gaussian_mft(J, h, beta, tol=1e-11)
    assert res["converged"]

    chi = compute_susceptibility_resolvent(J, res["m"], res["a"], res["c"], beta)
    assert not chi["bifurcation_flag"]
    assert chi["rho_T"] < 0.98

    eps = 1e-4
    chi_fd = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        hp = h.copy()
        hp[j] += eps
        hm = h.copy()
        hm[j] -= eps
        mp = solve_gaussian_mft(J, hp, beta, tol=1e-11)["m"]
        mm = solve_gaussian_mft(J, hm, beta, tol=1e-11)["m"]
        chi_fd[:, j] = (mp - mm) / (2.0 * eps)

    max_abs_err = float(np.max(np.abs(chi["chi_mf"] - chi_fd)))
    assert max_abs_err < 1e-4, f"chi_mf vs finite differences: max abs error {max_abs_err:.3e}"


# ---------------------------------------------------------------------------
# 3. Echo return: zero on a DAG, positive on a mutual clique
# ---------------------------------------------------------------------------
def test_echo_return_positive_on_mutual_clique_and_zero_on_dag():
    dag = syn.build_four_node_dag()
    J_dag = build_quenched_couplings(dag["A_VV"], dag["W_int"])["J"]
    beta_dag = 0.85
    r_dag = solve_gaussian_mft(J_dag, np.zeros(4), beta_dag)
    chi_dag = compute_susceptibility_resolvent(
        J_dag, r_dag["m"], r_dag["a"], r_dag["c"], beta_dag)
    assert np.max(np.abs(chi_dag["echo_return"])) < 1e-9

    clique = syn.build_four_node_clique()
    J_clq = build_quenched_couplings(clique["A_VV"], clique["W_int"])["J"]
    beta_clq = 0.7
    r_clq = solve_gaussian_mft(J_clq, np.zeros(4), beta_clq)
    chi_clq = compute_susceptibility_resolvent(
        J_clq, r_clq["m"], r_clq["a"], r_clq["c"], beta_clq)
    assert np.min(chi_clq["echo_return"]) > 0.05
    assert np.all(chi_clq["echo_return"] > 0.05)


# ---------------------------------------------------------------------------
# 4. Detailed balance: zero housekeeping entropy for symmetric J, positive for
#    a directed 3-cycle.
# ---------------------------------------------------------------------------
def test_detailed_balance_zero_housekeeping_entropy():
    # Symmetric coupling (mutual clique) => J_anti == 0 => sigma_hk == 0.
    clique = syn.build_four_node_clique()
    J_sym = build_quenched_couplings(clique["A_VV"], clique["W_int"])["J"]
    assert np.allclose(J_sym, J_sym.T)

    beta = 0.8
    r_sym = solve_gaussian_mft(J_sym, np.zeros(4), beta)
    ent_sym = housekeeping_entropy(J_sym, r_sym["m"], r_sym["a"], r_sym["c"], beta)
    assert abs(ent_sym["sigma_hk_total"]) < 1e-10

    # Directed 3-cycle breaks detailed balance: positive entropy production and
    # a purely cyclic (gradient-free) antisymmetric flow.
    cycle = syn.build_three_cycle()
    J_cyc = build_quenched_couplings(cycle["A_VV"], cycle["W_int"])["J"]
    r_cyc = solve_gaussian_mft(J_cyc, np.zeros(3), beta)
    ent_cyc = housekeeping_entropy(J_cyc, r_cyc["m"], r_cyc["a"], r_cyc["c"], beta)
    assert ent_cyc["sigma_hk_total"] > 0.0

    hodge = helmholtz_hodge_coords(J_cyc)
    assert hodge["cyclic_ratio"] > 0.99


# ---------------------------------------------------------------------------
# 5. Weighted Helmholtz-Hodge orthogonality and noise stability
# ---------------------------------------------------------------------------
def test_weighted_hodge_orthogonality_and_noise_stability():
    rng = np.random.default_rng(42)
    n = 20

    A = (rng.random((n, n)) < 0.22).astype(np.float64)
    np.fill_diagonal(A, 0.0)
    W_int = rng.poisson(0.5, (n, n)).astype(np.float64) * A
    np.fill_diagonal(W_int, 0.0)
    J = build_quenched_couplings(A, W_int)["J"]

    hodge = helmholtz_hodge_coords(J)
    W = hodge["W"]

    # Gradient and cyclic parts are orthogonal in the W-weighted inner product.
    inner = abs(float(np.sum(W * hodge["Y_grad"] * hodge["Y_cyc"])))
    assert inner < 1e-8, f"gradient-cyclic inner product {inner:.3e}"

    # Dense N(0, 1e-3) noise on the off-diagonals must not destroy phi.
    noise = rng.normal(0.0, 1e-3, size=(n, n))
    np.fill_diagonal(noise, 0.0)
    hodge_noisy = helmholtz_hodge_coords(J + noise)

    corr = float(np.corrcoef(hodge["phi"], hodge_noisy["phi"])[0, 1])
    assert corr > 0.98, f"phi correlation under 1e-3 noise = {corr:.4f}"


# ---------------------------------------------------------------------------
# 6. vMF Bessel ratio limits and superparamagnetic nucleation benchmark
# ---------------------------------------------------------------------------
def test_vmf_bessel_ratio_limits_and_superparamagnetic_nucleation():
    # --- Bessel ratio limits ------------------------------------------------
    for kappa in (0.1, 0.5, 1.0, 2.0, 5.0):
        assert np.isclose(bessel_ratio_vmf(kappa, dim=1), np.tanh(kappa), rtol=1e-5)
    for kappa in (0.05, 0.5, 1.0, 2.0, 5.0, 20.0):
        lang = 1.0 / np.tanh(kappa) - 1.0 / kappa
        assert np.isclose(bessel_ratio_vmf(kappa, dim=3), lang, rtol=1e-5)

    zero = bessel_ratio_vmf(0.0, dim=16)
    assert zero == 0.0 and np.isfinite(zero)

    # --- Planted 3-clique + 4-bridge superparamagnetic benchmark ------------
    bench = syn.build_clique_bridge_benchmark()
    J = bench["J"]
    U = build_annealing_seeds(bench["A_VV"], None, None, dim=16)

    ann = anneal_superparamagnetic(J, U, h_bath=None, dim=16)
    betas = ann["betas"]
    nd = [count_domains(lab) for lab in ann["domains_by_beta"]]

    # 0 domains at beta = 0.10 (paramagnetic gas).
    assert float(betas[0]) == 0.10
    assert nd[0] == 0

    # 3 domains somewhere in the intermediate window [0.9, 1.4].
    mid_idx = [i for i, b in enumerate(betas) if 0.9 <= float(b) <= 1.4]
    assert mid_idx, "beta window [0.9, 1.4] missing from sweep"
    assert max(nd[i] for i in mid_idx) == 3
    i_12 = int(np.where(np.isclose(betas, 1.2))[0][0])
    assert nd[i_12] == 3

    # 1 merged domain at beta = 2.4.
    i_24 = int(np.where(np.isclose(betas, 2.4))[0][0])
    assert nd[i_24] == 1

    # v0.2.1: vector-spin frustration on the purely ferromagnetic benchmark
    # (J >= 0).  On S^{15} the cliques magnetise along orthogonal directions,
    # so bridge nodes show multi-scene frustration while cores stay aligned.
    assert np.all(J >= 0.0)
    cores = [i for clique in bench["cliques"] for i in clique]
    bridges = bench["bridges"]
    i_op = int(np.argmin(np.abs(betas - 1.25)))   # operating-beta vMF state
    vf = vector_frustration(J, ann["magnetization_by_beta"][i_op])
    fr = vf["frustration"]
    assert float(np.max(fr[cores])) < 0.50
    assert float(np.min(fr[bridges])) >= 0.60
    assert float(np.min(fr[bridges])) > float(np.max(fr[cores]))


# ---------------------------------------------------------------------------
# 7. Circadian detrending rejects spurious synchrony
# ---------------------------------------------------------------------------
def test_circadian_detrending_rejects_spurious_synchrony():
    d = syn.build_uncoupled_circadian_spins(n=20, T=500, seed=18)

    detrended = fit_dynamical_couplings_detrended(
        d["A_VV"], d["W_int"], d["S_v"], include_common_mode=True)
    raw = fit_dynamical_couplings_detrended(
        d["A_VV"], d["W_int"], d["S_v"], include_common_mode=False)

    det_max = float(np.max(np.abs(detrended["J_dyn_raw"])))
    raw_max = float(np.max(np.abs(raw["J_dyn_raw"])))

    # Shared circadian wave is removed by the common-mode regressor ...
    assert det_max < 0.15, f"detrended max |J_dyn_raw| = {det_max:.4f}"
    # ... whereas ignoring it hallucinates strong spurious couplings.
    assert raw_max > 0.40, f"raw (no detrend) max |J_dyn_raw| = {raw_max:.4f}"


# ---------------------------------------------------------------------------
# 8. 100% offline ATProto labeler / TID / Constellation / ego-partition tests
# ---------------------------------------------------------------------------
class FakeHttp:
    """Minimal stand-in for ``HttpJsonClient`` with URL-prefix routing."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get_json(self, url, params=None):
        params = dict(params or {})
        self.calls.append((url, params))
        for needle, fn in self.routes.items():
            if needle in url:
                return fn(url, params)
        raise AssertionError(f"unhandled URL: {url} {params}")


def test_offline_atproto_labeler_tid_and_ego_partition():
    # ------------------------------------------------------------------ TID --
    assert decode_tid_timestamp("self") is None
    assert decode_tid_timestamp("") is None
    assert decode_tid_timestamp("2") is None
    assert decode_tid_timestamp("z" * 13) is None          # top bit set
    assert decode_tid_timestamp("3" * 12 + "l") is not None  # valid 13-char TID

    ts = 1_767_225_600.0  # 2026-01-01T00:00:00Z
    rkey = encode_tid_timestamp(ts)
    assert len(rkey) == 13
    decoded = decode_tid_timestamp(rkey)
    assert decoded is not None and abs(decoded - ts) < 1e-6

    # ----------------------------------------------- labeler label replay ----
    labeler_did = "did:plc:labeler"
    raw_labels = [
        {"uri": "did:plc:alice", "val": "simcluster", "cts": "2026-12-01T00:00:00.000Z"},
        {"uri": "did:plc:dave", "val": "simcluster", "cts": "2026-12-01T00:00:00.000Z"},
        {"uri": "did:plc:dave", "val": "simfriends", "cts": "2026-12-02T00:00:00.000Z"},
        {"uri": "did:plc:carol", "val": "simfriends", "cts": "2026-12-01T00:00:00.000Z"},
        {"uri": "did:plc:gina", "val": "simfriends", "cts": "2026-12-01T00:00:00.000Z"},
        {"uri": "did:plc:henry", "val": "otherlabel", "cts": "2026-12-01T00:00:00.000Z"},
        # negated after the fact -> removed from the active partition
        {"uri": "did:plc:bob", "val": "simcluster", "cts": "2026-12-01T00:00:00.000Z"},
        {"uri": "did:plc:bob", "val": "simcluster", "cts": "2026-12-03T00:00:00.000Z",
         "neg": True},
        # negated and then re-issued -> active visible again
        {"uri": "did:plc:rere", "val": "simcluster", "cts": "2026-12-01T00:00:00.000Z"},
        {"uri": "did:plc:rere", "val": "simcluster", "cts": "2026-12-02T00:00:00.000Z",
         "neg": True},
        {"uri": "did:plc:rere", "val": "simcluster", "cts": "2026-12-04T00:00:00.000Z"},
        # expired before the as-of cutoff -> excluded
        {"uri": "did:plc:expired", "val": "simcluster", "cts": "2026-11-01T00:00:00.000Z",
         "exp": "2026-12-05T00:00:00.000Z"},
        # issued after the as-of cutoff -> ignored
        {"uri": "did:plc:future", "val": "simcluster", "cts": "2026-12-20T00:00:00.000Z"},
        # post-level label (not a DID) -> ignored
        {"uri": "at://did:plc:alice/app.bsky.feed.post/abc", "val": "simcluster",
         "cts": "2026-12-01T00:00:00.000Z"},
    ]
    label_pages = [raw_labels[:6], raw_labels[6:]]

    labeler_follows = {
        "did:plc:alice": ["did:plc:dave", "did:plc:carol", "did:plc:bob"],
        "did:plc:dave": ["did:plc:alice"],
        "did:plc:rere": ["did:plc:alice", "did:plc:gina"],
    }

    def _resolve(url, p):
        assert p["handle"] == "labeler.test"
        return {"did": labeler_did}

    def _plc(url, p):
        return {"id": labeler_did, "service": [
            {"id": "#atproto_labeler", "type": "AtprotoLabeler",
             "serviceEndpoint": "https://labeler.test/"},
        ]}

    def _query_labels(url, p):
        assert p["sources"] == labeler_did
        curs = p.get("cursor")
        if curs is None:
            return {"labels": label_pages[0], "cursor": "page-2"}
        assert curs == "page-2"
        return {"labels": label_pages[1]}

    def _follows(url, p):
        actor = p["actor"]
        return {"follows": [{"did": d} for d in labeler_follows.get(actor, [])]}

    def _profiles(url, p):
        actors = p["actors"]
        if isinstance(actors, str):
            actors = [actors]
        return {"profiles": [{"did": d, "handle": d.split(":")[-1] + ".test"}
                             for d in actors]}

    labeler_http = FakeHttp({
        "identity.resolveHandle": _resolve,
        "plc.directory": _plc,
        "com.atproto.label.queryLabels": _query_labels,
        "app.bsky.graph.getFollows": _follows,
        "app.bsky.actor.getProfiles": _profiles,
    })

    ds = ingest_labeler(
        labeler="labeler.test",
        visible_labels=["simcluster"],
        shell_labels=["simfriends"],
        hours=0,
        as_of="2026-12-10T00:00:00Z",
        client=labeler_http,
    )

    assert ds["visible_dids"] == ["did:plc:alice", "did:plc:dave", "did:plc:rere"]
    assert ds["bath_dids"] == ["did:plc:carol", "did:plc:gina", "did:plc:henry"]
    assert ds["bath_is_shell"].tolist() == [True, True, False]
    for gone in ("did:plc:bob", "did:plc:expired", "did:plc:future", "did:plc:gina"):
        assert gone not in ds["visible_dids"]

    # Row-Receiver / Column-Driver adjacency, including bath columns.
    assert ds["A_VV"][0, 1] == 1.0 and ds["A_VV"][1, 0] == 1.0
    assert ds["A_VV"][2, 0] == 1.0
    assert ds["A_VV"][0, 0] == 0.0 and ds["A_VV"][1, 1] == 0.0 and ds["A_VV"][2, 2] == 0.0
    assert ds["A_VH"][0, 0] == 1.0  # alice -> carol (bath index 0)
    assert ds["A_VH"][2, 1] == 1.0  # rere  -> gina  (bath index 1)

    # ------------------------------------- Constellation 25-DID chunking -----
    dids60 = [f"did:plc:chunk{i:02d}" for i in range(60)]
    chunk_sizes = []
    seen_params = []

    def _constellation_chunked(url, p):
        did_param = p.get("did")
        chunk_sizes.append(len(did_param))
        seen_params.append(dict(p))
        return {"records": [{"did": did_param[0],
                             "rkey": encode_tid_timestamp(1_700_000_000.0)}],
                "cursor": None}

    c_client = ConstellationClient(FakeHttp({"getBacklinks": _constellation_chunked}))
    recs = c_client.get_backlinks(
        subject="at://did:plc:x/app.bsky.feed.post/1",
        source=CONSTELLATION_SOURCES["reply"],
        dids=dids60,
        since_ts=None,
    )
    assert chunk_sizes == [25, 25, 10]
    assert len(recs) == 3
    assert len(c_client.request_log) == 3
    assert seen_params[0]["limit"] == 100
    assert "reverse" not in seen_params[0]

    # --------------------------- reverse=true + TID since_ts early cutoff ----
    since_ts = 1_700_000_000.0
    fresh1 = {"did": "did:plc:a", "rkey": encode_tid_timestamp(since_ts + 10.0)}
    fresh2 = {"did": "did:plc:a", "rkey": encode_tid_timestamp(since_ts + 20.0)}
    stale = {"did": "did:plc:a", "rkey": encode_tid_timestamp(since_ts - 1.0)}
    page_params = []

    def _constellation_paged(url, p):
        page_params.append(dict(p))
        if p.get("cursor") is None:
            return {"records": [fresh1, fresh2], "cursor": "p2"}
        assert p["cursor"] == "p2"
        return {"records": [stale], "cursor": "p3"}

    c_client2 = ConstellationClient(FakeHttp({"getBacklinks": _constellation_paged}))
    got = c_client2.get_backlinks(
        subject="at://did:plc:x/app.bsky.feed.post/1",
        source=CONSTELLATION_SOURCES["reply"],
        dids=["did:plc:a"],
        since_ts=since_ts,
        limit=2,
    )
    assert page_params[0].get("reverse") == "true"
    assert len(page_params) == 2, "pagination must stop at the first stale TID"
    assert [r["rkey"] for r in got] == [fresh1["rkey"], fresh2["rkey"]]

    # -------------------------------------------------- ego partition --------
    alice, bob, carol, dave, erin = (
        "did:plc:alice", "did:plc:bob", "did:plc:carol", "did:plc:dave", "did:plc:erin")
    ext1, ext2, ext4, ext5 = (
        "did:plc:ext1", "did:plc:ext2", "did:plc:ext4", "did:plc:ext5")

    ego_follows = {
        alice: [bob, carol, dave],                       # F_out (no external follows)
        bob: [alice, carol, ext1, ext2, ext4, ext5],
        carol: [alice, bob, ext1, ext2],
        dave: [alice, ext1, ext2, ext4],
        erin: [alice, ext1, ext4, ext5],
        # the remaining accounts only need to exist if queried
        ext1: [], ext2: [], ext4: [], ext5: [],
    }
    ego_followers = {alice: [bob, erin]}

    def _ego_resolve(url, p):
        assert p["handle"] == "alice.test"
        return {"did": alice}

    def _ego_follows(url, p):
        return {"follows": [{"did": d} for d in ego_follows.get(p["actor"], [])]}

    def _ego_followers(url, p):
        assert p["actor"] == alice
        return {"followers": [{"did": d} for d in ego_followers.get(alice, [])]}

    ego_http = FakeHttp({
        "identity.resolveHandle": _ego_resolve,
        "app.bsky.graph.getFollows": _ego_follows,
        "app.bsky.graph.getFollowers": _ego_followers,
        "app.bsky.actor.getProfiles": _profiles,
    })

    ego = ingest_ego(
        handle="alice.test",
        max_visible=5,
        hours=0,
        min_bath_shared=3,
        client=ego_http,
    )

    assert ego["focal_index"] == 0
    assert ego["visible_dids"][0] == alice
    # Score ranking: bob (mutual) > carol = dave (tie -> DID order) > erin (follower).
    assert ego["visible_dids"] == [alice, bob, carol, dave, erin]

    # 2-hop shared bath induction: ext1 (4), ext2 (3), ext4 (3) kept;
    # ext5 is followed by only 2 visible accounts (< min_bath_shared=3) -> dropped.
    assert ego["bath_dids"] == [ext1, ext2, ext4]
    # top 15% (max(1, round(0.45)) = 1) by visible-follower count => ext1 shell.
    assert ego["bath_is_shell"].tolist() == [True, False, False]

    # A_VV: focal at row 0, Row-Receiver / Column-Driver.
    assert ego["A_VV"][0, 1] == 1.0 and ego["A_VV"][0, 2] == 1.0 and ego["A_VV"][0, 3] == 1.0
    assert ego["A_VV"][1, 0] == 1.0 and ego["A_VV"][1, 2] == 1.0
    assert ego["A_VV"][2, 0] == 1.0 and ego["A_VV"][2, 1] == 1.0
    assert ego["A_VV"][3, 0] == 1.0 and ego["A_VV"][4, 0] == 1.0
    assert ego["A_VV"][0, 0] == 0.0

    # A_VH external bath columns (bath order: ext1=0, ext2=1, ext4=2).
    assert ego["A_VH"][0].sum() == 0.0                            # alice has no external follows
    assert ego["A_VH"][1].tolist() == [1.0, 1.0, 1.0]             # bob -> ext1, ext2, ext4
    assert ego["A_VH"][2].tolist() == [1.0, 1.0, 0.0]             # carol -> ext1, ext2
    assert ego["A_VH"][3].tolist() == [1.0, 1.0, 1.0]             # dave -> ext1, ext2, ext4
    assert ego["A_VH"][4].tolist() == [1.0, 0.0, 1.0]             # erin -> ext1, ext4
    assert "did:plc:ext5" not in ego["bath_dids"]

    # getFollowers is only needed for the focal account.
    follower_calls = [c for c in ego_http.calls if "getFollowers" in c[0]]
    assert len(follower_calls) == 1
