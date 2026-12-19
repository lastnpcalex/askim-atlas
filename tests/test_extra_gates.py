"""Extra implementation-gate checks beyond the 8 mandatory SPEC invariants.

Covers Phase 1/2/4/6 gates: synthetic determinism, beta_c = 1 calibration,
graceful empty-bath handling, dataset .npz round-trip and bundle schema.
"""

from __future__ import annotations

import json

import numpy as np

from askim_atlas import synthetic as syn
from askim_atlas.couplings import build_quenched_couplings, compute_bath_fields
from askim_atlas.export import (REQUIRED_COORDS, REQUIRED_KEYS, analyze_dataset,
                                validate_bundle, write_bundle)
from askim_atlas.geometry import magnetic_laplacian_coords, mutual_pca_baseline
from askim_atlas.ingest import load_dataset, save_dataset


def test_quenched_couplings_normalised_to_beta_c_one():
    rng = np.random.default_rng(7)
    n = 30
    A = (rng.random((n, n)) < 0.15).astype(np.float64)
    np.fill_diagonal(A, 0.0)
    W = rng.poisson(0.4, (n, n)).astype(np.float64) * A

    q = build_quenched_couplings(A, W)
    J = q["J"]

    assert np.all(np.diag(J) == 0.0)
    assert np.all(J >= 0.0)

    # v0.2.1: recurrent networks anchor the spectral radius at rho(J_quench) = 1
    # through lam_ref = max(rho, 0.25 * lam_sym, 1e-6).
    rho = float(np.max(np.abs(np.linalg.eigvals(J))))
    assert abs(rho - 1.0) < 1e-9
    assert abs(q["lam_ref"] - max(q["rho"], 0.25 * q["lam_sym"], 1e-6)) < 1e-12

    # A pure feed-forward DAG (rho = 0) stays bounded via the 0.25 * lam_sym guard.
    dag = np.zeros((4, 4))
    dag[0, 1] = dag[1, 2] = dag[2, 3] = 1.0
    qd = build_quenched_couplings(dag, np.zeros((4, 4)))
    assert qd["rho"] == 0.0
    assert abs(qd["lam_ref"] - 0.25 * qd["lam_sym"]) < 1e-12
    assert np.all(np.isfinite(qd["J"]))


def test_bath_fields_handle_empty_bath():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    A_VH = np.zeros((2, 0), dtype=np.float64)

    b = compute_bath_fields(A, A_VH, np.zeros(0, dtype=bool), np.array([1.0, 0.0]))
    assert b["h_bath"].tolist() == [0.0, 0.0]
    assert b["bath_ratio"].tolist() == [0.0, 0.0]
    assert b["bath_follow_counts"].tolist() == [0.0, 0.0]


def test_synthetic_benchmark_is_deterministic_with_expected_shapes():
    a = syn.build_simcluster_poc_synthetic(n_vis=229, n_shell=308, n_outer=600,
                                           seed=20261218)
    b = syn.build_simcluster_poc_synthetic(n_vis=229, n_shell=308, n_outer=600,
                                           seed=20261218)

    assert a["A_VV"].shape == (229, 229)
    assert a["W_int"].shape == (229, 229)
    assert a["A_VH"].shape == (229, 908)
    assert a["S_v"].shape == (168, 229)
    assert len(a["visible_dids"]) == 229
    assert len(a["bath_dids"]) == 908
    assert int(a["bath_is_shell"].sum()) == 308
    assert np.all(np.diag(a["A_VV"]) == 0.0)
    assert np.all(np.diag(a["W_int"]) == 0.0)

    for key in ("A_VV", "A_VH", "W_int", "S_v"):
        assert np.all(np.isfinite(a[key]))

    assert np.array_equal(a["A_VV"], b["A_VV"])
    assert np.array_equal(a["S_v"], b["S_v"])
    assert a["visible_dids"] == b["visible_dids"]


def test_dataset_roundtrip_and_small_bundle_schema(tmp_path):
    ds = syn.build_simcluster_poc_synthetic(n_vis=60, n_shell=30, n_outer=40,
                                            hours=48, seed=3)
    path = tmp_path / "tiny.npz"
    save_dataset(path, ds)

    ds2 = load_dataset(path)
    assert np.array_equal(ds2["A_VV"], ds["A_VV"])
    assert np.array_equal(ds2["A_VH"], ds["A_VH"])
    assert np.array_equal(ds2["W_int"], ds["W_int"])
    assert np.array_equal(ds2["S_v"], ds["S_v"])
    assert ds2["visible_dids"] == list(ds["visible_dids"])
    assert ds2["meta"]["mode"] == "labeler"

    bundle = analyze_dataset(ds2, beta=1.25)
    validate_bundle(bundle)

    for k in REQUIRED_KEYS:
        assert k in bundle
    for k in REQUIRED_COORDS:
        assert len(bundle["coords"][k]["x"]) == len(bundle["nodes"]) == 60
        assert len(bundle["coords"][k]["y"]) == 60
    assert len(bundle["annealing"]["betas"]) == 25
    assert len(bundle["annealing"]["domains_by_beta"]) == 25
    assert len(bundle["couplings"]["J_quench"]) == 60

    out = tmp_path / "bundle.json"
    size = write_bundle(bundle, out)
    assert size > 0
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["meta"]["n_visible"] == 60
    assert loaded["meta"]["mode"] == "labeler"


def test_magnetic_laplacian_and_pca_shapes():
    g = syn.build_three_cycle()
    J = build_quenched_couplings(g["A_VV"], g["W_int"])["J"]

    m = magnetic_laplacian_coords(J, q=0.15)
    assert m["psi_re"].shape == (3,) and m["psi_im"].shape == (3,)
    assert np.all(np.isfinite(m["psi_re"])) and np.all(np.isfinite(m["psi_im"]))
    assert np.all((m["phase"] >= -np.pi - 1e-12) & (m["phase"] <= np.pi + 1e-12))
    assert np.isclose(np.sum(m["psi_re"] ** 2 + m["psi_im"] ** 2), 1.0, atol=1e-9)

    p = mutual_pca_baseline(g["A_VV"])
    assert p.shape == (3, 2)
    assert np.all(np.isfinite(p))
