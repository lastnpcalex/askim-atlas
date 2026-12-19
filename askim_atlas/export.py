"""Bundle exporter: dataset arrays -> compact static ``web/bundle.json``."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .couplings import (build_quenched_couplings, compute_bath_fields,
                        fit_dynamical_couplings_detrended)
from .geometry import (helmholtz_hodge_coords, magnetic_laplacian_coords,
                       mutual_pca_baseline)
from .mft import (ROLE_NAMES, anneal_superparamagnetic, build_annealing_seeds,
                  classify_roles, compute_susceptibility_resolvent,
                  count_domains, endogenous_coherence_ratio, housekeeping_entropy,
                  solve_gaussian_mft, vector_frustration)

BUNDLE_SCHEMA_VERSION = 1
VMF_DIM = 16


def _num(x, nd=5):
    v = float(x)
    if not math.isfinite(v):
        v = 0.0
    return round(v, nd)


def _vec(arr, nd=5):
    return [_num(v, nd) for v in np.asarray(arr, dtype=np.float64).ravel()]


def analyze_dataset(dataset, beta=1.25):
    """Run the full MFT pipeline on a dataset dict and return the bundle dict."""
    A_VV = np.asarray(dataset["A_VV"], dtype=np.float64)
    n = A_VV.shape[0]
    W_int = dataset.get("W_int")
    W_int = np.zeros_like(A_VV) if W_int is None else np.asarray(W_int, dtype=np.float64)
    A_VH = dataset.get("A_VH")
    if A_VH is None:
        A_VH = np.zeros((n, 0), dtype=np.float64)
    A_VH = np.asarray(A_VH, dtype=np.float64)
    bath_is_shell = np.asarray(dataset.get("bath_is_shell", np.zeros(A_VH.shape[1], dtype=bool)), dtype=bool)
    S_v = dataset.get("S_v")
    if S_v is not None:
        S_v = np.asarray(S_v, dtype=np.float64)
    visible_dids = [str(d) for d in (dataset.get("visible_dids") or [])]
    bath_dids = [str(d) for d in (dataset.get("bath_dids") or [])]
    visible_handles = [str(h) for h in (dataset.get("visible_handles") or [])]
    bath_handles = [str(h) for h in (dataset.get("bath_handles") or [])]
    visible_avatars = [str(a) for a in (dataset.get("visible_avatars") or [])]
    actor_texts = dataset.get("actor_texts")
    focal_index = int(dataset.get("focal_index", -1))
    meta_in = dataset.get("meta") or {}

    if len(visible_dids) < n:
        visible_dids += [f"node-{i}" for i in range(len(visible_dids), n)]
    if len(visible_handles) < n:
        visible_handles += [visible_dids[i].split(":")[-1][:16] for i in range(len(visible_handles), n)]
    if len(visible_avatars) < n:
        visible_avatars += [""] * (n - len(visible_avatars))
    if len(bath_handles) < len(bath_dids):
        bath_handles += [bath_dids[i].split(":")[-1][:16] for i in range(len(bath_handles), len(bath_dids))]

    # --- couplings & bath ---------------------------------------------------
    quench = build_quenched_couplings(A_VV, W_int)
    J = quench["J"]
    d_in = quench["d_in"]
    bath = compute_bath_fields(A_VV, A_VH, bath_is_shell, d_in)
    h_bath = bath["h_bath"]
    bath_ratio = bath["bath_ratio"]

    # --- Gaussian MFT at the requested beta ----------------------------------
    open_res = solve_gaussian_mft(J, h_bath, beta)
    m_open, a_open, c_open = open_res["m"], open_res["a"], open_res["c"]
    chi = compute_susceptibility_resolvent(J, m_open, a_open, c_open, beta)
    endo_ratio, _m_iso = endogenous_coherence_ratio(J, h_bath, beta, m_open=m_open)
    ent = housekeeping_entropy(J, m_open, a_open, c_open, beta)

    # --- directed spectral geometry ------------------------------------------
    hodge = helmholtz_hodge_coords(J)
    mag = magnetic_laplacian_coords(J, q=0.15)
    pca = mutual_pca_baseline(A_VV)

    # --- superparamagnetic beta-annealing on S^{D-1} -------------------------
    # On the unit sphere A_D(kappa) ~ kappa / D for small kappa, so
    # anneal_superparamagnetic carries the spherical factor D on the coupling
    # term: Theta = beta * (H_pin + H_bath + D * (J @ M)).  With J normalised
    # to rho(J) = 1 this places the nucleation transition at beta ~ 1.
    U = build_annealing_seeds(A_VV, W_int, actor_texts, dim=VMF_DIM)
    ann = anneal_superparamagnetic(J, U, h_bath=h_bath, dim=VMF_DIM)

    # --- operating-beta vector-spin state (D = 16 vMF) -----------------------
    # Frustration / pull / volatility are evaluated on the vMF state at the
    # operating beta.  Distinct scenes magnetise along different directions on
    # S^{15}, so multi-scene bridges show directional cancellation even though
    # A_VV >= 0 and W_int >= 0 (purely ferromagnetic J).
    betas_arr = np.asarray(ann["betas"], dtype=np.float64)
    i_beta_op = int(np.argmin(np.abs(betas_arr - float(beta))))
    M_op = ann["magnetization_by_beta"][i_beta_op]
    vf = vector_frustration(J, M_op)
    g_pull = vf["g_pull"]            # ||(J M)_i||_2 vector pull norm
    volatility = vf["volatility"]    # sigma_vec: thermal + directional variance
    frustration = vf["frustration"]  # Phi_i on S^{15}
    roles = classify_roles(g_pull, volatility, a_open, chi["reach_out"], frustration=frustration)

    # --- circadian-detrended dynamical diff ----------------------------------
    ghost_edges, live_edges = [], []
    circadian_lock = np.zeros(n, dtype=np.float64)
    if S_v is not None and S_v.ndim == 2 and S_v.shape[0] >= 48:
        dyn = fit_dynamical_couplings_detrended(A_VV, W_int, S_v, J_quench=J)
        ghost_edges = dyn["ghost_mutual_edges"]
        live_edges = dyn["live_driver_edges"]
        circadian_lock = dyn["circadian_lock"]

    # --- nodes ---------------------------------------------------------------
    nodes = []
    for i in range(n):
        nodes.append({
            "i": i,
            "did": visible_dids[i],
            "handle": visible_handles[i],
            "avatar": visible_avatars[i],
            "role": int(roles[i]),
            "role_name": ROLE_NAMES[int(roles[i])],
            "g_abs": _num(abs(g_pull[i])),
            "g_pull": _num(g_pull[i]),
            "volatility": _num(volatility[i]),
            "frustration": _num(frustration[i]),
            "a_open": _num(a_open[i]),
            "m_open": _num(m_open[i]),
            "reach_out": _num(chi["reach_out"][i]),
            "receptivity_in": _num(chi["receptivity_in"][i]),
            "echo_return": _num(chi["echo_return"][i]),
            "echo_ratio": _num(chi["echo_ratio"][i]),
            "hodge_phi": _num(hodge["phi"][i]),
            "curl_energy": _num(hodge["curl_energy"][i]),
            "bath_ratio": _num(bath_ratio[i]),
            "h_bath": _num(h_bath[i]),
            "mag_phase": _num(mag["phase"][i]),
            "circadian_lock": _num(circadian_lock[i]),
        })

    coords = {
        "field_volatility": {
            "x": _vec(np.abs(g_pull)), "y": _vec(volatility),
            "x_label": "Mean Pull |g|", "y_label": "Feed Volatility √Δ",
        },
        "reach_echo": {
            "x": _vec(chi["reach_out"]), "y": _vec(chi["echo_return"]),
            "x_label": "Thermodynamic Reach", "y_label": "Echo Return",
        },
        "hodge": {
            "x": _vec(hodge["phi"]), "y": _vec(hodge["curl_energy"]),
            "x_label": "Hierarchy φ", "y_label": "Cyclic Curl",
        },
        "mag_lap": {
            "x": _vec(mag["psi_re"]), "y": _vec(mag["psi_im"]),
            "x_label": "Re ψ₁ (U(1) magnetic Laplacian)", "y_label": "Im ψ₁",
        },
        "pca_baseline": {
            "x": _vec(pca[:, 0]) if n and pca.shape[1] > 0 else [],
            "y": _vec(pca[:, 1]) if n and pca.shape[1] > 1 else [],
            "x_label": "Mutual-PCA PC1", "y_label": "Mutual-PCA PC2",
        },
    }

    annealing = {
        "betas": [_num(b, 3) for b in ann["betas"]],
        "order_Q": _vec(ann["order_Q"], 5),
        "chi_coll": _vec(ann["chi_coll"], 5),
        "critical_betas": [_num(b, 3) for b in ann["critical_betas"]],
        "domains_by_beta": [[int(x) for x in lab] for lab in ann["domains_by_beta"]],
        "q_by_beta": [[_num(v, 3) for v in q] for q in ann["q_by_beta"]],
        "n_domains_by_beta": [count_domains(lab) for lab in ann["domains_by_beta"]],
    }

    hub_order = bath["hub_order"][:20] if bath["hub_order"].size else np.zeros(0, dtype=int)
    top_bath_hubs = []
    for k in hub_order:
        k = int(k)
        count = int(A_VH[:, k].sum()) if A_VH.shape[1] else 0
        if count <= 0:
            continue
        top_bath_hubs.append({
            "did": bath_dids[k] if k < len(bath_dids) else f"bath-{k}",
            "handle": bath_handles[k] if k < len(bath_handles) else f"bath-{k}",
            "count": count,
            "is_shell": bool(bath_is_shell[k]) if k < bath_is_shell.size else False,
        })

    couplings = {
        "J_quench": [[_num(v, 5) for v in row] for row in J] if n else [],
        "h_bath": _vec(h_bath),
        "ghost_mutual_edges": [{"i": int(e["i"]), "j": int(e["j"]), "delta": _num(e["delta"], 4)}
                               for e in ghost_edges],
        "live_driver_edges": [{"i": int(e["i"]), "j": int(e["j"]), "delta": _num(e["delta"], 4)}
                              for e in live_edges],
    }

    meta = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "mode": meta_in.get("mode", "demo"),
        "labeler": meta_in.get("labeler"),
        "handle": meta_in.get("handle"),
        "visible_labels": meta_in.get("visible_labels"),
        "shell_labels": meta_in.get("shell_labels"),
        "beta": _num(beta, 3),
        "n_visible": int(n),
        "n_bath": int(A_VH.shape[1]),
        "n_bath_shell": int(bath_is_shell.sum()) if bath_is_shell.size else 0,
        "focal_index": focal_index,
        "endogenous_coherence_ratio": _num(endo_ratio, 5),
        "sigma_hk_total": _num(ent["sigma_hk_total"], 6),
        "bifurcation_flag": bool(chi["bifurcation_flag"]),
        "rho_T": _num(chi["rho_T"], 5),
        "cyclic_ratio": _num(hodge["cyclic_ratio"], 5),
        "n_critical_betas": len(ann["critical_betas"]),
        "calibration_version": "0.2.1",
        "operating_state_beta": _num(betas_arr[i_beta_op], 3),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": meta_in,
    }

    return {
        "meta": meta,
        "nodes": nodes,
        "coords": coords,
        "annealing": annealing,
        "top_bath_hubs": top_bath_hubs,
        "couplings": couplings,
    }


REQUIRED_KEYS = ("meta", "nodes", "coords", "annealing", "top_bath_hubs", "couplings")
REQUIRED_COORDS = ("field_volatility", "reach_echo", "hodge", "mag_lap", "pca_baseline")


def validate_bundle(bundle):
    """Raise ValueError if the bundle is missing required structure or has non-finite numbers."""
    for k in REQUIRED_KEYS:
        if k not in bundle:
            raise ValueError(f"bundle missing required key: {k}")
    for k in REQUIRED_COORDS:
        if k not in bundle["coords"]:
            raise ValueError(f"bundle.coords missing required plane: {k}")
        plane = bundle["coords"][k]
        if "x" not in plane or "y" not in plane:
            raise ValueError(f"coords plane {k} missing x/y")
        if len(plane["x"]) != len(bundle["nodes"]) or len(plane["y"]) != len(bundle["nodes"]):
            raise ValueError(f"coords plane {k} length mismatch")
    for key in ("betas", "order_Q", "chi_coll", "domains_by_beta"):
        if key not in bundle["annealing"]:
            raise ValueError(f"annealing missing {key}")
    for key in ("J_quench", "h_bath", "ghost_mutual_edges", "live_driver_edges"):
        if key not in bundle["couplings"]:
            raise ValueError(f"couplings missing {key}")

    def check_finite(obj, path="bundle"):
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ValueError(f"non-finite float at {path}")
        elif isinstance(obj, dict):
            for kk, vv in obj.items():
                check_finite(vv, f"{path}.{kk}")
        elif isinstance(obj, list):
            for idx, vv in enumerate(obj):
                check_finite(vv, f"{path}[{idx}]")

    check_finite(bundle)
    return True


def write_bundle(bundle, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return path.stat().st_size
