# `IMPLEMENTATION_PLAN.md` — 7-Phase Build Roadmap & STEM Pitfall Guardrails

Follow these 7 phases sequentially. Do **not** advance to the next phase until the current phase's verification gate passes cleanly.

---

## Common STEM Pitfalls to Avoid (Read Before Writing Any Code)

1. **DO NOT transpose `A_VV`, `W_int`, or `J`:**
   `J[i, j]` is ALWAYS causal drive from `j` (column) into `i` (row). When `i` follows `j`, `i` reads `j`'s posts, so `A_VV[i, j] = 1`. In `reach_out`, sum over rows (`axis=0`) for driver `j`; in `receptivity_in`, sum over columns (`axis=1`) for receiver `i`.
2. **DO NOT drop the Stein-lemma Onsager term in `chi_mf`:**
   `T = (beta * a)[:, None] * J` alone is WRONG whenever `m != 0` because `Delta_i(m)` depends on `m_j^2`. You MUST include `+ (2.0 * (beta ** 2) * c)[:, None] * (J * J) * m[None, :]`. Test 2 catches this immediately.
3. **DO NOT use an unweighted binary support Laplacian in Helmholtz–Hodge:**
   Building `L0` from `(|J| + |J.T|) > 1e-8` shatters under dense estimation noise. Weight `L_W` by `W = 0.5 * (|J| + |J.T|)` and verify sign of divergence `b = np.sum(W * Y.T, axis=1)` so broadcasters get `phi > 0` and sinks get `phi < 0`. Test 1 and Test 5 enforce both.
4. **DO NOT call SciPy `iv` for `bessel_ratio_vmf`:**
   `scipy.special.iv` overflows at large $\kappa$ and adds an unnecessary dependency. Use the 28-step backward continued fraction from `SPEC.md` Section 4.4.
5. **DO NOT use deprecated `/links` on Constellation or unchunked `did=` lists:**
   Always call `/xrpc/blue.microcosm.links.getBacklinks` and chunk repeatable `did=` parameters to 25 DIDs per HTTP request.

---

## Phase 1: Package Skeleton & Planted Synthetic Benchmark
* **Files:** `pyproject.toml`, `.gitignore`, `askim_atlas/__init__.py`, `askim_atlas/synthetic.py`
* **Tasks:**
  * Configure `setuptools` package with `numpy>=1.26` core dependency, `pytest>=8.0` dev extra, optional `jax` extra, and `askim-atlas = "askim_atlas.cli:main"` script entrypoint.
  * Implement `synthetic.py`:
    1. Small deterministic toy graphs (2-node follower, 4-node DAG, 4-node mutual clique, 3-cycle, 3-clique + 4-bridge block model, uncoupled circadian spins).
    2. Full PoC benchmark (`build_simcluster_poc_synthetic(n_vis=229, n_shell=308, n_outer=600)`): dense asymmetric core with broadcast hierarchy + cyclic sub-communities + oscillating shell/outer bath + synchronous Glauber trajectory `S_v`.
* **Gate 1:** `pip install -e .` succeeds; synthetic generators produce deterministic shapes and finite arrays.

---

## Phase 2: Coupling Calibration, Bath Fields & Circadian-Detrended `J_dyn`
* **Files:** `askim_atlas/couplings.py`
* **Tasks:**
  * Implement `build_quenched_couplings` ($\gamma = 0.5$ sink scaling + $\lambda_{\text{ref}}$ normalization so $\beta_c = 1.0$).
  * Implement `compute_bath_fields` (`h_bath`, `bath_ratio`, `top_bath_hubs`, graceful `N_H == 0` handling).
  * Implement `fit_dynamical_couplings_detrended` (graph-masked ridge regression with platform common-mode wave `c(t)`, Ghost Mutuals & Live Drivers ranking).
* **Gate 2:** Pass `test_circadian_detrending_rejects_spurious_synchrony` and verify $\max(\rho(J_{\text{quench}}), \lambda_{\max}(J_{\text{quench}}^+)) = 1.0 \pm 10^{-6}$.

---

## Phase 3: Mean-Field Physics Engine (`mft.py`)
* **Files:** `askim_atlas/mft.py`
* **Tasks:**
  * Implement 31-point Gauss–Hermite `gaussian_tanh_moments(mu, var)` returning `(m, a, c)`.
  * Implement `solve_gaussian_mft` with automatic symmetry-breaking seed when `||h||_inf < 1e-6`.
  * Implement `compute_susceptibility_resolvent` with Stein-TAP Jacobian, `rho_T >= 0.98` spectral guard, `bare_chi`, `echo_return`, `echo_ratio`, `reach_out`, `receptivity_in`.
  * Implement role taxonomy (`Frozen Core`, `Critical Amplifier`, `Frustrated Broker`, `Paramagnetic Independent`), open-bath demagnetization (`endogenous_coherence_ratio`), and housekeeping entropy production proxy (`sigma_hk`).
  * Implement `bessel_ratio_vmf` and deterministic $S^{15}$ (`D = 16`) superparamagnetic $\beta$-annealing (`betas`, `order_Q`, `chi_coll`, `critical_betas`, `domains_by_beta`).
* **Gate 3:** Pass `test_resolvent_matches_finite_difference_jacobian`, `test_echo_return_positive_on_mutual_clique_and_zero_on_dag`, `test_detailed_balance_zero_housekeeping_entropy`, and `test_vmf_bessel_ratio_limits_and_superparamagnetic_nucleation`.

---

## Phase 4: Directed Spectral Geometry (`geometry.py`)
* **Files:** `askim_atlas/geometry.py`
* **Tasks:**
  * Implement magnitude-weighted Helmholtz–Hodge decomposition (`helmholtz_hodge_coords`).
  * Implement U(1) Magnetic Laplacian (`magnetic_laplacian_coords`, gauge-fixed global phase).
  * Implement `mutual_pca_baseline` for direct visual comparison.
* **Gate 4:** Pass `test_causal_direction_and_no_transpose_bug` and `test_weighted_hodge_orthogonality_and_noise_stability`.

---

## Phase 5: ATProto Labeler, Ego Handle & Constellation Ingestion (`ingest.py`)
* **Files:** `askim_atlas/ingest.py`
* **Tasks:**
  * Implement `HttpJsonClient` (backoff, retry, polite rate limit), `resolve_handle`, `resolve_labeler_endpoint`, and `decode_tid_timestamp`.
  * Implement `ConstellationClient` (`/xrpc/blue.microcosm.links.getBacklinks`, 25-DID chunking, `reverse=true` + `since_ts` TID early cutoff).
  * Implement `ingest_labeler` (chronological replay, negations, expirations, `--as-of`, `visible_dids` vs. `bath_dids` + `bath_is_shell`).
  * Implement `ingest_ego` (`focal_did` at index 0, candidate scoring, automatic 2-hop shared bath induction).
  * Implement `.npz` dataset save/load helpers.
* **Gate 5:** Pass `test_offline_atproto_labeler_tid_and_ego_partition` (100% offline via mocked HTTP transport).

---

## Phase 6: Bundle Exporter, CLI & Zero-Backend Static Web Microscope
* **Files:** `askim_atlas/export.py`, `askim_atlas/cli.py`, `web/index.html`
* **Tasks:**
  * Implement `export.py` producing validated `web/bundle.json` matching `SPEC.md` Section 5.1.
  * Implement `cli.py` subcommands: `ingest-labeler`, `ingest-ego`, `analyze`, `demo`, `serve`.
  * Build `web/index.html` (dark scientific aesthetic, responsive Canvas2D/HiDPI rendering):
    * 5 coordinate views (`Field–Volatility`, `Reach–Echo`, `Hodge Hierarchy–Curl`, `Magnetic Laplacian`, `Mutual-PCA` with optional tethered avatar declutter).
    * 5 node color modes (`Role`, `Live Spin m(t)`, `Superparamagnetic Domain(β)`, `Frustration Φ`, `Bath Ratio`).
    * Interactive $\beta$ slider + $\chi_{\text{coll}}(\beta)$ phase-transition sparkline + handle search box.
    * Live 60fps kinetic TAP quench sandbox (Click `+1`, Shift+Click `-1`), External Bath toggle showing $\mathcal{R}_{\text{endo}}$ and `top_bath_hubs`, animated $J^-$ current particles, Ghost Mutual / Live Driver arcs, and plain-English hover tooltips sourced from `SCIENCE_FOR_HUMANS.md`.
* **Gate 6:** `askim-atlas demo --out web/bundle.json` generates a valid bundle (< 3 MB) with all required keys and finite floats.

---

## Phase 7: End-to-End Verification & Polish
* **Files:** `tests/test_physics_invariants.py`, `README.md`
* **Tasks:**
  * Run full test suite (`pytest -v` or `python -m unittest -v`): all 8 physics & ingestion invariant tests MUST pass.
  * Run `askim-atlas demo --out web/bundle.json` so the repository ships with a working pre-populated bundle out of the box.
  * Verify `web/index.html` has zero broken DOM IDs, zero external CDN dependencies that break offline/static hosting, and clean `wisp.place` static folder compatibility.
