# `SPEC.md` — Engineering & Physics Implementation Specification for `askim-atlas`

## 1. System Overview & Non-Negotiable Conventions

`askim-atlas` is a Python `>=3.10` analysis CLI paired with a zero-backend static HTML/JS/Canvas viewer (`web/` deployable directly to `wisp.place` or GitHub Pages). It computes and visualizes **Quenched & Kinetic Mean-Field Theory (MFT)** observables on Bluesky / ATProto networks in two modes:
1. **Labeler Mode (`askim-atlas ingest-labeler`):** Community proof-of-concept targeting `@mods.ver.ooo` (`simcluster` as Visible System $V$, `simfriends` as near-shell bath $H_{\text{shell}}$, and remaining labeled accounts as outer bath $H_{\text{outer}}$) or any ATProto labeler.
2. **Ego Mode (`askim-atlas ingest-ego`):** Personal microscope targeting `--handle <actor>` ($V$ = focal user + top structural/conversational neighborhood; $H$ = automatically induced 2-hop shared external hubs).

### 1.1 Mandatory Index & Sign Convention (CRITICAL — DO NOT TRANSPOSE)
Every adjacency, interaction, coupling, and Jacobian matrix in Python and JavaScript MUST obey the **Row-Receiver / Column-Driver** convention:
* **`M[i, j]` always represents causal pull FROM account `j` (driver / source) INTO account `i` (receiver / target).**
* **Follow rule:** If `i` follows `j` (`i` sees `j` in `i`'s timeline), set `A_VV[i, j] = 1.0`. Do NOT set `A_VV[j, i] = 1.0` unless `j` also follows `i`.
* **Interaction rule:** If `i` replies to, quotes, reposts, mentions, or likes a post authored by `j`, increment `W_int[i, j] += weight`.
* **Zero diagonal:** `A_VV[i, i] = 0`, `W_int[i, i] = 0`, `J[i, i] = 0`.
* **Two-node litmus test:** If Alice (`0`) follows Bob (`1`) and Bob follows nobody:
  * `J[0, 1] > 0` and `J[1, 0] == 0`.
  * `reach_out[1] > 0`, `reach_out[0] == 0`; `receptivity_in[0] > 0`, `receptivity_in[1] == 0`.
  * `hodge_phi[1] > hodge_phi[0]`, `echo_return == [0, 0]`, `curl_energy == [0, 0]`.

### 1.2 Precision & Constants
Run physics/spectral solvers in `np.float64`; round/cast only during export (`export.py`):
* `EPS = 1e-12`
* `RESOLVENT_MAX_RHO = 0.98`

---

## 2. ATProto & Constellation Ingestion (`askim_atlas/ingest.py`)

Use `urllib.request` with `User-Agent: askim-atlas/0.2`, polite delay (`default 0.04s`), and exponential backoff (`0.6s, 1.2s, 2.4s, 4.8s`) on HTTP `429, 500, 502, 503, 504`.

### 2.1 Protocol Primitives
1. **Handle Resolution:** Pass through `did:*`; else `GET https://public.api.bsky.app/xrpc/com.atproto.identity.resolveHandle?handle={handle}` $\to$ `did`.
2. **Labeler Endpoint Discovery:**
   * `did:plc:*` $\to$ `GET https://plc.directory/{did}`.
   * `did:web:*` $\to$ `GET https://{host_path}/.well-known/did.json`.
   * Find `service` entry with `id.endswith("#atproto_labeler")` or `type == "AtprotoLabeler"` $\to$ `serviceEndpoint.rstrip("/")`.
3. **Zero-Roundtrip TID Timestamp Decoder (`decode_tid_timestamp(rkey: str) -> float | None`):**
   * Alphabet: `"234567abcdefghijklmnopqrstuvwxyz"`.
   * Must be length `13`, all chars in alphabet, top bit `(val >> 63) == 0`. Return `(val >> 10) / 1_000_000.0` (UTC Unix seconds); return `None` on invalid keys like `"self"`.
4. **Microcosm Constellation XRPC Client (`https://constellation.microcosm.blue`):**
   * Endpoint: `GET /xrpc/blue.microcosm.links.getBacklinks` (do NOT use deprecated `/links`).
   * Query params: `subject`, `source`, `limit=100`, `reverse=true` (when `since_ts` is used), optional `cursor`, repeatable `did={did}`.
   * **Chunking:** Split `dids` filters into batches of **25 DIDs per request** to avoid HTTP 414 URI length errors.
   * **Early stop:** When `reverse=true` and `since_ts` is set, decode each record's `rkey` via `decode_tid_timestamp`; stop paginating that chunk once `ts < since_ts`.
   * Canonical `source` values:
     * `"follow"`: `"app.bsky.graph.follow:subject"`
     * `"reply"`: `"app.bsky.feed.post:reply.parent.uri"`
     * `"quote"`: `"app.bsky.feed.post:embed.record.uri"`
     * `"repost"`: `"app.bsky.feed.repost:subject.uri"`
     * `"like"`: `"app.bsky.feed.like:subject.uri"`
     * `"mention"`: `"app.bsky.feed.post:facets[app.bsky.richtext.facet#mention].did"`

### 2.2 Mode 1 — Labeler Ingestion (`ingest_labeler`)
1. Paginate `GET {endpoint}/xrpc/com.atproto.label.queryLabels` with `sources={labeler_did}`, `uriPatterns=*` (fallback to `uriPatterns=did:*` on HTTP 400), `limit=250`, `cursor`.
2. Replay account labels (`uri.startswith("did:")`) sorted by `(parse_iso(cts), 1 if neg else 0)`. Respect optional `--as-of` cutoff and `exp` expiration timestamps; apply `neg: True` removals.
3. Partition active account DIDs:
   * `visible_dids` ($V$): sorted DIDs having at least one label in `--visible-label` (repeatable flag, e.g., `--visible-label simcluster`).
   * `bath_dids` ($H$): sorted remaining labeled DIDs not in $V$. Record boolean array `bath_is_shell` (`True` if DID carries any label in `--shell-label`, e.g., `simfriends`).

### 2.3 Mode 2 — Personal Ego Ingestion (`ingest_ego`)
1. Resolve `focal_did = resolve_handle(handle)`.
2. Fetch `focal_did` outgoing follows $F_{\text{out}}$ (`getFollows`, up to 2,000) and incoming followers $F_{\text{in}}$ (`getFollowers`, up to 2,000).
3. Fetch up to 80 recent posts by `focal_did` in `[t_start, t_end]` (`getAuthorFeed`); accumulate direct outgoing reply/quote target counts and incoming Constellation backlink counts (`reply`, `quote`, `repost`, `mention`) into `n_int[did]`.
4. Rank candidates $c \neq \text{focal\_did}$ by:
   `score(c) = 3.0*(c in F_out and c in F_in) + 1.5*(c in F_out) + 0.75*(c in F_in) + 2.0*log(1 + n_int[c])`.
5. Set `visible_dids = [focal_did] + top_(max_visible - 1)_candidates` (`focal_index = 0`).
6. Scan `getFollows` for all $i \in V$: populate `A_VV[i, j] = 1.0` for $j \in V \setminus \{i\}$ and count external targets $k \notin V$. Retain external DIDs followed by `>= min_bath_shared` (default `3`) visible accounts (up to `max_bath = 2000`) as `bath_dids` ($H$), populate `A_VH`, and flag top 15% of `bath_dids` by visible-follower count as `bath_is_shell = True`.

### 2.4 Shared Graph, Interaction & Dataset Artifact (`dataset.npz`)
* Batch-fetch `app.bsky.actor.getProfiles` (chunks of 25) for all `visible_dids` and top 50 `bath_dids` by `A_VH.sum(axis=0)`.
* When `--hours > 0`: for each $j \in V$, pull up to `max_posts = 30` posts in `[t_start, t_end]`, store concatenated bio + post text in `actor_texts[j]` (cap 2,000 chars), query Constellation backlinks filtered to `visible_dids` (`reply=1.0`, `quote=1.0`, `repost=0.5`, `like=0.2`, `mention=0.75`), increment `W_int[i, j]`, and bin timestamped events into `S_v` of shape `(T_bins, N_V)` with values in `{-1.0, +1.0}`.
* Save compressed `.npz` containing `A_VV`, `A_VH`, `bath_is_shell`, `W_int`, optional `S_v`, `visible_dids`, `bath_dids`, `focal_index`, and JSON metadata string `meta_json`.

---

## 3. Coupling Calibration & Dynamical Diff (`askim_atlas/couplings.py`)

### 3.1 Quenched Coupling `J_quench` ($\beta_c = 1$ Normalized)
1. `J_tilde = alpha_follow * A_VV + alpha_int * np.log1p(W_int)` with `alpha_follow = 1.0`, `alpha_int = 0.6`, zero diagonal.
2. Row degree normalization (`gamma = 0.5`): `d_in = J_tilde.sum(axis=1)`; `J_hat = J_tilde / np.maximum(d_in, 1.0)[:, None] ** gamma`.
3. Spectral reference: `J_sym = 0.5 * (J_hat + J_hat.T)`; `lam_sym = float(np.linalg.eigvalsh(J_sym)[-1])`; `rho = float(np.max(np.abs(np.linalg.eigvals(J_hat))))`; `lam_ref = max(rho, lam_sym, 1e-6)`.
4. `J_quench = J_hat / lam_ref`.

### 3.2 External Bath Drive `h_bath`
1. `w_bath = np.where(bath_is_shell, 1.0, 0.5)` (handle `N_H == 0` gracefully with zeros).
2. `denom = np.maximum(d_in + A_VH.sum(axis=1), 1.0) ** gamma`.
3. `h_raw = (A_VH @ w_bath) / denom`.
4. `scale = max(float(np.percentile(h_raw, 95)), 1e-6)` if `h_raw.size` and `np.any(h_raw > 0)` else `1.0`.
5. `h_bath = 0.35 * (h_raw / scale)`.
6. `bath_ratio = A_VH.sum(axis=1) / np.maximum(A_VV.sum(axis=1) + A_VH.sum(axis=1), 1.0)`.

### 3.3 Graph-Masked Circadian-Detrended `J_dyn` (When `S_v` has `T >= 48`)
1. `c_wave = S_v.mean(axis=1)` (shape `(T,)`).
2. For each receiver `i`:
   * `nbrs = np.where((A_VV[i] > 0) | (W_int[i] > 0))[0]`; exclude `i`. If empty, continue.
   * Build `X = np.column_stack([S_v[:-1, nbrs], c_wave[1:], np.ones(T - 1)])`, target `y = S_v[1:, i]`.
   * Ridge penalty diagonal `P = np.diag([0.05 * (T - 1)] * (len(nbrs) + 1) + [0.0])`.
   * Solve `w = np.linalg.solve(X.T @ X + P, X.T @ y)`.
   * Set `m_bar = float(np.mean(y))`; `J_dyn_raw[i, nbrs] = w[:len(nbrs)] / max(1.0 - m_bar * m_bar, 0.05)`; `circadian_lock[i] = w[len(nbrs)]`.
3. Normalize `J_dyn = J_dyn_raw / max(rho(J_dyn_raw), 1e-6)` (if nonzero) and compute `delta_J = J_dyn - J_quench`:
   * Top **Ghost Mutuals**: mutual follow pairs `(A_VV[i,j] > 0 and A_VV[j,i] > 0)` with most negative `delta_J[i, j]`.
   * Top **Live Drivers**: pairs `(i, j)` with largest positive `delta_J[i, j]`.

---

## 4. Mean-Field Physics & Spectral Geometry (`askim_atlas/mft.py`, `askim_atlas/geometry.py`)

### 4.1 Exact Gaussian MFT Solver (`solve_gaussian_mft`)
* Precompute 31-point Gauss–Hermite quadrature: `_t, _w = np.polynomial.hermite.hermgauss(31)`; `GH_Z = np.sqrt(2.0) * _t`; `GH_W = _w / np.sqrt(np.pi)`.
* `gaussian_tanh_moments(mu, var)` returns `(m, a, c)`:
  * `th = np.tanh(mu[:, None] + np.sqrt(np.maximum(var, 0.0))[:, None] * GH_Z[None, :])`
  * `sech2 = 1.0 - th * th`
  * `m = (th * GH_W).sum(axis=-1)`
  * `a = (sech2 * GH_W).sum(axis=-1)`
  * `c = (th * sech2 * GH_W).sum(axis=-1)`
* Symmetry-breaking seed: if `np.max(np.abs(h)) < 1e-6`, add `1e-3 * v1` where `v1` is the top eigenvector of `0.5*(J + J.T)` oriented with `v1.sum() >= 0` and `max(abs(v1)) == 1`.
* Fixed-point loop (`max_iter = 200`, `mix = 0.5`, `tol = 1e-7`):
  * `g = J @ m`; `Delta = (J * J) @ np.maximum(1.0 - m * m, 0.0)`
  * `m_hat, a, c = gaussian_tanh_moments(beta * (h_eff + g), (beta ** 2) * Delta)`
  * `m_next = (1.0 - mix) * m + mix * m_hat`

### 4.2 Exact Stein-TAP Susceptibility Resolvent (`compute_susceptibility_resolvent`)
1. Exact Jacobian:
   `T = (beta * a)[:, None] * J + (2.0 * (beta ** 2) * c)[:, None] * (J * J) * m[None, :]`.
2. Spectral guard: `rho_T = float(np.max(np.abs(np.linalg.eigvals(T))))` (0.0 if `N == 0`). If `rho_T >= 0.98`, set `T_reg = (0.98 / rho_T) * T` and `bifurcation_flag = True`; else `T_reg = T`, `bifurcation_flag = False`.
3. Solve `chi_mf = np.linalg.solve(np.eye(N) - T_reg, np.diag(beta * a))`.
4. Observables:
   * `bare_chi = beta * a`
   * `echo_return = np.diag(chi_mf) - bare_chi`
   * `echo_ratio = np.diag(chi_mf) / np.maximum(bare_chi, 1e-12)`
   * `reach_out = np.sum(np.abs(chi_mf), axis=0) - np.abs(np.diag(chi_mf))`
   * `receptivity_in = np.sum(np.abs(chi_mf), axis=1) - np.abs(np.diag(chi_mf))`

### 4.3 Frustration, Roles, Open-Bath Ratio & Entropy Production
* `g_pull = J @ m_open`; `volatility = np.sqrt(np.maximum((J * J) @ (1.0 - m_open ** 2), 0.0))`
* `frustration = volatility / (np.abs(g_pull) + volatility + 1e-6)`
* 4-Role classification (`0=Frozen Core`, `1=Critical Amplifier`, `2=Frustrated Broker`, `3=Paramagnetic Independent`):
  * Evaluate in priority order:
    1. If `frustration[i] >= 0.60 and volatility[i] >= median(volatility)` $\to$ `2` (*Frustrated Broker*)
    2. Else if `abs(g_pull[i]) >= median(abs(g_pull)) and a_open[i] < median(a_open)` $\to$ `0` (*Frozen Core*)
    3. Else if `a_open[i] >= median(a_open) and reach_out[i] >= median(reach_out)` $\to$ `1` (*Critical Amplifier*)
    4. Else $\to$ `3` (*Paramagnetic Independent*)
* Open-bath coherence: solve `m_open` (`h = h_bath`) and `m_isolated` (`h = 0`); `endogenous_coherence_ratio = norm(m_isolated) / max(norm(m_open), 1e-6)`.
* Housekeeping entropy production proxy: `D1 = T @ np.diag(1.0 - m_open ** 2)`; `J_anti = 0.5 * (J - J.T)`; `D_anti = 0.5 * (D1 - D1.T)`; `edge_ep = 2 * beta * J_anti * D_anti`; `sigma_hk_node = edge_ep.sum(axis=1)`.

### 4.4 Deterministic Superparamagnetic $\beta$-Annealing on $S^{D-1}$ (`D = 16`)
* Backward continued fraction `bessel_ratio_vmf(kappa, dim=16, depth=28)` for $I_{D/2}(\kappa)/I_{D/2-1}(\kappa)$.
* Build deterministic unit seeds `U` `(N, 16)` from leading nontrivial normalized symmetric Laplacian eigenvectors (concatenated with hashed 3-gram TF-IDF SVD features when `actor_texts` exist), L2-normalized per row.
* Sweep `betas = np.round(np.linspace(0.10, 2.50, 25), 3)` with `H_pin = 0.03 * U` and `H_bath = h_bath[:, None] * u_bath[None, :]` (where `u_bath` is L2-normalized `(h_bath[:, None] * U).sum(axis=0)`).
* At each $\beta_m$, run 60 damped vMF steps (`mix = 0.6`): `Theta = beta_m * (H_pin + H_bath + J @ M)`.
* Compute `q = norm(M, axis=1)`, `Q[m] = mean(q ** 2)`, `chi_coll = np.gradient(Q, betas)`, and local maxima `critical_betas`.
* Extract domains at each $\beta_m$: nodes with `q[i] < 0.22` get `-1` (paramagnetic gas). Connect active nodes `(q >= 0.22)` where `(abs(J[i,j]) + abs(J[j,i]) > 0)` and cosine similarity `(M[i] @ M[j]) / (q[i]*q[j]) >= 0.82`; connected components of size `>= 2` get IDs `0, 1, ...` ordered by descending size; singletons get `-1`.

### 4.5 Weighted Helmholtz–Hodge, Magnetic Laplacian & Mutual-PCA
1. **Weighted Hodge (`helmholtz_hodge_coords`):**
   * `W = 0.5 * (np.abs(J) + np.abs(J.T))`; `np.fill_diagonal(W, 0.0)`.
   * `Y = (J - J.T) / (np.abs(J) + np.abs(J.T) + 1e-12)`.
   * `L_W = np.diag(W.sum(axis=1)) - W`.
   * `b = np.sum(W * Y.T, axis=1)` *(equals `0.5 * np.sum(J.T - J, axis=1)`, positive for net drivers!)*.
   * Solve `phi = np.linalg.pinv(L_W, rcond=1e-10) @ b`; zero-mean `phi` within each connected component of `W > 0`.
   * `Y_grad = phi[None, :] - phi[:, None]`; `Y_cyc = np.where(W > 0, Y - Y_grad, 0.0)`.
   * `curl_energy = np.sqrt(np.sum(W * (Y_cyc ** 2), axis=1))`.
   * `cyclic_ratio = float(np.sqrt(np.sum(W * Y_cyc ** 2) / max(np.sum(W * Y ** 2), 1e-12)))`.
2. **Magnetic Laplacian (`magnetic_laplacian_coords`, `q = 0.15`):**
   * `Theta = 2.0 * np.pi * q * Y`; `deg = W.sum(axis=1)`; `inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)`.
   * `L_q = np.eye(N, dtype=np.complex128) - (inv_sqrt_d[:, None] * (W * np.exp(1j * Theta))) * inv_sqrt_d[None, :]`.
   * `evals, evecs = np.linalg.eigh(L_q)`; take `psi1 = evecs[:, 1]` (or `0` if `N == 1`), rotate global phase by `np.exp(-1j * np.angle(psi1.sum() + 1e-12))`, export `[psi1.real, psi1.imag]` and `np.angle(psi1)`.
3. **Mutual-PCA Baseline (`mutual_pca_baseline`):**
   * `A_mut = ((A_VV > 0) & (A_VV.T > 0)).astype(np.float64)`; column-center; rank-2 SVD `U[:, :2] * S[:2]`.

---

## 5. Static Export Contract (`web/bundle.json`) & Viewer (`web/index.html`)

Export compact JSON (`web/bundle.json`) containing `meta`, `nodes`, `coords` (`field_volatility`, `reach_echo`, `hodge`, `mag_lap`, `pca_baseline`), `annealing`, `top_bath_hubs`, and `couplings` (`J_quench`, `h_bath`, `ghost_mutual_edges`, `live_driver_edges`).

The static viewer (`web/index.html`) MUST run with **zero build tools and zero backend** (`python -m http.server -d web` or static upload to `wisp.place`) and provide:
1. Switcher across all **5 coordinate planes** (`|g|` vs. `√Δ` default, `Reach` vs. `Echo`, `Hodge φ` vs. `Curl`, `Magnetic Laplacian`, `Mutual-PCA` with optional tethered avatar declutter).
2. **Color mode switcher:** Role Taxonomy, Live Spin Magnetization $m_i(t)$, Superparamagnetic Domain at current $\beta$, Frustration $\Phi_i$, or External Bath Ratio.
3. **$\beta$-Annealing Slider + $\chi_{\text{coll}}(\beta)$ Sparkline** with clickable critical-$\beta$ markers.
4. **Live 60fps Kinetic TAP Quench Sandbox:** Click node to clamp $+1$, Shift+Click to clamp $-1$, toggle **"Include External Bath Drive (`h_bath`)"**, toggle **Animated Antisymmetric Currents ($J^-$)**, and toggle **Ghost Mutuals / Live Drivers** overlay, plus a search/filter box to jump straight to any Bluesky handle.

---

## 6. CLI & Mandatory Physics Verification Gates

### 6.1 CLI Subcommands (`askim-atlas`)
* `askim-atlas ingest-labeler --labeler mods.ver.ooo --visible-label simcluster --shell-label simfriends --hours 168 --out data/ver_simcluster.npz`
* `askim-atlas ingest-ego --handle <actor> --max-visible 240 --hours 168 --out data/ego.npz`
* `askim-atlas analyze --dataset data/ver_simcluster.npz --beta 1.15 --out web/bundle.json`
* `askim-atlas demo --out web/bundle.json` *(offline planted 229-core + 308-shell + bath benchmark)*
* `askim-atlas serve --dir web --port 8000`

### 6.2 Mandatory Unit Tests (`tests/test_physics_invariants.py`)
All 8 tests MUST pass without loosening tolerances:
1. `test_causal_direction_and_no_transpose_bug`: 2-node `0` follows `1` (`A_VV=[[0,1],[0,0]]`) $\implies$ `J[0,1]>0`, `J[1,0]==0`, `reach_out[1]>0`, `reach_out[0]==0`, `hodge_phi[1]>hodge_phi[0]`, `echo_return==[0,0]`, `curl_energy<1e-10`.
2. `test_resolvent_matches_finite_difference_jacobian`: 15-node asymmetric graph with nonzero `h_bath` at $\beta=0.85$ $\implies$ analytical `chi_mf` matches central finite-difference `dm*/dh` (`eps=1e-4`, solver `tol=1e-11`) to `< 1e-4` max abs error.
3. `test_echo_return_positive_on_mutual_clique_and_zero_on_dag`: 4-node directed chain has `max(abs(echo_return)) < 1e-9`; 4-node mutual clique at $\beta=0.7$ has `min(echo_return) > 0.05`.
4. `test_detailed_balance_zero_housekeeping_entropy`: Symmetric $J = J^T$ gives `abs(sigma_hk_total) < 1e-10`; directed 3-cycle gives `sigma_hk_total > 0` and `cyclic_ratio > 0.99`.
5. `test_weighted_hodge_orthogonality_and_noise_stability`: `abs(sum(W * Y_grad * Y_cyc)) < 1e-8`, and adding dense $\mathcal{N}(0, 10^{-3})$ noise to off-diagonals preserves `corr(phi_clean, phi_noisy) > 0.98`.
6. `test_vmf_bessel_ratio_limits_and_superparamagnetic_nucleation`: `D=1` matches `tanh` (`rtol=1e-5`), `D=3` matches Langevin `1/tanh(k)-1/k` (`rtol=1e-5`), `kappa=0` returns `0.0` (no `NaN`); planted 3-clique + 4-bridge benchmark yields 0 domains at $\beta=0.10$, 3 domains at intermediate $\beta \in [0.9, 1.4]$, and 1 merged domain at $\beta=2.4$ while bridge nodes score higher frustration than clique cores.
7. `test_circadian_detrending_rejects_spurious_synchrony`: 20 uncoupled spins driven purely by shared sinusoidal wave $h_0(t) = 1.2\sin(2\pi t/48)$ over $T=500$ bins yields `max(abs(J_dyn_raw)) < 0.15` with common-mode detrending vs. `> 0.40` without it.
8. `test_offline_atproto_labeler_tid_and_ego_partition`: Mocked HTTP tests for `decode_tid_timestamp`, labeler chronological negation/expiration replay (`simcluster` vs. `simfriends` vs. outer bath), Constellation 25-DID chunking, and Ego `focal_index == 0` + 2-hop bath induction.

---

## v0.2.1 Calibration Notes

Three calibration fixes surfaced while implementing v0.2 against the synthetic benchmark and the 229-node `simcluster` demo. They supersede the corresponding v0.2 formulas above.

### 1. Spherical $1/D$ susceptibility factor in $S^{D-1}$ vMF annealing (§4.4)

On the unit sphere $S^{D-1}$ the small-$\kappa$ vMF response has slope $\mathcal{A}_D'(0) = 1/D$ (while `couplings.build_quenched_couplings` normalises $J$ to $\rho(J)=1$ for the $D=1$ Ising case). `mft.anneal_superparamagnetic` therefore carries the spherical factor `dim` on the coupling term:

$$\boldsymbol{\Theta}_i = \beta_m \big(\mathbf{H}^{\text{pin}}_i + \mathbf{H}^{\text{bath}}_i + D \, (\mathbf{J}\mathbf{M})_i\big), \qquad D = 16.$$

With this factor the nucleation transition sits at $\beta \approx 1$ for the standard $\rho(J)=1$ quenched coupling. `synthetic.build_clique_bridge_benchmark` reverts to the same $\lambda_{\max}(J)=1$ normalisation (defaults `clique_size=8, w_bridge=0.08`), giving 0 domains at $\beta=0.10$, 3 domains across $\beta \in [1.1, 1.7]$ (includes the $[0.9, 1.4]$ window) and 1 merged domain at $\beta=2.4$. `anneal_superparamagnetic` also returns `magnetization_by_beta` (one $(N, D)$ state per sweep $\beta$).

### 2. Operating-$\beta$ vector-spin frustration (§4.3)

Real ATProto couplings are non-negative ($A_{VV} \ge 0$, $W_{\text{int}} \ge 0 \Rightarrow J_{ij} \ge 0$), so the scalar Ising pull $g_i = \sum_j J_{ij} m_j$ cannot cancel across communities. The exported `g_pull` / `volatility` / `frustration` are therefore evaluated on the $D = 16$ vMF state $\mathbf{M}$ at the operating $\beta$ (the sweep grid point nearest `beta`, stored as `meta.operating_state_beta`), via `mft.vector_frustration`:

$$q_j = \|\mathbf{M}_j\|_2,\qquad \mathbf{G}_i = (\mathbf{J}\mathbf{M})_i,\qquad G^{\max}_i = (\mathbf{J}\mathbf{q})_i,$$

$$\sigma_i^{\text{vec}} = \sqrt{\sum_j J_{ij}^2 (1 - q_j^2) + \max\!\big((G^{\max}_i)^2 - \|\mathbf{G}_i\|_2^2,\, 0\big)},\qquad \Phi_i = \frac{\sigma_i^{\text{vec}}}{\|\mathbf{G}_i\|_2 + \sigma_i^{\text{vec}} + 10^{-6}}.$$

The first term is thermal fluctuation variance; the second is directional (multi-scene) cancellation. The role taxonomy (§4.3) is unchanged and runs on these vector fields. On the purely ferromagnetic 3-clique + 4-bridge benchmark at the operating-$\beta$ state, bridge nodes score $\Phi \ge 0.60$ (Frustrated Broker) while clique cores stay $< 0.50$ (asserted in test 6). Node `g_pull`/`g_abs` are now $\|\mathbf{G}_i\|_2 \ge 0$.

### 3. Recurrent $\beta_c = 1$ anchor and operating $\beta$ (§3.1, §6.1)

`build_quenched_couplings` now sets

$$\lambda_{\text{ref}} = \max\!\big(\rho(\hat{\mathbf{J}}),\, 0.25\,\lambda_{\max}(\hat{\mathbf{J}}^+),\, 10^{-6}\big),$$

so strongly asymmetric graphs with feedback loops keep $\rho(J_{\text{quench}}) = 1.0$ (the v0.2 `lam_sym` denominator pushed $\rho$ below 1 and made isolated cores look subcritical). Pure feed-forward DAGs ($\rho = 0$) stay bounded by the $0.25\lambda_{\text{sym}}$ guard. The default operating `--beta` for `analyze`, `demo` and `analyze_dataset` moves from $1.15$ to $1.25$.

Bundle additions: `meta.calibration_version = "0.2.1"` and `meta.operating_state_beta`. Package version: `0.2.1`.
