# `KICKOFF.md` — Coding Agent Kickoff Prompt

Copy and paste the prompt block below into your coding agent (Claude Code, Codex CLI, Antigravity, or Goose) from the root directory containing these `.md` files.

---

```markdown
You are building `askim-atlas`, a Quenched & Kinetic Mean-Field Theory (MFT) social network analysis CLI and zero-backend static web microscope for Bluesky / ATProto networks.

### 1. Read the Documentation Hierarchy First
Before writing any code, read the Markdown files in this repository in the following order:
1. `PURPOSE_AND_CORE_IDEA.md` — Understand why we are replacing Mutual-PCA and k-means with open-system Mean-Field Theory (supporting both `@mods.ver.ooo`'s `simcluster`/`simfriends` labeler community PoC and `--handle` personal ego-networks).
2. `SPEC.md` — Treat this as strict engineering and mathematical law. Every matrix index direction, formula, spectral normalization, JSON field, CLI flag, and unit test is pre-derived here.
3. `IMPLEMENTATION_PLAN.md` — Follow this 7-phase build order and read the "Common STEM Pitfalls to Avoid" checklist carefully before coding.
4. `PHYSICS_AND_MATH.md` — Reference whenever you need context on the Stein-lemma susceptibility Jacobian, vMF Bessel backward continued fraction, weighted Helmholtz–Hodge Poisson equation, or circadian-detrended regression.
5. `SCIENCE_FOR_HUMANS.md` — Use its plain-English definitions and quadrant descriptions for UI labels, inspector panels, and tooltips in `web/index.html` so everyday Bluesky users can read the physics intuitively.

### 2. Non-Negotiable Physics & Architecture Rules
- **Row-Receiver / Column-Driver Convention (`M[i, j]` = pull FROM `j` INTO `i`):** When account `i` follows account `j` (or replies to/quotes `j`), set `A_VV[i, j] = 1.0` (`W_int[i, j] += w`). Never transpose this convention in Python or JavaScript.
- **Exact Stein-Lemma Onsager Jacobian:** In `compute_susceptibility_resolvent`, include the exact `+ 2 * beta^2 * c_i * J_ij^2 * m_j` derivative term so `chi_mf` agrees with central finite differences to `< 1e-4`.
- **Magnitude-Weighted Helmholtz–Hodge:** Weight the Hodge Laplacian by `W = 0.5 * (|J| + |J.T|)` (never an unweighted binary threshold) and orient divergence `b` so net drivers/broadcasters have higher `phi` than receivers/sinks.
- **Zero-Backend Static Web Viewer (`web/`):** `web/index.html` + `web/bundle.json` must work as pure static files (zero bundler required, zero runtime Python backend) so `web/` deploys directly to `wisp.place` or GitHub Pages.

### 3. Execution Instructions
Execute Phases 1 through 7 in `IMPLEMENTATION_PLAN.md`:
1. Implement the full `askim_atlas` Python package (`synthetic.py`, `couplings.py`, `mft.py`, `geometry.py`, `ingest.py`, `export.py`, `cli.py`), `pyproject.toml`, `web/index.html`, and `tests/test_physics_invariants.py`.
2. Run all 8 mandatory tests in `tests/test_physics_invariants.py`. If any test fails, fix the underlying implementation bug — NEVER weaken test assertions, loosen tolerances, or stub out math.
3. Run `askim-atlas demo --out web/bundle.json` to populate a complete synthetic `simcluster` + `simfriends` + outer-bath static bundle and verify the bundle schema and file size.
4. Smoke-test `web/index.html` over local HTTP (or headless browser if available) to confirm all 5 coordinate planes, 5 color modes, beta-annealing phase scrubber, bath-decoupling toggle, handle search, and 60fps kinetic TAP quench clicks execute with zero JS console errors.
5. Keep all existing documentation `.md` files intact and update `README.md` only if needed to reflect exact verified CLI flags.

```
