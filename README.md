# askim-atlas

A Statistical Mechanics & Mean-Field Theory Microscope for Bluesky / ATProto Social Networks.

askim-atlas replaces mutual-only rank-2 PCA maps and fixed-$k$ clustering with Quenched & Kinetic Mean-Field Theory (MFT), superparamagnetic $\beta$-annealing, Stein-TAP susceptibility resolvents, and directed spectral geometry—packaged into a Python CLI that compiles a zero-backend static web viewer (web/ $\to$ wisp.place or GitHub Pages).

Built around two primary workflows:

- **Labeler Community Proof-of-Concept (`ingest-labeler`)**: Map `@mods.ver.ooo`'s `simcluster` (229 accounts at mutual $k$-core depth 62+) as an open spin system coupled to `simfriends` (308 accounts at depth 50+) and 4,000+ outer reservoir accounts—or point at any public ATProto labeler.
- **Personal Handle Microscope (`ingest-ego`)**: Point `--handle you.bsky.social` at any Bluesky account to map the thermodynamic phases, echo return, frustrated bridges, and external bath drivers of your own neighborhood.

## Documentation Guide

| Document | Audience & Purpose |
|---|---|
| `PURPOSE_AND_CORE_IDEA.md` | Why social networks are open, non-equilibrium media, and why Mutual-PCA + $k$-means go blind on dense cores and bridges. |
| `SCIENCE_FOR_HUMANS.md` | Plain-English visual guide to every axis, quadrant, phase transition, echo metric, and bath toggle (no physics PhD required). |
| `PHYSICS_AND_MATH.md` | Full derivations: AKIM, Gaussian MFT, $\beta_c=1$ calibration, Stein-lemma susceptibility $\boldsymbol{\chi}^{\text{MF}}$, $S^{D-1}$ vMF annealing, weighted Hodge, and $L^{(q)}$. |
| `SPEC.md` | Exact engineering contract: causal index rules (J[i,j] = j -> i), ATProto + Constellation XRPC protocols, JSON schema, and 8 invariant tests. |
| `IMPLEMENTATION_PLAN.md` | 7-phase build checklist and STEM pitfall guardrails. |
| `KICKOFF.md` | Copy-paste prompt to hand this repository spec directly to an autonomous coding agent. |

## What You See Instead of PCA & $k$-Means

- **Local-Field & Frustration Plane ($|g_i|$ vs. $\sqrt{\Delta_i}$):** Separates Frozen Core insiders, Critical Amplifiers, Frustrated Multi-Scene Brokers, and Paramagnetic Independents directly in thermodynamic state space.
- **Superparamagnetic $\beta$-Annealing (No $k$-Means Boxes):** Scrub inverse temperature $\beta$ across spikes in collective susceptibility $\chi_{\text{coll}}(\beta)$ to watch communities nucleate, split, and melt organically while unaligned accounts remain a translucent thermal gas.
- **Influence & Echo Return ($\boldsymbol{\chi}^{\text{MF}}$):** Measures multi-hop Thermodynamic Reach (capturing hub saturation above $\beta_c$) alongside Echo-Chamber Self-Reaction ($\chi_{ii}^{\text{MF}} - \beta a_i$: how much of your own perturbation echoes back onto your timeline).
- **Open-System Bath Toggle (`h_bath`):** Decouple external `simfriends` / Bluesky hubs live in the browser to measure the community's Endogenous Coherence Ratio ($\mathcal{R}_{\text{endo}}$).
- **Directed Causal Geometry & Live Quenches:** Switch between Weighted Helmholtz–Hodge (Hierarchy $\phi$ vs. Cyclic Curl), U(1) Magnetic Laplacian Phase, and a Mutual-PCA Baseline, or click any node to clamp its spin ($\pm 1$) and watch 60fps kinetic TAP ripples propagate downstream.

## Quickstart

```bash
# 1. Install package (plus dev test runner)
pip install -e ".[dev]"

# 2. Run the 8 physics & ATProto protocol invariant tests
pytest -v

# 3. Generate the offline synthetic simcluster + simfriends + bath demo bundle
askim-atlas demo --out web/bundle.json

# 4. Open the static web viewer locally at http://127.0.0.1:8000
askim-atlas serve --dir web --port 8000
```

## Live ATProto Workflows

### 1. Map @mods.ver.ooo (`simcluster` + `simfriends` Bath)

```bash
askim-atlas ingest-labeler \
  --labeler mods.ver.ooo \
  --visible-label simcluster \
  --shell-label simcluster-friends \
  --hours 168 \
  --out data/ver_simcluster.npz

askim-atlas analyze \
  --dataset data/ver_simcluster.npz \
  --beta 1.25 \
  --out web/bundle.json
```

### 2. Map Any Personal Bluesky Handle

```bash
askim-atlas ingest-ego \
  --handle alice.bsky.social \
  --max-visible 240 \
  --hours 168 \
  --out data/alice_ego.npz

askim-atlas analyze \
  --dataset data/alice_ego.npz \
  --beta 1.25 \
  --out web/bundle.json
```

### 3. Deploy Static Viewer (wisp.place / GitHub Pages)

`web/` contains only static `index.html` and `bundle.json`—publish `web/` directly to any static host or ATProto wisp.place site with zero server runtime.

### Bundles & deep links

`web/index.html` loads `./bundle.json` by default, accepts `?bundle=<file>` (e.g. `?bundle=demo_cliques.json`), and — when `web/bundles.json` exists — shows a dataset picker. All paths are relative, so `/askim-atlas/` on GitHub Pages works.

| Bundle | Content |
|---|---|
| `web/bundle.json` | live `@mods.ver.ooo` `simcluster` MFT (229 visible, 12,335 bath · 308 `simcluster-friends`) |
| `web/demo_cliques.json` | 3-clique + 4-bridge benchmark (`askim-atlas demo-cliques --out web/demo_cliques.json`) |
| `web/demo_synthetic.json` | offline synthetic simcluster + bath demo (`askim-atlas demo --out web/demo_synthetic.json`) |

Nodes render as circular Bluesky profile pictures (with a colour-mode ring) whenever the bundle carries avatar URLs — `ingest-*` stores `visible_avatars` from `getProfiles`; demos without avatars fall back to dots and disable the **Profile pictures (pfps)** toggle.
