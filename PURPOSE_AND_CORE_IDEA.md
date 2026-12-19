# Purpose & Core Idea — `askim-atlas`

## 1. Purpose: A Statistical Mechanics Microscope for Social Media

Most network visualizations treat a social graph like a butterfly collection: pin every account to a 2D board, push overlapping portraits apart so faces stay legible, and paint regions into $k$ discrete buckets.

That works if all you want is a **scene yearbook poster** where people can hunt for their avatar near their friends. It fails if you want to understand **how a social neighborhood actually behaves as a living, coupled medium**.

A Bluesky community—whether a dense mutual core like `@mods.ver.ooo`'s `simcluster` (229 accounts at mutual depth 62+) nested inside `simfriends` (308 accounts at depth 50+) and 4,000+ outer accounts, or an individual user's 1-hop ego neighborhood—is not a static point cloud in Euclidean space. It is an **open, driven, non-equilibrium many-body system**:

1. **Couplings are asymmetric ($J_{ij} \neq J_{ji}$):** Following, replying, and quoting carry causal direction. Detailed balance is broken by default; attention and influence circulate in hierarchy gradients and non-reciprocal feedback loops.
2. **Communities are open to an external bath ($V \leftrightarrow H$):** No subgraph of 200–500 accounts lives in a vacuum. Apparent "coherence" inside a tight cluster is often partially—or predominantly—driven by shared forcing from external hubs outside the cropped frame.
3. **Response is nonlinear and saturating:** High-degree insiders sitting deep inside an aligned core become **magnetically saturated**—their timelines already push strongly in one direction, so marginal perturbations barely move them. Leverage migrates toward unsaturated, critical boundary accounts.
4. **Bridges are frustrated, not misclassified:** People who genuinely span multiple scenes experience strong, competing pulls that cancel in the mean while fluctuating wildly in variance. Forcing them into the nearest $k$-means Voronoi cell erases their defining structural role.

**The purpose of `askim-atlas` is epistemic:** to give Bluesky communities and individual users an accessible, zero-backend Statistical Mechanics instrument—built on **Quenched & Kinetic Mean-Field Theory (MFT)**—to observe phases, frustration, susceptibility, self-echo, non-reciprocal currents, and external bath driving directly on their own social graph.

---

## 2. The Core Idea: From Frozen Geometry to Thermodynamic State Space

Standard ML network summaries rely on two linear/geometric habits: **Principal Component Analysis (PCA)** on symmetrized adjacency matrices and **$k$-means** (or fixed-resolution modularity) clustering. `askim-atlas` replaces each step of that pipeline with its natural Statistical Mechanics counterpart:

| Analytical Question | Conventional ML Habit (Mutual-PCA + $k$-Means) | The `askim-atlas` MFT Formulation |
|---|---|---|
| **What is an edge?** | Undirected mutual tie ($A_{ij} = A_{ji}$); one-way follows and asymmetric reply rates are discarded. | Directed causal coupling $J_{ij}$ (driver $j \to$ receiver $i$), split into symmetric cohesion $J^+$ and antisymmetric drive $J^-$. |
| **What happens to accounts outside the map?** | Silently cropped out, ignoring boundary forcing. | Modeled explicitly as an **External Reservoir / Bath ($H$)** applying local boundary field $h_i^{\text{bath}}$ to visible spins ($V$). |
| **Where does an account live on screen?** | Top 2 variance axes of mutual follows, followed by avatar collision repulsion that inflates dense cores into uniform disks. | Exact physical state planes: **Mean Pull vs. Feed Volatility** ($|g_i|$ vs. $\sqrt{\Delta_i}$), **Reach vs. Echo Return**, **Hodge Hierarchy vs. Curl**, and **Magnetic Laplacian Phase**. |
| **What is a community?** | One of $k$ rigid, pre-selected buckets; every account is forced into a single box. | A **thermodynamic phase** that nucleates organically along inverse temperature $\beta$ during superparamagnetic annealing on $S^{D-1}$; unaligned accounts remain a **paramagnetic gas**. |
| **Who has influence?** | Static degree count, $k$-core depth, or undirected centrality. | The **Mean-Field Susceptibility Resolvent** $\chi_{ij}^{\text{MF}} = \partial m_i / \partial h_j$, capturing multi-hop cascades, hub saturation, and **Echo Return** ($\chi_{ii}^{\text{MF}} - \beta a_i$). |
| **Are follows alive or dead?** | A dormant 2-year-old mutual follow looks identical to a daily conversational driver. | Circadian-detrended dynamical couplings $J^{\text{dyn}}$ diffed against quenched structure $J^{\text{quench}}$ separate **Ghost Mutuals** from **Live Drivers**. |

---

## 3. Why Mutual-PCA & $k$-Means Break on Real Bluesky Graphs

### 3.1 The Dense-Core Blindness of Mutual-PCA
Consider `@mods.ver.ooo`'s `simcluster`: 229 accounts where every single member reaches mutual $k$-core depth 62, and 220 reach depth 63. Every node is mutually connected to roughly a third of the entire graph.
* **Symmetrization erases roles:** Restricting to mutual follows sets $J^- = \frac{1}{2}(J - J^T) = 0$. Broadcasters, high-frequency reply catalysts, and passive mutual-collectors become indistinguishable.
* **Rank-2 spectral crushing:** Keeping only PC1 and PC2 discards 227 orthogonal dimensions of neighborhood structure, projecting multi-way bridges on top of core insiders.
* **Collision repulsion destroys the remaining metric:** Because a 63-core naturally clumps near the PCA origin, post-hoc portrait repulsion pushes faces outward until they fill a nearly uniform circle—turning visual distance into a layout artifact rather than a measurement.

### 3.2 The Procrustean Bed of $k$-Means
* **Arbitrary $k$ and single-scale slicing:** Real social networks are hierarchical. At high temperature (low coupling $\beta$), a tech/science neighborhood acts like one loose continent; as you cool the system (increase $\beta$), sub-domains crystallize at distinct critical temperatures $\beta_1^*, \beta_2^*, \dots$ marked by peaks in collective susceptibility $\chi_{\text{coll}}(\beta)$. Picking a single $k$ slices an entire phase diagram at one arbitrary point.
* **Misclassifying frustration and independence:** $k$-means assigns every point to its nearest centroid. It has no vocabulary for **thermal noise** (accounts doing their own thing, unaligned with any collective mode) or **frustration** (accounts pulled equally hard by two orthogonal scenes). In MFT, both emerge immediately from local magnetization norm $q_i = \|\mathbf{M}_i\|$ and the Frustration Index $\Phi_i = \sqrt{\Delta_i} / (|g_i| + \sqrt{\Delta_i} + \epsilon)$.

---

## 4. Dual Scope: Community Proof-of-Concept & Personal Ego Microscope

`askim-atlas` uses a single mathematical engine—Visible System ($V$) coupled to External Bath ($H$)—across two entrypoints:

1. **Community / Labeler Mode (`ingest-labeler`):** Built around `@mods.ver.ooo` (`simcluster` as $V$, `simfriends` as near-shell bath $H_{\text{shell}}$, and the remaining ~4,000+ labeled accounts as outer reservoir $H_{\text{outer}}$) and applicable to any ATProto labeler. Tests whether a tight core is endogenously self-sustaining when decoupled from its bath.
2. **Personal Handle Mode (`ingest-ego`):** Built around `--handle you.bsky.social`. Automatically selects your top structural + conversational neighborhood ($N_V \approx 150\text{--}300$) from follows, followers, and Microcosm Constellation backlinks, while inducing $H$ from the external Bluesky hubs your neighborhood collectively follows. Gives any user a personal thermodynamic readout of their own timeline's echo, volatility, bridges, and phase structure.
