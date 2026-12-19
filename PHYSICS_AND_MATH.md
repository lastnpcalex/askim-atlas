# Theoretical Physics & Mathematical Foundations — `askim-atlas`

This document presents the complete statistical-mechanical derivations behind `askim-atlas`, connecting **Asymmetric Kinetic Ising Models (AKIM)**, **Plefka / Thouless–Anderson–Palmer (TAP) / Mézard–Sakellariou Gaussian Mean-Field Theory**, **Stein-lemma linear response**, **hyperspherical ($S^{D-1}$) Spin-Model Transformer thermodynamics**, and **non-Hermitian / U(1) gauge-covariant directed graph geometry**.

---

## 1. Open Asymmetric Kinetic Ising Dynamics on Directed Social Graphs

Partition an observed ATProto network into a **Visible System** $V$ ($|V| = N_V$) and an **External Bath / Reservoir** $H$ ($|H| = N_H$). Maintain the strict **Row-Receiver / Column-Driver** causal convention throughout:

$$J_{ij} > 0 \iff \text{spin } j \text{ (driver) exerts excitatory pull on spin } i \text{ (receiver)}, \qquad J_{ii} = 0.$$

Under discrete-time synchronous Glauber dynamics at inverse temperature $\beta > 0$, binary spins $\mathbf{s}(t) \in \{-1, +1\}^{N_V}$ evolve according to the Markov transition kernel

$$P\big(\mathbf{s}(t+1) \,\big|\, \mathbf{s}(t), \mathbf{s}^H(t)\big) = \prod_{i \in V} \frac{\exp\!\big[\beta s_i(t+1) \Theta_i(t)\big]}{2 \cosh\!\big[\beta \Theta_i(t)\big]},$$

with instantaneous local effective field

$$\Theta_i(t) = h_i^{\text{pin}} + \underbrace{\sum_{j \in V} J_{ij} s_j(t)}_{\text{endogenous pull}} + \underbrace{\sum_{k \in H} J_{ik}^{VH} s_k^H(t)}_{\text{open-bath forcing } h_i^{\text{bath}}(t)}.$$

Because social graphs are non-reciprocal ($J_{ij} \neq J_{ji}$), the antisymmetric coupling tensor $J^- = \frac{1}{2}(J - J^T) \neq 0$. Consequently, the transition kernel violates Kolmogorov's cycle criterion, **breaks detailed balance**, lacks a path-independent equilibrium Boltzmann–Gibbs free energy, and generically relaxes toward a **Non-Equilibrium Steady State (NESS)** or limit-cycle / transient-amplification regime carrying nonzero probability currents.

---

## 2. Degree Heterogeneity & Universal Critical Calibration ($\beta_c = 1$)

Real social graphs combine extreme in-degree heterogeneity (accounts following $50$ vs. $4{,}000$ accounts) with dense mutual cores (`simcluster` at $k$-core depth $62\text{--}63$). Combine raw directed follows $A_{VV,ij} \in \{0,1\}$ and empirical Constellation interaction counts $W_{\text{int},ij} \ge 0$ into raw quenched weights:

$$\tilde{J}_{ij} = \alpha_{\text{follow}} A_{VV,ij} + \alpha_{\text{int}} \ln(1 + W_{\text{int},ij}), \qquad \tilde{J}_{ii} = 0.$$

To prevent high-out-follow sinks from saturating purely due to raw sample size while retaining degree sensitivity, apply fractional sink normalization $\gamma \in [0, 1]$ (default $\gamma = 1/2$, matching $O(1/\sqrt{k})$ spin-glass / Sherrington–Kirkpatrick scaling):

$$d_i^{\text{in}} = \sum_{j \in V} \tilde{J}_{ij}, \qquad \hat{J}_{ij} = \frac{\tilde{J}_{ij}}{\max(d_i^{\text{in}}, 1)^\gamma}.$$

Linearizing naive mean-field theory around the unpolarized paramagnetic fixed point $\mathbf{m} = \mathbf{0}$ yields Jacobian $\mathbf{T}_0 = \beta \hat{\mathbf{J}}$. Linear instability occurs when $\beta$ crosses $1 / \rho(\hat{\mathbf{J}})$ (or $1 / \lambda_{\max}(\hat{\mathbf{J}}^+)$ for purely symmetric modes where $\hat{\mathbf{J}}^+ = \frac{1}{2}(\hat{\mathbf{J}} + \hat{\mathbf{J}}^T)$). Defining

$$\lambda_{\text{ref}} = \max\!\big(\rho(\hat{\mathbf{J}}),\, \lambda_{\max}(\hat{\mathbf{J}}^+),\, 10^{-6}\big), \qquad J_{ij} = \frac{\hat{J}_{ij}}{\lambda_{\text{ref}}},$$

anchors the paramagnetic instability at **$\beta_c = 1.0$** across arbitrary network sizes and densities.

---

## 3. Plefka Expansion, Kinetic TAP, and Exact Gaussian Mean-Field Theory

Following Plefka (1982), Kappen & Spanjers (2000), Roudi & Hertz (2011), Aguilera et al. (2021), and Mézard & Sakellariou (2011), invoke the Central Limit Theorem on the endogenous sum $G_i(t) = \sum_{j \in V} J_{ij} s_j(t)$ for dense or moderate-degree neighborhoods. Treating incoming spins at step $t$ as weakly correlated conditioned on their magnetizations $m_j = \langle s_j \rangle$, $G_i$ is Gaussian with mean and variance:

$$g_i(\mathbf{m}) = \sum_{j \in V} J_{ij} m_j, \qquad \Delta_i(\mathbf{m}) = \sum_{j \in V} J_{ij}^2 (1 - m_j^2).$$

Integrating $\mathbb{E}[\tanh(\beta(h_i + G_i))]$ exactly against a standard normal $z \sim \mathcal{N}(0, 1)$ gives the **Exact Gaussian Mean-Field self-consistency equation**:

$$m_i = F_i(\mathbf{m}, \mathbf{h}; \beta) \equiv \int_{-\infty}^{\infty} \mathcal{D}z \, \tanh\!\Big(\underbrace{\beta(h_i + g_i(\mathbf{m}))}_{\mu_i} + z \underbrace{\beta \sqrt{\Delta_i(\mathbf{m})}}_{\sigma_i}\Big), \qquad \mathcal{D}z = \frac{e^{-z^2/2}}{\sqrt{2\pi}} dz.$$

### Relation to Plefka Orders & Kinetic TAP
Expanding $F_i(\mathbf{m}, \mathbf{h}; \beta)$ in powers of $\beta$:
* **Order $\mathcal{O}(\beta^1)$ (Naive Mean-Field / nMF):** Setting $\Delta_i \to 0$ yields $m_i = \tanh(\beta(h_i + \sum_j J_{ij} m_j))$, ignoring feed fluctuation variance altogether.
* **Order $\mathcal{O}(\beta^2)$ (Kinetic TAP):** Expanding to first order in $\beta^2 \Delta_i$ via $\mathbb{E}_z[\tanh(\mu + \sigma z)] \approx \tanh\mu + \frac{\sigma^2}{2}\frac{d^2}{d\mu^2}\tanh\mu = \tanh\mu - \sigma^2 \tanh\mu \operatorname{sech}^2\mu \approx \tanh(\mu - m_i \sigma^2)$ recovers the kinetic Thouless–Anderson–Palmer equation with its **Onsager cavity reaction term** $-\beta^2 m_i \sum_j J_{ij}^2 (1 - m_j^2)$.
* **All-Order Gaussian MFT (Used in Python Engine):** Evaluating the 1D integral via 31-point Gauss–Hermite quadrature ($z_r = \sqrt{2} t_r, w_r = \omega_r / \sqrt{\pi}$) avoids low-temperature TAP breakdown where $\mathcal{O}(\beta^2)$ truncations develop unphysical multi-valued branches, while running in microseconds for $N_V \sim 10^2\text{--}10^3$.

---

## 4. Exact Linear Response & The Stein-Lemma Susceptibility Resolvent $\boldsymbol{\chi}^{\text{MF}}$

We seek the full static susceptibility matrix around a converged NESS fixed point $\mathbf{m}^* = \mathbf{F}(\mathbf{m}^*, \mathbf{h}; \beta)$:

$$\chi_{ij}^{\text{MF}}(\beta) \equiv \frac{\partial m_i^*}{\partial h_j}.$$

By the implicit function theorem, differentiating $m_i^* = F_i(\mathbf{m}^*, \mathbf{h}; \beta)$ with respect to $h_k$ yields

$$\frac{\partial m_i^*}{\partial h_k} = \frac{\partial F_i}{\partial h_k} + \sum_{j \in V} \frac{\partial F_i}{\partial m_j^*} \frac{\partial m_j^*}{\partial h_k} \implies (\mathbf{I} - \mathbf{T}) \boldsymbol{\chi}^{\text{MF}} = \beta \operatorname{diag}(\mathbf{a}^*),$$

where $a_i^* = \mathbb{E}_z[\operatorname{sech}^2(\mu_i^* + \sigma_i^* z)] \in (0, 1]$ is the single-site local susceptibility.

### Crucial Derivation: Differentiating $\sigma_i(\mathbf{m})$ via Stein's Lemma
A frequent mistake in mean-field implementations is setting $T_{ij} = \beta a_i^* J_{ij}$ by holding $\Delta_i$ constant during differentiation. When $\mathbf{m}^* \neq \mathbf{0}$, shifting $m_j^*$ also narrows or widens the variance $\sigma_i^2 = \beta^2 \sum_l J_{il}^2 (1 - m_l^{*2})$ according to $\partial \sigma_i^2 / \partial m_j^* = -2 \beta^2 J_{ij}^2 m_j^*$.

For any smooth bounded function $f(x)$ with $X = \mu + \sigma z$, $z \sim \mathcal{N}(0,1)$, **Stein's lemma** (integration by parts on the Gaussian density) gives the exact diffusion identity:

$$\frac{\partial}{\partial (\sigma^2)} \mathbb{E}_z\big[f(\mu + \sigma z)\big] = \frac{1}{2\sigma} \mathbb{E}_z\big[z f'(\mu + \sigma z)\big] = \frac{1}{2} \mathbb{E}_z\big[f''(\mu + \sigma z)\big].$$

With $f(x) = \tanh x$, we have $f'(x) = \operatorname{sech}^2 x$ and $f''(x) = -2 \tanh x \operatorname{sech}^2 x$. Defining the third hyperbolic Gaussian moment

$$c_i^* \equiv \mathbb{E}_z\big[\tanh(\mu_i^* + \sigma_i^* z) \operatorname{sech}^2(\mu_i^* + \sigma_i^* z)\big],$$

the chain rule gives

$$\frac{\partial F_i}{\partial (\sigma_i^2)} \frac{\partial (\sigma_i^2)}{\partial m_j^*} = \frac{1}{2}\big(-2 c_i^*\big)\big(-2 \beta^2 J_{ij}^2 m_j^*\big) = +2 \beta^2 c_i^* J_{ij}^2 m_j^*.$$

Combining the mean-drift and variance-Onsager derivatives yields the **exact Gaussian-MFT Jacobian**:

$$T_{ij} = \frac{\partial F_i}{\partial m_j^*} = \beta a_i^* J_{ij} + 2 \beta^2 c_i^* J_{ij}^2 m_j^*.$$

*(Verification note: Passing `test_resolvent_matches_finite_difference_jacobian` to $< 10^{-4}$ against central finite differences requires this exact $+2 \beta^2 c_i^* J_{ij}^2 m_j^*$ term; omitting it fails at $\mathcal{O}(\beta^2 J^2 m)$.)*

### Physical Decomposition of $\boldsymbol{\chi}^{\text{MF}}$
Expanding the Neumann series $\boldsymbol{\chi}^{\text{MF}} = (\mathbf{I} - \mathbf{T})^{-1} \beta \mathbf{A}^* = \beta \mathbf{A}^* + \beta \mathbf{T}\mathbf{A}^* + \beta \mathbf{T}^2 \mathbf{A}^* + \cdots$ when $\rho(\mathbf{T}) < 1$:
* **Bare Local Response:** $\chi_{ii}^{(0)} = \beta a_i^*$.
* **Echo-Chamber Self-Reaction:** $\chi_{ii}^{\text{echo}} = \chi_{ii}^{\text{MF}} - \beta a_i^* = \beta [(\mathbf{T} + \mathbf{T}^2 + \cdots)\mathbf{A}^*]_{ii}$. On any strict Directed Acyclic Graph (DAG), $\mathbf{T}$ is nilpotent up to permutation with zero diagonal powers, so $\chi_{ii}^{\text{echo}} \equiv 0$. Nonzero $\chi_{ii}^{\text{echo}}$ measures pure closed-walk reverberation returning to node $i$.
* **Hub-Saturation Crossover in Thermodynamic Reach ($\mathcal{L}_j = \sum_{i \neq j} |\chi_{ij}^{\text{MF}}|$):** At $\beta \ll 1$, $\mathbf{A}^* \approx \mathbf{I}$ and $\mathcal{L}_j \approx \beta \sum_i J_{ij}$ (proportional to weighted out-degree). At $\beta > 1$, dense-core nodes develop large $|\mu_i^*| \implies a_i^* \approx \operatorname{sech}^2(\mu_i^*) \ll 1$, suppressing rows of $\mathbf{T}$ inside saturated cliques and shifting maximal $\mathcal{L}_j$ toward critical boundary nodes where $a_i^*$ remains near unity.

---

## 5. Hyperspherical Vector Spins ($S^{D-1}$) & Superparamagnetic Annealing

To uncover multi-scale community phases without pre-specifying $k$, promote binary spins to continuous unit vectors $\hat{\mathbf{s}}_i \in S^{D-1} \subset \mathbb{R}^D$ ($D = 16$), connecting Blatt–Wiseman–Domany superparamagnetic clustering with Bal's spin-model transformer formulation.

Under a factorized mean-field ansatz $Q(\{\hat{\mathbf{s}}_i\}) = \prod_{i=1}^{N_V} q_i(\hat{\mathbf{s}}_i)$, each marginal is a **von Mises–Fisher (vMF) distribution** on $S^{D-1}$ with concentration vector $\boldsymbol{\Theta}_i \in \mathbb{R}^D$ ($\kappa_i = \|\boldsymbol{\Theta}_i\|_2$, $\hat{\boldsymbol{\theta}}_i = \boldsymbol{\Theta}_i / \kappa_i$):

$$q_i(\hat{\mathbf{s}}_i) = \frac{\kappa_i^{D/2 - 1}}{(2\pi)^{D/2} I_{D/2 - 1}(\kappa_i)} \exp\!\big(\boldsymbol{\Theta}_i^\top \hat{\mathbf{s}}_i\big), \qquad \boldsymbol{\Theta}_i = \beta\Big(\mathbf{H}_i^{\text{pin}} + \mathbf{H}_i^{\text{bath}} + \sum_{j \in V} J_{ij} \mathbf{M}_j\Big),$$

where $I_\nu(\kappa)$ is the modified Bessel function of the first kind. Differentiating $\ln Z_{\text{vMF}}(\kappa_i)$ with respect to $\boldsymbol{\Theta}_i$ gives the exact vector magnetization inside the open unit ball $B^D$:

$$\mathbf{M}_i \equiv \langle \hat{\mathbf{s}}_i \rangle_{q_i} = \mathcal{A}_D(\kappa_i)\, \hat{\boldsymbol{\theta}}_i, \qquad \mathcal{A}_D(\kappa) = \frac{I_{D/2}(\kappa)}{I_{D/2 - 1}(\kappa)} \in [0, 1).$$

### Numerical Evaluation & Special-Case Limits
Using the Bessel recurrence $I_{\nu-1}(\kappa) - I_{\nu+1}(\kappa) = \frac{2\nu}{\kappa} I_\nu(\kappa)$, the ratio $r_\nu(\kappa) = I_\nu(\kappa)/I_{\nu-1}(\kappa)$ satisfies Gauss's exact continued fraction

$$r_\nu(\kappa) = \frac{\kappa}{2\nu + \kappa \, r_{\nu+1}(\kappa)},$$

which converges rapidly and overflow-free via backward recursion from $\nu_{\max} = \frac{D}{2} + 28$ down to $\nu = \frac{D}{2}$, and analytically reproduces:
* $D = 1$ ($\nu = 1/2$): $I_{1/2}(\kappa)/I_{-1/2}(\kappa) = \sinh\kappa / \cosh\kappa = \tanh\kappa$ (Ising limit).
* $D = 3$ ($\nu = 3/2$): $I_{3/2}(\kappa)/I_{1/2}(\kappa) = \coth\kappa - 1/\kappa$ (classical Heisenberg / Langevin limit).
* $\kappa \to 0$: $\mathcal{A}_D(\kappa) = \frac{\kappa}{D} - \frac{\kappa^3}{D^2(D+2)} + \mathcal{O}(\kappa^5)$ (smooth zero limit with no $0/0$ singularity).

### Superparamagnetic Order Parameter & Susceptibility Peaks
Sweeping $\beta \in [0.1, 2.5]$ with weak symmetry-breaking structural+lexical unit pins $\mathbf{H}_i^{\text{pin}} = \eta \mathbf{u}_i$ ($\eta = 0.03$, $\|\mathbf{u}_i\|_2 = 1$), track the Edwards–Anderson-like collective overlap $Q(\beta) = \frac{1}{N_V} \sum_i \|\mathbf{M}_i(\beta)\|_2^2$ and collective susceptibility $\chi_{\text{coll}}(\beta) = dQ/d\beta$. Peaks of $\chi_{\text{coll}}(\beta)$ identify critical inverse temperatures $\beta_1^* < \beta_2^* < \cdots$ at which coupled spin grains nucleate out of the paramagnetic gas ($\|\mathbf{M}_i\| < q_{\min}$) and progressively coalesce.

---

## 6. Non-Equilibrium Entropy Production & Directed Spectral Geometry

### 6.1 Housekeeping Entropy Production Proxy ($\dot{\Sigma}_{\text{hk}}$)
In linear response around $\mathbf{m}^*$, equal-time diagonal spin variance is $C_{0,jj} = 1 - m_j^{*2}$ and lag-1 cross-covariance is $D_{1,ij} = \langle \delta s_i(t) \delta s_j(t-1) \rangle \approx [T C_0]_{ij}$. Decomposing $J = J^+ + J^-$ and $D_1 = D_1^+ + D_1^-$, broken time-reversal symmetry manifests in non-vanishing antisymmetric lag-1 currents $D_{1,ij}^- = \frac{1}{2}(D_{1,ij} - D_{1,ji})$. The mean-field housekeeping entropy production proxy per pair and per node is

$$\dot{\sigma}_{ij} = 2 \beta J_{ij}^- D_{1,ij}^-, \qquad \dot{\Sigma}_{\text{hk},i} = \sum_{j \in V} \dot{\sigma}_{ij}.$$

When $J = J^T$, $J^- = 0$ and $D_1^- = 0$ (under equilibrium variance balance), giving $\dot{\Sigma}_{\text{hk},i} \equiv 0$.

### 6.2 Magnitude-Weighted Helmholtz–Hodge Decomposition
Define symmetric edge-strength weights $W_{ij} = \frac{1}{2}(|J_{ij}| + |J_{ji}|)$ ($W_{ii} = 0$) and normalized skew-symmetric flow $Y_{ij} = \frac{J_{ij} - J_{ji}}{|J_{ij}| + |J_{ji}| + \epsilon} \in [-1, 1]$ ($Y_{ij} > 0 \iff j$ net-drives $i$). Minimize the $W$-weighted least-squares functional over scalar node potentials $\boldsymbol{\phi} \in \mathbb{R}^{N_V}$:

$$\mathcal{E}(\boldsymbol{\phi}) = \frac{1}{2} \sum_{i,j} W_{ij} \big(Y_{ij} - (\phi_j - \phi_i)\big)^2.$$

Setting $\partial \mathcal{E} / \partial \phi_k = 0$ yields the weighted Poisson equation on the graph:

$$L_W \boldsymbol{\phi} = \mathbf{b}, \qquad L_W = \operatorname{diag}(W \mathbf{1}) - W, \qquad b_k = \sum_j W_{kj} Y_{jk} = \frac{1}{2} \sum_j (J_{jk} - J_{kj}).$$

Solving $\boldsymbol{\phi} = L_W^+ \mathbf{b}$ (zero-meaned per connected component) decomposes $Y = Y^{\text{grad}} + Y^{\text{cyc}}$ with $Y_{ij}^{\text{grad}} = \phi_j - \phi_i$, obeying exact $W$-orthogonality $\langle Y^{\text{grad}}, Y^{\text{cyc}} \rangle_W = \sum_{i,j} W_{ij} Y_{ij}^{\text{grad}} Y_{ij}^{\text{cyc}} = 0$. Crucially, weighting by $W_{ij}$ makes $\boldsymbol{\phi}$ continuous in $J$, avoiding the discontinuity suffered by unweighted graph Laplacians when dense estimation noise perturbations cross $0$.

### 6.3 U(1) Magnetic Laplacian ($L^{(q)}$)
Equipping the undirected strength backbone $W_{ij}$ with a U(1) gauge connection $\Theta_{ij} = 2\pi q Y_{ij} = -\Theta_{ji}$ ($q \in (0, 1/4]$) yields the normalized Hermitian Magnetic Laplacian:

$$L^{(q)} = \mathbf{I} - \mathbf{D}_W^{-1/2} \big(W \odot e^{i \Theta}\big) \mathbf{D}_W^{-1/2}, \qquad (L^{(q)})^\dagger = L^{(q)}.$$

Because $L^{(q)}$ is Hermitian, its spectrum is strictly real and non-negative ($\lambda_k \ge 0$), while directed cycles enclose non-trivial magnetic flux (Aharonov–Bohm phase) around closed loops, encoding cyclic circulation cleanly in the complex phase $\arg(\psi_{1,i})$ of the ground/first excited eigenmode $\boldsymbol{\psi}_1$.

---

## 7. Graph-Masked Circadian-Detrended Dynamical Inference ($J^{\text{dyn}}$)

When $T$ time-binned activity snapshots $\mathbf{S} \in \{-1, +1\}^{T \times N_V}$ are available, unconstrained dense inversion $\mathbf{J} \propto \mathbf{D}\mathbf{C}^{-1}$ is rank-deficient whenever $T \lesssim N_V$ and severely confounded by global platform rhythms (diurnal sleep/work cycles and viral breaking news).

Modeling unobserved global forcing as a shared external field $h_0(t)$ approximated by the empirical common mode $c(t) = \frac{1}{N_V} \sum_{l \in V} S_{t,l}$, restrict causal regressors for receiver $i$ to its observed structural + interaction neighborhood $\mathcal{N}(i) = \{j \neq i : A_{VV,ij} > 0 \lor W_{\text{int},ij} > 0\}$:

$$\hat{\mathbf{w}}_i = \arg\min_{\mathbf{w}, w_c, b_i} \left[ \frac{1}{T-1} \sum_{t=1}^{T-1} \Big(S_{t,i} - b_i - w_c c(t) - \sum_{j \in \mathcal{N}(i)} w_{ij} S_{t-1, j}\Big)^2 + \lambda_{\text{ridge}} \Big(w_c^2 + \sum_{j \in \mathcal{N}(i)} w_{ij}^2\Big) \right].$$

Rescaling by local variance $J_{ij}^{\text{dyn,raw}} = \hat{w}_{ij} / \max(1 - \bar{m}_i^2, 0.05)$ and normalizing by $\rho(J^{\text{dyn,raw}})$ places $J^{\text{dyn}}$ on the same dimensionless $\beta_c = 1$ footing as $J^{\text{quench}}$, enabling direct edge-by-edge anomaly detection $\Delta J_{ij} = J_{ij}^{\text{dyn}} - J_{ij}^{\text{quench}}$.
