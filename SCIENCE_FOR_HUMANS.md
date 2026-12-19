# Science for Humans — Reading Your Social Network as a Physical System

You do not need a physics background to read `askim-atlas`. Every plot, slider, and metric in the viewer answers a concrete human question about how attention, mood, and topics move through a Bluesky neighborhood.

This guide translates the Statistical Mechanics concepts behind the tool into plain English—and explains why they reveal social patterns that standard "dot-and-line" cluster maps miss.

---

## 1. The Basic Metaphor: Spins, Fields, and Timelines

In physics, an **Ising spin** is a tiny magnet that can lean one way ($+1$), the opposite way ($-1$), or point along a direction on a sphere (a **vector spin**, representing a blend of topics or conversational stances).

When spins are wired together, each spin feels a **local field**—the combined tug of every neighbor it listens to.
* On Bluesky, **following someone (or frequently replying to and quoting them) wires their spin into your local field**.
* Unlike real magnets—where Atom A pulls on Atom B just as hard as Atom B pulls on Atom A—social media is **asymmetric**. If you follow a big poster who does not follow you back, their state pulls on your timeline, while yours exerts zero direct pull on theirs.

**Mean-Field Theory (MFT)** is the branch of Statistical Mechanics designed for dense, tangled networks where tracking every possible coin-flip combination of 250+ people ($2^{250}$ states!) is impossible. Instead of tracking individual random posts, MFT solves for each person's **average alignment** ($m_i$) and **incoming timeline fluctuation** ($\Delta_i$), while accounting for how your own activity echoes off mutuals and loops back to you.

---

## 2. View 1: The Local-Field & Frustration Plane (`|g|` vs. `√Δ`)

Instead of placing avatars where PCA happens to project them, `askim-atlas`'s default view plots every account according to **what their incoming timeline actually feels like**:

* **Horizontal Axis — Mean Pull ($|g_i|$):** How strongly and consistently the people you follow pull you in a single coherent direction.
* **Vertical Axis — Feed Volatility ($\sqrt{\Delta_i}$):** How noisy, unsettled, or cross-pressured your incoming feed is.
* **Color / Size — Responsiveness ($a_i$ or Reach):** How easily a nudge shifts your state, or how strongly nudging *you* shifts others.

This splits a social neighborhood into four recognizable human roles:

| Quadrant / Role | Physical Signature | What It Means on Bluesky |
|---|---|---|
| **Frozen Core** | High Pull ($|g_i|$), Low Volatility ($\sqrt{\Delta_i}$), Low Responsiveness ($a_i$) | **Saturated Insiders.** Nearly everyone they follow is already aligned with the same scene. Their feed is hyper-consistent—which paradoxically means one extra post barely changes their state. |
| **Critical Amplifiers** | Moderate Pull, High Responsiveness ($a_i$), High Downstream Reach | **Live Catalysts.** Unsaturated connectors sitting right on the steep part of the response curve. Small nudges to them cascade furthest across the network. |
| **Frustrated Brokers** | Low Net Pull ($|g_i| \approx 0$), High Volatility ($\sqrt{\Delta_i}$), High Frustration ($\Phi_i$) | **Multi-Scene Bridges.** They actively follow two or more distinct worlds pulling in different directions. The average tug cancels out, but the variance is huge. ($k$-means clumsily stuffs these people into whichever box is 1% closer; MFT highlights them directly.) |
| **Paramagnetic Independents** | Low Pull, Low Volatility | **Free Agents.** Lightly coupled to the local group; posting on their own wavelength without getting swept into collective waves. |

---

## 3. Temperature ($\beta$) & Why Communities Are Phases, Not Boxes

Conventional clustering tools use **$k$-means** or fixed community detection: someone picks a number (say, $k = 5$), and the algorithm carves the map into 5 rigid territories, forcing every single person into a box.

In nature, structure depends on **temperature**:
* At **high temperature** (low coupling slider $\beta < 0.8$), thermal randomness wins. Everyone posts idiosyncratically; the network behaves like a **paramagnetic gas** (shown as translucent grey nodes).
* As you **cool the system down** (scrubbing inverse temperature $\beta$ upward past critical point $\beta_c = 1.0$), the tightest micro-cliques suddenly lock into shared alignment—like ice crystals nucleating in supercooled water. Physicists call this the **superparamagnetic regime**.
* Cool it even further ($\beta > 1.8$), and separate sub-scenes merge into larger continents.

**How to read the $\beta$-Sweep Sparkline:**
The curve above the slider plots **Collective Susceptibility** ($\chi_{\text{coll}}(\beta)$)—analogous to specific heat in thermodynamics. **Spikes on that curve mark real phase transitions**: the exact coupling scales where your network naturally splits into subcultures without anyone guessing "$k = 5$" in advance. Accounts that don't belong to any aligned grain stay honestly labeled as unaligned gas (`-1`) instead of being shoehorned into a fake cluster.

---

## 4. Influence, Hub Saturation, and Echo Chambers ($\boldsymbol{\chi}^{\text{MF}}$)

Who actually moves a Bluesky network? Counting followers or mutuals misses two crucial physical effects:

1. **Hub Saturation:** At low coupling, accounts with the most followers have the most reach. But once a community becomes tightly coupled ($\beta > 1$), its central mutual hubs often saturate—everyone around them is already "pinned." At that point, **Thermodynamic Reach** ($\sum_{i \neq j} |\chi_{ij}|$) shifts toward unsaturated boundary accounts and cross-cluster bridges capable of tipping undecided regions.
2. **Echo-Chamber Self-Reaction ($\chi_{ii} - \beta a_i$):**
   Suppose an external event nudges *your* mood or topic focus. Part of your response is just your own direct reaction ($\beta a_i$). But if you sit inside a dense web of mutuals, your reaction nudges your mutuals, who nudge *their* mutuals, who push right back into *your* feed.
   * **Echo Return** subtracts your bare direct response from your total self-response.
   * An Echo Ratio of `1.00x` means zero echo (pure one-way tree/DAG). An Echo Ratio of `1.65x` means **65% extra amplification on your timeline is your own signal reverberating back off your neighborhood**.

---

## 5. Open Systems: Decoupling the External Bath (`h_bath`)

Every cropped network map hides a dirty secret: **it deletes the rest of Bluesky.**

When you look at 229 `simcluster` accounts (or 240 accounts around your own handle), those people also follow thousands of external accounts—`simfriends`, journalists, shitposters, news bots, domain hubs.
* If 150 people inside a cluster all follow the same 12 external accounts, they can light up in unison **even if they barely influence each other directly**—like iron filings aligning with an off-screen magnet.
* In `askim-atlas`, those off-screen accounts aren't thrown away; they are tracked as the **External Bath ($H$)** applying a measured boundary pull (`h_bath`) to each visible person.
* Unchecking **"Include External Bath Drive"** runs a counterfactual physics experiment in your browser: *If the outside world went quiet right now, how much of this community's alignment would survive on internal ties alone?* That survival fraction is the **Endogenous Coherence Ratio** ($\mathcal{R}_{\text{endo}}$).

---

## 6. Hierarchy, Feedback Loops, Ghost Mutuals & Live Quenches

* **Helmholtz–Hodge Plane (Hierarchy $\phi$ vs. Curl):** Splits asymmetric flow into two clean axes. **Hierarchy ($\phi$)** separates net broadcasters/agenda-setters (high $\phi$) from net listeners/sinks (low $\phi$). **Cyclic Curl** flags accounts embedded in non-reciprocal rock-paper-scissors loops ($A \to B \to C \to A$), where quote-dunks and rolling discourse circulate endlessly without settling down.
* **Ghost Mutuals vs. Live Drivers:** By comparing your static follow graph against time-binned reply/quote/repost dynamics (after subtracting the daily platform-wide circadian wave so "everyone posts at noon" isn't mistaken for causal influence), the **Diff overlay** highlights **Ghost Mutuals** (structural mutuals with near-zero live coupling) versus **Live Drivers** (people who disproportionately trigger activity right after they post).
* **Live Quench Sandbox:** Clicking any node clamps that person's spin to `+1` (`Shift+Click` for `-1`) and runs kinetic TAP mean-field equations at 60 frames per second, letting you watch ripples propagate downstream 1, 2, and 3 hops away in real time.
