# Theorem 1: Sample Complexity Proof & Non-Monotonic Failure Boundary

## 1. Setup & Notation
Let $\tau = (a_0, a_1, \dots, a_{T-1})$ be a trajectory of horizon $T$ executed from initial repository snapshot $s_0$ with terminal outcome metric $R(\tau) \in [0, 1]$ (either binary pass/fail or graded `passed/total` suite progress). For any intervention subset $I \subseteq \{0, \dots, T-1\}$, define the **state-transported counterfactual execution** reward:
$$v(S) = R\big(\mathcal{T}_{\text{transport}}(\tau_{S})\big), \quad S = \{0, \dots, T-1\} \setminus I,$$
where actions in $S$ are sequentially rebased and executed via `StateTransporter` (`AST` structural matching + fuzzy line alignment + cross-file symbol Dependency-DAG checks).

Let $P \subseteq \{0, \dots, T-1\}$ with $|P| = k \ll T$ denote the minimal support of causally active (pivotal or coupled) actions, while $D = \{0, \dots, T-1\} \setminus P$ are causal distractors/no-ops.

---

## 2. Structural Assumptions for Logarithmic Isolation
Group-testing binary bisection (`GroupTestingCausalSurgeon`) relies on two structural assumptions:

- **Assumption A1 (Within-Block Non-Cancellation):** For every contiguous dyadic interval $B \subseteq \{0, \dots, T-1\}$, if $B \cap P \neq \emptyset$, then omitting $B$ produces a non-zero counterfactual delta:
  $$\big|v(\{0,\dots,T-1\} \setminus B) - R(\tau)\big| > \varepsilon \quad (\varepsilon = 10^{-6}).$$
  Equivalently, a dyadic block $B$ never mixes opposing helpful and harmful causal edits whose net outcome effects cancel out cleanly to $0$, nor is $B$ strictly masked by redundant downstream overrides when $B \cap P \neq \emptyset$.

- **Assumption A2 (Bounded Acyclic Coupling & Prefix Memoization):** Coupled interactions decompose into connected components $C_1, \dots, C_r$ of the causal Dependency-DAG (AST symbol errors + tracked dependencies) with $\max_q |C_q| \le m_{\max}$ (typically $m_{\max} \le 5$), and prefix states $\text{prefix\_checkpoints}[t]$ are snapshot-deterministic across replays.

---

## 3. Theorem 1 (Replay Complexity Upper Bound)
**Theorem 1.** *Under Assumptions A1 and A2, `GroupTestingCausalSurgeon` identifies every causally active step in $P$ and computes exact Shapley credits across coupled components in at most*
$$Q(T, k) \le 2k \lceil \log_2(T / k) \rceil + \mathcal{O}(k^2) \quad \text{(or } 2k\lceil\log_2(T/k)\rceil + \sum_{q} 2^{|C_q|} \text{ for higher-order } |C_q| \ge 3\text{)}$$
*environment replays, strictly sublinear in $T$ when $k \ll T$.*

### Proof Sketch
1. **Dyadic Tree Pruning (`bisect(l, r)`):** Partition the binary tree over $[0, T)$ at depth $d_0 = \lceil \log_2 k \rceil$ into $2^{d_0} \approx k$ top-level subtrees, each of length $\le T / k$. Reaching depth $d_0$ touches at most $2k - 1$ internal nodes.
2. **Active Path Descent:** Beneath depth $d_0$, each of the at most $k$ pivotal steps lies on a unique root-to-leaf path of length $\lceil \log_2(T / k) \rceil$. Under **A1**, any subtree $B$ with $B \cap P = \emptyset$ returns $v(\tau \setminus B) = R(\tau)$ and is immediately pruned without recursion.
3. **Child Replay Cost:** Each visited internal node probes at most $2$ half-intervals ($[l, m)$ and $[m, r)$), yielding at most $2k \lceil \log_2(T / k) \rceil + 2k$ interval/leaf replays.
4. **Epistatic Disambiguation & Caching:** Each leaf step $i \in P$ whose counterfactual removal breaks a downstream step $j > i$ via `StateTransporter` (static AST import/symbol check or runtime error) adds edge $(i, j)$ to `dependency_graph`. Connected components $C_q$ of size $|C_q| = 2$ require $2^2 = 4$ subset evaluations (2 of which—$\emptyset$ and $C_q$ or singletons—are already cached in `_replay_cache`), bounded by $\mathcal{O}(k^2)$ pairwise/component probes. Exact Shapley weighting over small coalitions ($|C_q| \le 5$) satisfies efficiency ($\sum_{i \in C_q} \phi_i = v(C_q) - v(\emptyset)$) and symmetry. $\blacksquare$

*(Note: Prefix checkpoint memoization reduces per-replay execution cost from $T$ steps to $T - \min(I)$ steps without changing the replay count bound.)*

---

## 4. Non-Monotonic Failure Boundary Analysis
When **Assumption A1** fails, group bisection encounters explicit, characterizable failure modes:

| Regime | Trajectory Mechanism | Bisection / ICSE Behavior | Mitigation in Framework |
| :--- | :--- | :--- | :--- |
| **Monotonic Separable** | Independent fixes + distractors | Exact recovery in $\le 2k\log_2(T/k) + k^2$ replays (`F1 = 1.0`) | Standard group bisection |
| **Epistatic AND-Chain ($k \ge 2$)** | Step $i$ defines helper, step $j$ calls it | Individual ICSE sees $1.0$ on each ($\sum = k$, error $k-1$) | AST Dependency-DAG + Coalition Shapley yields exact $\sum \phi_i = 1.0$ |
| **Regression Masking ($0 \to 1 \to 0$)** | Step $i$ fixes bug ($+1$), step $j > i$ breaks suite ($-1$), so $R(\tau) = 0$ | Surgeon cleanly flags step $j$ with $\phi_j = -1.0$ (`break`), while step $i$ has $\Delta R = 0$ under $R(\tau)=0$ | Graded reward mode + auxiliary `break_head` captures regression steps cleanly |
| **Within-Block Balanced Cancellation** | A single half-interval $B$ contains both $+ \delta$ fix and $-\delta$ regression on graded tests | $\Delta v(B) = 0 \implies$ **A1 violated**: bisection prunes $B$ silently | Worst-case adversarial cancellation requires $\Omega(T)$ single-step scans (`evaluate_naive_single_step` or AST-edit-filtered scan) |
| **OR-Redundancy (Two Full Fixes)** | Two edits $i, j$ inside separate or same blocks both independently fix the bug | Single-leaf $\text{ICSE}_i = \text{ICSE}_j = 0$ even though $v(\tau \setminus \{i,j\}) = 0$ | Coalition probing across AST-conflicting edits detects OR-backup credit |

Empirical verification of these regimes in isolated `LocalGitSandbox` runs is implemented in [`eval/verify_theory_boundary.py`](../eval/verify_theory_boundary.py).
