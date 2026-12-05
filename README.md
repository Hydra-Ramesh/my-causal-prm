# Transport-Causal-PRM

**Logarithmic Group-Testing Trajectory Surgery, AST + Cross-File Dependency-DAG Rebasing, and Calibrated Multi-Head Credit Assignment for Coding Agents**

[![Tests](https://img.shields.io/badge/pytest-22%20passed-10b981.svg)](#6-quickstart--reproducibility)
[![ROC-AUC](https://img.shields.io/badge/Unseen--Repo%20AUC-0.883%20%C2%B1%200.029-38bdf8.svg)](#3-verified-empirical-benchmarks)
[![ECE](https://img.shields.io/badge/Calibration%20ECE-0.042%20%C2%B1%200.013-a78bfa.svg)](#3-verified-empirical-benchmarks)
[![Replays](https://img.shields.io/badge/Replays%20at%20T%3D64--65.6%25-10b981.svg)](#b-theorem-1-replay-scaling-on-pytest-deviniconfig)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](#7-docker--cloud-gpu-scaling)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Visualizer-f59e0b.svg)](https://huggingface.co/spaces/Ramesh2004/my-causal-prm)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

---

## 1. Overview & Motivation

Standard **Process Reward Models (PRMs)** trained on observational trajectory outcomes systematically assign high credit to noisy exploratory actions (`ls`, `cat`, `git status`, redundant comments) merely because they co-occur inside passing rollouts. On held-out Python repositories, an observational `AgentPRM` collapses from `0.400` $F_1$ at $T=8$ down to **`0.061`** $F_1$ at $T=64$. Meanwhile, naive single-step counterfactual ablations require $\mathcal{O}(T)$ to $\mathcal{O}(2^T)$ sandbox replays and crash whenever deleting an earlier step shifts downstream line offsets or breaks cross-file imports.

**Transport-Causal-PRM** resolves both bottlenecks:
1. **Logarithmic Group-Testing Bisection (`O(k log2(T/k) + k^2)`):** Isolates all $k \ll T$ pivotal edits in isolated Git sandboxes using $O(1)$ prefix commit memoization and parallel `git worktree` workers (`1.27x` wall-clock speedup at $T=32$).
2. **AST + Cross-File Dependency-DAG State Transport:** 3-tier patch transport (Exact → Python AST `FunctionDef`/`ClassDef` rebasing → sliding fuzzy alignment $\ge 0.82$), static import/symbol break checks, and multi-run `FlakyTestGuard`.
3. **Coalition Shapley (`k >= 3`) & Graded (`passed/total`) Progress:** Recovers exact Shapley additivity (`0.00` credit-sum error vs. `2.00` naive leave-one-out) across coupled multi-step chains and extracts dense signal from partial test fixes.
4. **Calibrated Multi-Head QLoRA PRM, `CausalMCTS`, & `CIPO-GRPO`:** Trains `value_head` + detached `redundancy_head` & `break_head` using natural `"Causal score:"` last-token pooling on `4 GB` VRAM, feeding test-time MCTS and bloat-penalized RL policy optimization.

---

## 2. System Architecture & Counterfactual Flow

```mermaid
flowchart TD
    A["Raw Agent Trajectory (T steps) + Real Git Repo"] --> B["LocalGitSandbox & WorktreeSandbox Pool"]
    B --> C["GroupTestingCausalSurgeon: O(k log2(T/k) + k^2) Bisection"]
    C <--> D["StateTransporter: Exact -> AST Rebase -> Fuzzy (>=0.82) + Import DAG"]
    D --> E["FlakyTestGuard & Multi-Language Progress Parser"]
    E -->|"Coupled Dependency Edge (k >= 2,3+)"| F["Coalition Shapley Credit Solver"]
    C -->|"Git Prefix Snapshot Cache"| B
    F --> G["Counterfactual Dataset (real_train.jsonl / real_val_unseen.jsonl)"]
    G --> H["Multi-Head Causal-PRM (Value + Redundancy + Break Heads)"]
    H --> I["CausalMCTS Test-Time Search"]
    H --> J["CIPO-GRPO Bloat-Penalized Policy RL & Closed Loop"]
    G --> K["Gradio Trajectory Surgery & Benchmark Visualizer"]
    H --> K
```

### Combinatorial Bisection Pruning Example (`T = 16, k = 2`)

```mermaid
flowchart TD
    R["Root Interval [0..15] (R_orig = 1.0)"] --> L["Left Half [0..7] -> Delta R != 0 (Keep)"]
    R --> RG["Right Half [8..15] -> Delta R != 0 (Keep)"]
    L --> L1["[0..3] -> Delta R != 0 (Leaf {3}: +1.0)"]
    L --> L2["[4..7] -> Delta R == 0 (PRUNED)"]
    RG --> R1["[8..11] -> Delta R != 0 (Leaf {11}: +1.0)"]
    RG --> R2["[12..15] -> Delta R == 0 (PRUNED)"]
```

### Counterfactual Surgery Sequence Protocol

```mermaid
sequenceDiagram
    participant Agent as Coding Agent / Trajectory
    participant Surgeon as GroupTestingCausalSurgeon
    participant Sandbox as Git Sandbox & Worktrees
    participant AST as StateTransporter (AST+DAG)
    participant PRM as Multi-Head Causal-PRM

    Agent->>Surgeon: Submit trajectory tau = [a_0 ... a_{T-1}]
    Surgeon->>Sandbox: Build prefix_checkpoints[0..T-1]
    loop Dyadic Binary Split [l, r)
        Surgeon->>Sandbox: Restore prefix_checkpoints[l-1]
        Surgeon->>AST: Transport remaining actions [r..T-1]
        AST-->>Surgeon: CLEAN_REBASE or DependencyBreak edge (i -> j)
        Surgeon->>Sandbox: Evaluate binary or graded (passed/total) tests
        Note over Surgeon: Delta R == 0 -> Prune entire block
    end
    Surgeon->>Surgeon: Resolve coupled components via Coalition Shapley
    Surgeon->>PRM: Train QLoRA Value + Redundancy + Break heads
```

---

## 3. Verified Empirical Benchmarks

All models (`Qwen/Qwen2.5-0.5B-Instruct`, 4-bit NF4 QLoRA) were trained on cue-free counterfactual trajectories from `pallets/itsdangerous` + `pallets/click` (`90` steps) and evaluated zero-shot on completely held-out **`pytest-dev/iniconfig`** (`34` steps) on local hardware (RTX 3050 A, `4 GB` VRAM).

### A. Multi-Seed Held-Out Repository Benchmark (`results/p2_multiseed_summary.json`)

| Method | ROC-AUC ($\uparrow$) | ECE ($\downarrow$) | Best $F_1$ ($\uparrow$) | Statistical Significance vs. Causal-PRM |
| :--- | :---: | :---: | :---: | :--- |
| **Causal-PRM (Ours, 3 seeds)** | **0.8828 ± 0.0293** | **0.0417 ± 0.0127** | **0.6528 ± 0.0196** | Reference (`seeds = [42, 123, 999]`) |
| `Step-DPO` Baseline | 0.6276 | 0.5588 | 0.2564 | Bootstrap diff `+0.2763`, `95% CI [0.094, 0.470]`, **`p = 0.002`** |
| `AgentPRM` (Observational, 3 seeds) | 0.5747 ± 0.0688 | 0.2786 ± 0.0464 | — | Bootstrap diff `+0.2533`, `95% CI [0.076, 0.469]`, **`p = 0.003`**; McNemar **`22–0` (`p = 0.0`)** |
| `Zero-Shot LLM Critic` | 0.5586 | 0.2294 | 0.2667 | Bootstrap diff `+0.3411`, `95% CI [0.046, 0.613]`, **`p = 0.014`** |
| `MC Outcome-PRM` | 0.4172 | 0.4412 | 0.2564 | `-0.4656` lower AUC, `10.6x` higher ECE |

### B. Theorem 1 Replay Scaling on `pytest-dev/iniconfig` ($k=2$, `results/real_scaling_summary.json`)

| Horizon ($T$) | Naive $\mathcal{O}(T)$ Replays | Group-Testing Replays | Theorem 1 Bound | Surgeon $F_1$ | Trained Causal-PRM $F_1$ | Trained AgentPRM $F_1$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 8 | 10 | 12 | 1.000 | **1.000** | 0.400 |
| 16 | 16 | **14** (`-12.5%`) | 16 | 1.000 | **1.000** | 0.222 |
| 32 | 32 | **18** (`-43.8%`) | 20 | 1.000 | **1.000** | 0.118 |
| 64 | 64 | **22** (`-65.6%`) | 24 | 1.000 | **1.000** | 0.061 |

<p align="center">
  <img src="results/real_theorem1_scaling.png" alt="Theorem 1 Scaling and Long-Horizon F1" width="49%"/>
  <img src="results/prm_calibration.png" alt="Calibration Reliability and ROC Discrimination" width="49%"/>
</p>

### C. Component Ablations (`results/p2_ablations.json`)

| Ablation Axis | Baseline Variant | Upgraded Variant | Observed Delta |
| :--- | :--- | :--- | :--- |
| **State Transport** | `line_only`: `crossfile_break=0` | `ast_and_dag`: `crossfile_break=1` | Catches broken cross-file imports missed by line diffing |
| **Reward Granularity** | `binary`: `partial_fix_credit=0.0` | `graded`: `partial_fix_credit=0.6667` | Recovers dense `passed/total` signal on partial fixes |
| **Epistatic Credit ($k=3$)** | `icse_only`: sum `3.0` (`err=2.0`) | `coalition_shapley_k3`: sum `1.0` (`err=0.0`) | Exact Shapley allocation `[0.333, 0.333, 0.333]` |
| **Parallel `git worktree`** | `workers_1`: `39.13s` (`18` replays) | `workers_2`: `30.75s` (`18` replays) | **`1.27x` speedup** with identical pivotal discovery (`2`) |

### D. Transport Integrity & Formal Failure Boundaries
- **Counterfactual Audit (`eval/audit_transport.py`):** Across `32` audited `JSON_EDIT` actions, all `4/4` `SyntaxError`s were caught cleanly (`flagged_break=True`), yielding **`17/17` (`100%`)** valid syntax among unflagged counterfactuals. Exported sheet: `results/transport_human_audit_sheet.jsonl` (score manual annotations via `python -m eval.audit_transport --score_sheet`).
- **Theory & Failure Boundaries ([`docs/THEOREM1_AND_BOUNDARY.md`](docs/THEOREM1_AND_BOUNDARY.md), `eval/verify_theory_boundary.py`):** Formalizes Theorem 1 ($2k\lceil\log_2(T/k)\rceil + \mathcal{O}(k^2)$) under Assumptions A1 (within-block non-cancellation) and A2 (bounded acyclic coupling), and explicitly verifies non-monotonic $0 \to 1 \to 0$ regression masking and balanced within-block cancellation in isolated sandboxes.

---

## 4. Repository Structure & Modules

| Directory / File | Key Symbols | Responsibility |
| :--- | :--- | :--- |
| `env/local_git_sandbox.py` | `LocalGitSandbox`, `WorktreeSandbox`, `parse_test_progress` | Isolated Git snapshot/restore, worktree pools, `pytest`/`unittest`/`cargo`/`go`/`jest` progress parsers. |
| `env/state_transport.py` | `StateTransporter`, `_ScopeCollector`, `build_dependency_dag` | 3-tier patch rebasing (Exact / AST / Fuzzy $\ge 0.82$) + static cross-file import & symbol verification. |
| `env/flakiness_guard.py` | `FlakyTestGuard` | Repeated majority/median test evaluation to guard attribution against flaky tests. |
| `causal/group_bisection.py` | `GroupTestingCausalSurgeon`, `_coalition_shapley` | Parallel & sequential group-testing bisection with replay caching and higher-order Shapley attribution. |
| `data/build_real_dataset.py` | `run_repo_task`, `format_state_history`, `json_edit` | Cue-free counterfactual dataset generation on cloned GitHub repos (`itsdangerous`, `click`, `iniconfig`). |
| `data/collect_rollouts.py` | `generate_organic_rollout`, `collect_organic_dataset` | Organic epsilon-greedy coding rollouts with dead ends, partial fixes, and parallel attribution. |
| `models/causal_prm.py` | `CausalPRM`, `format_prm_prompt`, `predict_details` | Multi-head `Qwen2.5` 4-bit QLoRA PRM (`value_head`, `redundancy_head`, `break_head`, `"Causal score:"` pooling). |
| `models/train_causal_prm.py` | `run_training_pipeline`, `find_best_threshold`, `compute_ece` | `pos_weight`-balanced Huber + aux BCE training (`5x` head LR), calibration plotting, checkpoint export. |
| `models/baselines.py` | `train_mc_outcome_prm`, `train_step_dpo_baseline`, `ZeroShotLLMCritic` | Controlled literature baselines for multi-seed benchmarking. |
| `rl/cipo_trainer.py` | `CIPOTrainer`, `compute_cipo_advantages` | Causal-Invariant Policy Optimization (GRPO with spurious-step bloat penalty). |
| `rl/closed_loop.py` | `ClosedLoopTrainer` | Self-improving `CausalMCTS` → Active Surgeon Auditing → `CIPO` → Online `Causal-PRM` distillation loop. |
| `search/causal_mcts.py` | `CausalMCTS`, `MCTSNode` | PUCT tree search backed by Git commit state rollback. |
| `agents/llm_coding_agent.py` | `LLMCodingAgent`, `parse_agent_action`, `compute_patch_bloat` | Unconstrained `SEARCH/REPLACE` + `BASH` ReAct coding agent with LOC churn tracking. |
| `eval/` | `verify_real_scaling.py`, `run_ablations.py`, `audit_transport.py`, `multiseed_eval.py`, `verify_theory_boundary.py`, `swebench_priority1.py` | Full evaluation, ablation, audit, multi-seed significance, theory boundary, and SWE-bench Lite suites. |
| `app/surgery_visualizer.py` | `build_app`, `inspect_step_details`, `score_live_step` | Dark-slate Gradio Surgery Inspector, Benchmark Dashboard, and on-demand live PRM scorer. |
| `docs/` | [`THEOREM1_AND_BOUNDARY.md`](docs/THEOREM1_AND_BOUNDARY.md), [`MODEL_AND_DATASET_CARD.md`](docs/MODEL_AND_DATASET_CARD.md) | Formal theory derivation + HuggingFace dataset and model cards. |

---

## 5. Interactive Trajectory Surgery Visualizer

**Live Demo (Hugging Face Spaces):** **[huggingface.co/spaces/Ramesh2004/my-causal-prm](https://huggingface.co/spaces/Ramesh2004/my-causal-prm)**

Or launch the dark-slate Gradio UI locally (`http://127.0.0.1:7860`):
```bash
python app/surgery_visualizer.py --port 7860
```
Features:
- **Tab 1 — Trajectory Surgery Inspector:** Browse both `data/*.jsonl` trajectories and `results/*.json` traces, inspect color-coded step ribbons (**Pivotal** / **Coupled** / **Harmful** / **Distractor**), view `-`/`+` counterfactual AST diffs, and compare Causal-PRM vs. observational credit bar charts.
- **Tab 2 — Benchmarks & Calibration:** Displays live metrics from `results/p2_multiseed_summary.json`, `results/real_scaling_summary.json`, `results/p2_ablations.json`, `results/p3_theory_boundary.json`, and publication plots.
- **Tab 3 — Live Multi-Head Scorer:** Lazy-loads `checkpoints/causal_prm` on demand with an explicit **Unload / Free VRAM** control for low-VRAM GPUs.

---

## 6. Quickstart & Reproducibility

```bash
# 1. Install dependencies (install PyTorch for your CUDA/CPU platform, then:)
pip install -r requirements.txt

# 2. Run the full automated test suite (22/22 passing)
python -m pytest -v

# 3. Verify Theorem 1 monotonic & non-monotonic failure boundaries
python -m eval.verify_theory_boundary

# 4. Run Priority 2 component ablations & transport audit
python -m eval.run_ablations --T 32
python -m eval.audit_transport --jsonl_path data/real_train.jsonl

# 5. Run 3-seed unseen-repo benchmark + 4 literature baselines (CUDA GPU)
python -m eval.multiseed_eval --seeds 42 123 999 --epochs 6 --pos_weight 10.0
```

---

## 7. Docker & Cloud GPU Scaling

### Containerized Runner (`Dockerfile`)
```bash
docker build -t transport-causal-prm .
docker run --rm transport-causal-prm
docker run --rm -p 7860:7860 transport-causal-prm python app/surgery_visualizer.py --host 0.0.0.0 --port 7860
```

### Scaling to Larger Models & SWE-bench Lite
- **Google Colab Free T4 (15 GB VRAM / 12.7 GB RAM):** Upgrades `Causal-PRM` cleanly to `Qwen/Qwen2.5-1.5B-Instruct` or `3B`, and runs `Qwen/Qwen2.5-Coder-7B-Instruct` in 2-phase sequential Best-of-N mode (`swebench_priority1.py`).
- **A100 / H100 Cloud Pods:** Unlocks `Qwen2.5-Coder-32B` rollouts and 50–300 issue containerized `princeton-nlp/SWE-bench_Lite` evaluations:
```bash
python -m eval.swebench_priority1 \
  --policy_model Qwen/Qwen2.5-Coder-7B-Instruct \
  --swebench_lite --limit 50 --rollouts 8 --max_steps 10
```

---

## 8. License & Citation

Copyright © 2026 **Ramesh Das (IITG)**.  
Released under the [Apache-2.0 License](LICENSE).

```bibtex
@misc{das_2026_transport_causal_prm,
  author={Das, Ramesh (IITG)},
  title={Transport-Causal-PRM: Logarithmic Group-Testing Surgery and State-Transported Counterfactuals for Code Agent Credit Assignment},
  year={2026},
  note={Preprint / Open-Science Artifact}
}
```
