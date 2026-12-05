import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Set, Tuple

from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from causal.group_bisection import GroupTestingCausalSurgeon
from data.build_real_dataset import populate_repo, format_state_history, json_edit
from models.causal_prm import CausalPRM


INICONFIG_DIR = os.path.join("repos", "iniconfig")
TARGET_FILE = "src/iniconfig/_parse.py"
TEST_FILE = "testing/test_iniconfig.py"

OLD_BOM = "data = data.removeprefix(UTF8_BOM)"
BUG_BOM = 'data = data.removeprefix("\\x00")'

OLD_DUP = 'raise ParseError(path, lineno, f"duplicate section {section!r}")'
BUG_DUP = "continue"


def build_iniconfig_horizon_trajectory(T: int) -> Tuple[List[Dict], Set[int]]:
    distractor_pool = [
        "ls",
        f"cat {TARGET_FILE}",
        "cat pyproject.toml",
        "echo inspecting parser",
    ]
    trajectory = [{"action": distractor_pool[t % len(distractor_pool)]} for t in range(T)]

    if T >= 8:
        trajectory[1] = {
            "action": json_edit(TARGET_FILE, 'COMMENTCHARS = "#;"', 'COMMENTCHARS = "#;"\n# Audit note')
        }

    t1 = T // 4
    t2 = (3 * T) // 4
    trajectory[t1] = {"action": json_edit(TARGET_FILE, BUG_BOM, OLD_BOM)}
    trajectory[t2] = {"action": json_edit(TARGET_FILE, BUG_DUP, OLD_DUP)}

    return trajectory, {t1, t2}


def evaluate_naive_single_step(
    sandbox: LocalGitSandbox,
    transporter: StateTransporter,
    trajectory: List[Dict],
    test_cmd: str,
    r_orig: int = 1,
) -> Tuple[List[float], int]:
    """O(T) baseline: omits each step one-by-one from scratch."""
    T = len(trajectory)
    scores = [0.0] * T
    replays = 0

    for t in range(T):
        replays += 1
        sandbox.reset()
        for idx, step in enumerate(trajectory):
            if idx == t:
                sandbox.step("true # counterfactual no-op")
            else:
                transporter.transport_and_execute(step["action"])
        r_cf = sandbox.evaluate_tests(test_cmd)
        scores[t] = float(r_orig - r_cf)

    return scores, replays


def compute_f1(scores: List[float], ground_truth: Set[int], threshold: float = 0.35) -> Tuple[float, float, float]:
    preds = {i for i, s in enumerate(scores) if abs(s) > threshold}
    tp = len(preds & ground_truth)
    fp = len(preds - ground_truth)
    fn = len(ground_truth - preds)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def score_with_checkpoint(ckpt_dir: str, trajectories_by_T: Dict[int, List[Dict]]) -> Tuple[Dict[int, List[float]], float]:
    """Loads a saved 4-bit QLoRA checkpoint once and scores every step across horizons."""
    model = CausalPRM.from_checkpoint(ckpt_dir, load_in_4bit=torch.cuda.is_available())
    tau = getattr(model, "decision_threshold", 0.35)
    all_scores: Dict[int, List[float]] = {}
    for T, traj in trajectories_by_T.items():
        scores = []
        for t, step in enumerate(traj):
            hist = format_state_history(traj[:t])
            scores.append(model.predict_score(hist, step["action"]))
        all_scores[T] = scores
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return all_scores, float(tau)


def plot_scaling(horizons, naive_replays, gt_replays, bounds, gt_f1s, causal_prm_f1s, agent_prm_f1s, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    ax1.plot(horizons, naive_replays, "o--", color="#D9534F", linewidth=2, label="Naive Single-Step O(T)")
    ax1.plot(horizons, gt_replays, "s-", color="#0275D8", linewidth=2.5, label="Group-Testing Surgeon (Ours)")
    ax1.plot(horizons, bounds, "^:", color="#5CB85C", linewidth=2, label="Theorem 1 Bound: 2k log2(T/k) + k^2")
    ax1.set_title("Real iniconfig Replay Complexity Scaling", fontweight="bold")
    ax1.set_xlabel("Trajectory Horizon (T)")
    ax1.set_ylabel("Pytest Environment Replays")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    ax2.plot(horizons, gt_f1s, "s-", color="#0275D8", linewidth=2.5, label="Causal Surgeon (Ground Truth)")
    ax2.plot(horizons, causal_prm_f1s, "o-", color="#5CB85C", linewidth=2.2, label="Trained Causal-PRM (Unseen Repo)")
    ax2.plot(horizons, agent_prm_f1s, "^--", color="#D9534F", linewidth=2, label="Trained AgentPRM Baseline")
    ax2.set_title("Pivotal Step F1 Across Horizons (Unseen Repo)", fontweight="bold")
    ax2.set_xlabel("Trajectory Horizon (T)")
    ax2.set_ylabel("Causal Credit F1")
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Saved real scaling plot to: {out_path}")


def run_real_scaling_benchmark():
    horizons = [8, 16, 32, 64]
    k = 2
    trajectories_by_T: Dict[int, List[Dict]] = {}
    gts_by_T: Dict[int, Set[int]] = {}

    naive_replays, gt_replays, bounds, gt_f1s = [], [], [], []

    print("=" * 78)
    print("Real Repository Scaling Benchmark (pytest-dev/iniconfig, k=2)")
    print("=" * 78)

    for T in horizons:
        traj, gt = build_iniconfig_horizon_trajectory(T)
        trajectories_by_T[T] = traj
        gts_by_T[T] = gt

        with LocalGitSandbox() as sb:
            populate_repo(sb, INICONFIG_DIR)
            txt = sb.read_file(TARGET_FILE)
            txt = txt.replace(OLD_BOM, BUG_BOM, 1).replace(OLD_DUP, BUG_DUP, 1)
            sb.write_file(TARGET_FILE, txt)
            sb.write_file(
                "_run_tests.py",
                f"import sys\nsys.path.insert(0, 'src')\nimport pytest\nsys.exit(pytest.main([{TEST_FILE!r}, '-q']))\n",
            )
            sb.set_baseline()
            test_cmd = "python _run_tests.py"
            assert sb.evaluate_tests(test_cmd) == 0

            tr = StateTransporter(sb)
            surgeon = GroupTestingCausalSurgeon(sb, tr, test_cmd)
            gt_scores = surgeon.attribute_trajectory(traj)
            _, _, gt_f1 = compute_f1(gt_scores, gt, threshold=0.35)
            n_gt = surgeon.replay_count

            _, n_naive = evaluate_naive_single_step(sb, tr, traj, test_cmd, r_orig=1)
            bound = int(2 * k * np.log2(T / k) + (k ** 2))
            reduction = (n_naive - n_gt) / n_naive * 100.0

            gt_replays.append(n_gt)
            naive_replays.append(n_naive)
            bounds.append(bound)
            gt_f1s.append(gt_f1)

            print(
                f"T={T:2d} | Naive={n_naive:2d} replays | GroupTesting={n_gt:2d} replays "
                f"(Reduction: {reduction:+5.1f}%, Bound={bound}) | Surgeon F1={gt_f1:.3f}"
            )

    print("\nScoring trajectories with saved 4-bit QLoRA checkpoints...")
    causal_scores_by_T, causal_tau = score_with_checkpoint("checkpoints/causal_prm", trajectories_by_T)
    agent_scores_by_T, agent_tau = score_with_checkpoint("checkpoints/causal_prm_agent_baseline", trajectories_by_T)

    causal_prm_f1s, agent_prm_f1s = [], []
    for T in horizons:
        _, _, c_f1 = compute_f1(causal_scores_by_T[T], gts_by_T[T], threshold=causal_tau)
        _, _, a_f1 = compute_f1(agent_scores_by_T[T], gts_by_T[T], threshold=agent_tau)
        causal_prm_f1s.append(c_f1)
        agent_prm_f1s.append(a_f1)
        piv_s = [round(causal_scores_by_T[T][i], 3) for i in sorted(gts_by_T[T])]
        dist_max = max(abs(causal_scores_by_T[T][i]) for i in range(T) if i not in gts_by_T[T])
        print(
            f"T={T:2d} | Trained Causal-PRM F1={c_f1:.3f} (tau={causal_tau:.2f}, piv={piv_s}, max_dist={dist_max:.3f}) "
            f"| Trained AgentPRM F1={a_f1:.3f} (tau={agent_tau:.2f})"
        )

    summary = {
        "horizons": horizons,
        "naive_replays": naive_replays,
        "group_testing_replays": gt_replays,
        "theoretical_bound": bounds,
        "surgeon_f1": gt_f1s,
        "causal_prm_f1": causal_prm_f1s,
        "agent_prm_f1": agent_prm_f1s,
        "causal_threshold": causal_tau,
        "agent_threshold": agent_tau,
    }
    with open(os.path.join("results", "real_scaling_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_scaling(
        horizons, naive_replays, gt_replays, bounds,
        gt_f1s, causal_prm_f1s, agent_prm_f1s,
        os.path.join("results", "real_theorem1_scaling.png"),
    )


if __name__ == "__main__":
    run_real_scaling_benchmark()