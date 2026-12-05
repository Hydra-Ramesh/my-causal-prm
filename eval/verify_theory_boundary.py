import os
import sys
import json
import math
from typing import Dict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from causal.group_bisection import GroupTestingCausalSurgeon
from data.build_real_dataset import json_edit


def verify_monotonic_regime(T: int = 16) -> Dict:
    with LocalGitSandbox() as sb:
        sb.write_file("math_mod.py", "def add(a, b):\n    return 0\n\ndef mul(a, b):\n    return 0\n")
        sb.write_file(
            "test_math.py",
            "import math_mod\ndef test_add(): assert math_mod.add(2, 3) == 5\n"
            "def test_mul(): assert math_mod.mul(3, 4) == 12\n",
        )
        sb.set_baseline()

        traj = [{"action": "ls"} for _ in range(T)]
        traj[3] = {"action": json_edit("math_mod.py", "def add(a, b):\n    return 0", "def add(a, b):\n    return a + b")}
        traj[11] = {"action": json_edit("math_mod.py", "def mul(a, b):\n    return 0", "def mul(a, b):\n    return a * b")}

        tr = StateTransporter(sb)
        surgeon = GroupTestingCausalSurgeon(sb, tr, "pytest test_math.py -q", reward_mode="graded")
        scores = surgeon.attribute_trajectory(traj)
        k = 2
        bound = int(2 * k * math.log2(T / k) + k * k)
        return {
            "T": T,
            "k": k,
            "replays": surgeon.replay_count,
            "theorem1_bound": bound,
            "within_bound": surgeon.replay_count <= bound,
            "credit_sum": round(sum(scores), 4),
            "pivotal_steps": [i for i, s in enumerate(scores) if abs(s) > 0.05],
        }


def verify_epistatic_shapley_regime() -> Dict:
    with LocalGitSandbox() as sb:
        sb.write_file("pipe.py", "# slot1\n# slot2\ndef run(x):\n    return 0\n")
        sb.write_file("test_pipe.py", "import pipe\nassert pipe.run(5) == 12\n")
        sb.set_baseline()

        traj = [{"action": "ls"} for _ in range(8)]
        traj[1] = {"action": json_edit("pipe.py", "# slot1", "def step1(x):\n    return x + 1")}
        traj[3] = {"action": json_edit("pipe.py", "# slot2", "def step2(x):\n    return step1(x) * 2")}
        traj[6] = {"action": json_edit("pipe.py", "def run(x):\n    return 0", "def run(x):\n    return step2(x)")}

        tr = StateTransporter(sb)
        surgeon = GroupTestingCausalSurgeon(sb, tr, "python test_pipe.py", epistatic_mode="dependency")
        scores = surgeon.attribute_trajectory(traj)
        return {
            "node_credits": [round(scores[i], 4) for i in (1, 3, 6)],
            "shapley_sum": round(sum(scores), 4),
            "shapley_efficiency_error": round(abs(sum(scores) - 1.0), 4),
            "replays": surgeon.replay_count,
        }


def verify_non_monotonic_masking_boundary() -> Dict:
    # 3a: Regression masking (step 1 fixes, step 5 breaks -> R_orig = 0)
    with LocalGitSandbox() as sb:
        sb.write_file("calc.py", "def add(a, b):\n    return 0\n")
        sb.write_file("test_calc.py", "import calc\nassert calc.add(2, 3) == 5\n")
        sb.set_baseline()

        traj_reg = [{"action": "ls"} for _ in range(8)]
        traj_reg[1] = {"action": json_edit("calc.py", "def add(a, b):\n    return 0", "def add(a, b):\n    return a + b")}
        traj_reg[5] = {"action": json_edit("calc.py", "return a + b", "return a - b")}

        tr = StateTransporter(sb)
        surgeon = GroupTestingCausalSurgeon(sb, tr, "python test_calc.py")
        reg_scores = surgeon.attribute_trajectory(traj_reg)

    # 3b: Within-block balanced cancellation on graded tests inside left block [0..4)
    # Initial: test_a passes (1/2 = 0.5), test_b fails -> R_0 = 0.5.
    # Step 1 fixes test_b (+0.5); Step 2 breaks test_a (-0.5) -> R_orig = 0.5!
    # Omitting block [0..4) restores R = 0.5 -> Delta v([0..4)) = 0 -> pruned!
    with LocalGitSandbox() as sb:
        sb.write_file("mod.py", "def a():\n    return 1\n\ndef b():\n    return 0\n")
        sb.write_file(
            "test_mod.py",
            "import mod\ndef test_a(): assert mod.a() == 1\ndef test_b(): assert mod.b() == 2\n",
        )
        sb.set_baseline()

        traj_cancel = [{"action": "ls"} for _ in range(8)]
        traj_cancel[1] = {"action": json_edit("mod.py", "def b():\n    return 0", "def b():\n    return 2")}
        traj_cancel[2] = {"action": json_edit("mod.py", "def a():\n    return 1", "def a():\n    return 99")}

        tr = StateTransporter(sb)
        surgeon_cancel = GroupTestingCausalSurgeon(sb, tr, "pytest test_mod.py -q", reward_mode="graded")
        cancel_scores = surgeon_cancel.attribute_trajectory(traj_cancel)

    return {
        "regression_0_to_1_to_0": {
            "masked_fix_step1_score": reg_scores[1],
            "regression_break_step5_score": reg_scores[5],
            "break_detected": reg_scores[5] == -1.0,
        },
        "within_block_cancellation_A1_violation": {
            "block_0_to_4_scores": [round(s, 4) for s in cancel_scores[:4]],
            "pruned_due_to_zero_net_delta": all(abs(s) < 1e-6 for s in cancel_scores),
        },
    }


def run_boundary_suite(out_path: str = "results/p3_theory_boundary.json") -> Dict:
    report = {
        "regime_1_monotonic_separable": verify_monotonic_regime(T=16),
        "regime_2_epistatic_shapley_k3": verify_epistatic_shapley_regime(),
        "regime_3_non_monotonic_boundary": verify_non_monotonic_masking_boundary(),
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"[SUCCESS] Saved Priority 3 boundary report -> {out_path}")
    return report


if __name__ == "__main__":
    run_boundary_suite()
