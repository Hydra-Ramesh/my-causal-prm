import json
from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from causal.group_bisection import GroupTestingCausalSurgeon


def j_edit(path, old, new):
    return "JSON_EDIT::" + json.dumps({"path": path, "old": old, "new": new})


def test_group_bisection_and_epistatic_credit():
    with LocalGitSandbox() as sb:
        # 1. Buggy initial repo where fix_a and fix_b both return 0
        sb.write_file(
            "app.py",
            "# helper slot\n"
            "def fix_a(x):\n"
            "    return 0\n"
            "def fix_b(x):\n"
            "    return 0\n",
        )
        sb.write_file(
            "test_app.py",
            "import app\nassert app.fix_a(4) == 5\nassert app.fix_b(3) == 6\n",
        )
        sb.set_baseline()

        # 2. 16-step trajectory: 13 'ls' distractors + 1 coupled pair + 1 standalone fix
        trajectory = [{"action": "ls"} for _ in range(16)]
        trajectory[3] = {
            "action": j_edit("app.py", "# helper slot", "def helper(x):\n    return x + 1"),
            "step_type": "coupled_def",
            "pair_id": 1,
        }
        trajectory[9] = {
            "action": j_edit("app.py", "def fix_a(x):\n    return 0", "def fix_a(x):\n    return helper(x)"),
            "step_type": "coupled_call",
            "pair_id": 1,
        }
        trajectory[13] = {
            "action": j_edit("app.py", "def fix_b(x):\n    return 0", "def fix_b(x):\n    return x * 2"),
        }

        tr = StateTransporter(sb)
        surgeon = GroupTestingCausalSurgeon(sb, tr, "python test_app.py")
        scores = surgeon.attribute_trajectory(trajectory)

        # 3. Verify coupled credit (0.5 / 0.5), standalone fix (1.0), and distractors (0.0)
        assert scores[3] == 0.5 and scores[9] == 0.5, f"Expected 0.5/0.5, got {scores[3]}, {scores[9]}"
        assert scores[13] == 1.0, f"Expected 1.0, got {scores[13]}"
        for i in range(16):
            if i not in (3, 9, 13):
                assert scores[i] == 0.0, f"Distractor {i} got {scores[i]}"