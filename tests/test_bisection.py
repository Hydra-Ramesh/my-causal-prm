import json
import pytest
from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from causal.group_bisection import GroupTestingCausalSurgeon


def j_edit(path, old, new):
    return "JSON_EDIT::" + json.dumps({"path": path, "old": old, "new": new})


def test_group_bisection_and_epistatic_credit():
    with LocalGitSandbox() as sb:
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

        assert scores[3] == 0.5 and scores[9] == 0.5, f"Expected 0.5/0.5, got {scores[3]}, {scores[9]}"
        assert scores[13] == 1.0, f"Expected 1.0, got {scores[13]}"
        for i in range(16):
            if i not in (3, 9, 13):
                assert scores[i] == 0.0, f"Distractor {i} got {scores[i]}"


def test_higher_order_three_step_epistatic_coalition():
    """Verifies k=3 coupled dependency chain gets exact 1/3 Shapley credit each."""
    with LocalGitSandbox() as sb:
        sb.write_file(
            "app.py",
            "# slot_1\n"
            "# slot_2\n"
            "def solve(x):\n"
            "    return 0\n",
        )
        sb.write_file(
            "test_app.py",
            "import app\nassert app.solve(4) == 10\n",
        )
        sb.set_baseline()

        trajectory = [{"action": "ls"} for _ in range(12)]
        trajectory[2] = {"action": j_edit("app.py", "# slot_1", "def step_one(x):\n    return x + 1")}
        trajectory[5] = {"action": j_edit("app.py", "# slot_2", "def step_two(x):\n    return step_one(x) * 2")}
        trajectory[9] = {"action": j_edit("app.py", "def solve(x):\n    return 0", "def solve(x):\n    return step_two(x)")}

        tr = StateTransporter(sb)
        surgeon = GroupTestingCausalSurgeon(sb, tr, "python test_app.py")
        scores = surgeon.attribute_trajectory(trajectory)

        for idx in (2, 5, 9):
            assert scores[idx] == pytest.approx(1.0 / 3.0, abs=0.01), f"Step {idx} got {scores[idx]}"
        assert sum(scores) == pytest.approx(1.0, abs=0.01)


def test_graded_test_progress_partial_credit():
    """Verifies graded passed/total pytest fraction attributes partial fixes accurately."""
    with LocalGitSandbox() as sb:
        sb.write_file("calc.py", "def add(a, b):\n    return 0\n\ndef mul(a, b):\n    return 0\n")
        sb.write_file(
            "test_calc.py",
            "import calc\n"
            "def test_add_pos(): assert calc.add(2, 3) == 5\n"
            "def test_add_neg(): assert calc.add(-1, 4) == 3\n"
            "def test_mul(): assert calc.mul(3, 4) == 12\n",
        )
        sb.set_baseline()

        trajectory = [
            {"action": "ls"},
            {"action": j_edit("calc.py", "def add(a, b):\n    return 0", "def add(a, b):\n    return a + b")},
            {"action": "echo partial"},
        ]
        tr = StateTransporter(sb)
        surgeon = GroupTestingCausalSurgeon(sb, tr, "pytest test_calc.py -q", reward_mode="graded")
        scores = surgeon.attribute_trajectory(trajectory)

        assert scores[0] == 0.0 and scores[2] == 0.0
        assert scores[1] == pytest.approx(2.0 / 3.0, abs=0.01), f"Expected ~0.667 partial credit, got {scores[1]}"


def test_parallel_worktree_bisection_matches_sequential():
    with LocalGitSandbox() as sb:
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
        seq_surgeon = GroupTestingCausalSurgeon(sb, tr, "python test_app.py", max_workers=1)
        seq_scores = seq_surgeon.attribute_trajectory(trajectory)

        par_surgeon = GroupTestingCausalSurgeon(sb, tr, "python test_app.py", max_workers=2)
        par_scores = par_surgeon.attribute_trajectory(trajectory)

        assert par_scores == seq_scores
        assert par_surgeon.replay_count == seq_surgeon.replay_count


def test_multilang_progress_parsers():
    cargo_out = "test result: FAILED. 3 passed; 1 failed; 0 ignored;"
    go_out = "--- PASS: TestAlpha (0.00s)\n--- PASS: TestBeta (0.00s)\n--- FAIL: TestGamma (0.01s)"
    assert LocalGitSandbox.parse_test_progress(1, cargo_out) == pytest.approx(0.75, abs=1e-4)
    assert LocalGitSandbox.parse_test_progress(1, go_out) == pytest.approx(2.0 / 3.0, abs=1e-4)