import json
from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from search.causal_mcts import CausalMCTS


def test_causal_mcts_finds_fix():
    with LocalGitSandbox() as sb:
        sb.write_file("calc.py", "def add(a, b):\n    return a - b\n")
        sb.write_file("test_calc.py", "import calc\nassert calc.add(2, 3) == 5\n")
        sb.set_baseline()

        fix_cmd = 'JSON_EDIT::' + json.dumps({"path": "calc.py", "old": "return a - b", "new": "return a + b"})
        candidates = ["ls", "cat calc.py", fix_cmd]

        tr = StateTransporter(sb)
        mcts = CausalMCTS(
            sandbox=sb,
            transporter=tr,
            prm_scorer=lambda s, a: 1.0 if "return a + b" in a else 0.0,
            test_cmd="python test_calc.py",
            max_depth=3,
        )
        path, outcome = mcts.run_search(sb.initial_commit, lambda d: candidates, num_simulations=4)
        assert outcome == 1
        assert fix_cmd in path