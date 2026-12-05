import json
from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from models.causal_prm import CausalPRM
from rl.cipo_trainer import MockPolicyModel
from rl.closed_loop import ClosedLoopTrainer
from data.collect_rollouts import generate_organic_rollout


def j_edit(path, old, new):
    return "JSON_EDIT::" + json.dumps({"path": path, "old": old, "new": new})


def test_organic_rollout_and_closed_loop_round():
    prm = CausalPRM(is_mock=True)
    policy = MockPolicyModel()
    trainer = ClosedLoopTrainer(prm, policy, is_mock=True, max_workers=2)

    pool = [
        "ls",
        "cat app.py",
        j_edit("app.py", "def solve(x):\n    return 0", "def solve(x):\n    return x + 5"),
    ]

    def make_env():
        sb = LocalGitSandbox()
        sb.write_file("app.py", "def solve(x):\n    return 0\n")
        sb.write_file("test_app.py", "import app\nassert app.solve(4) == 9\n")
        sb.set_baseline()
        return sb

    # 1. Verify organic rollout collector
    with make_env() as sb:
        traj, outcome = generate_organic_rollout(
            sb, StateTransporter(sb), "python test_app.py", pool, max_steps=8
        )
        assert len(traj) >= 1 and outcome in (0.0, 1.0)

    # 2. Verify full closed-loop MCTS -> Active Audit -> CIPO -> Online PRM distillation
    stats = trainer.run_round(
        make_env,
        test_cmd="python test_app.py",
        action_generator=lambda depth: pool,
        num_rollouts=2,
        num_simulations=4,
    )
    assert stats["solved_rollouts"] >= 1
    assert stats["audit_replays"] > 0
    assert stats["buffer_size"] >= 2
    assert stats["prm_distill_loss"] >= 0.0