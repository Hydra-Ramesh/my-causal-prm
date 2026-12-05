import numpy as np
from env.local_git_sandbox import LocalGitSandbox
from env.flakiness_guard import FlakyTestGuard
from models.baselines import train_mc_outcome_prm, train_step_dpo_baseline, ZeroShotLLMCritic
from eval.run_ablations import ablate_transport_ast_vs_line, ablate_reward_binary_vs_graded, ablate_epistatic_icse_vs_shapley
from eval.multiseed_eval import paired_bootstrap_auc_diff, mcnemar_test


def test_p2_literature_baselines_mock():
    recs = [
        {"state_history": "Initial", "candidate_action": "ls", "causal_score": 0.0, "terminal_outcome": 1},
        {"state_history": "Recent[-1]: ls", "candidate_action": "JSON_EDIT::fix", "causal_score": 1.0, "terminal_outcome": 1},
        {"state_history": "Initial", "candidate_action": "cat a.py", "causal_score": 0.0, "terminal_outcome": 0},
        {"state_history": "Recent[-1]: cat", "candidate_action": "echo bad", "causal_score": 0.0, "terminal_outcome": 0},
    ]
    _, mc_m, _ = train_mc_outcome_prm(recs, recs, epochs=1, is_mock=True)
    _, dpo_m, _ = train_step_dpo_baseline(recs, recs, epochs=1, is_mock=True)
    zs_m, _ = ZeroShotLLMCritic(is_mock=True).evaluate_records(recs)
    assert "auc" in mc_m and "auc" in dpo_m and "auc" in zs_m


def test_p2_flakiness_guard_catches_flaky_test():
    with LocalGitSandbox() as sb:
        sb.write_file(
            "flaky_check.py",
            "import os, sys\n"
            "flag = '.toggle'\n"
            "if os.path.exists(flag):\n"
            "    os.remove(flag)\n"
            "    sys.exit(0)\n"
            "open(flag, 'w').write('1')\n"
            "sys.exit(1)\n",
        )
        sb.set_baseline()
        guard = FlakyTestGuard(repeats=2)
        _, is_flaky = guard.evaluate_stable_binary(sb, "python flaky_check.py")
        assert is_flaky is True
        assert guard.stats()["flaky_events"] == 1.0


def test_p2_ablations_and_significance():
    ab_t = ablate_transport_ast_vs_line()
    assert ab_t["ast_and_dag"]["moved_ast_rebase_ok"] == 1
    assert ab_t["ast_and_dag"]["static_crossfile_break_caught"] == 1
    assert ab_t["line_only"]["static_crossfile_break_caught"] == 0

    ab_r = ablate_reward_binary_vs_graded()
    assert ab_r["binary"]["partial_fix_credit"] == 0.0
    assert abs(ab_r["graded"]["partial_fix_credit"] - 0.6667) < 0.02

    ab_e = ablate_epistatic_icse_vs_shapley()
    assert ab_e["icse_only"]["sum_error"] == 2.0
    assert ab_e["coalition_shapley_k3"]["sum_error"] < 0.02

    y = np.array([1, 1, 0, 0, 0, 1, 0, 0])
    a = np.array([0.9, 0.8, 0.1, 0.1, 0.2, 0.85, 0.05, 0.1])
    b = np.array([0.5, 0.4, 0.6, 0.5, 0.4, 0.5, 0.6, 0.5])
    boot = paired_bootstrap_auc_diff(y, a, b, n_boot=200)
    mc = mcnemar_test(y, (a > 0.5).astype(int), (b > 0.5).astype(int))
    assert boot["mean_diff"] > 0.0 and mc["p_value"] <= 1.0