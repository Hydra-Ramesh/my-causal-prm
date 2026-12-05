import os
import tempfile
from agents.llm_coding_agent import LLMCodingAgent, parse_agent_action, compute_patch_bloat
from eval.swebench_priority1 import evaluate_priority1_benchmark


def test_parse_search_replace_and_bash():
    raw_edit = (
        "Let me fix that bug.\n"
        "EDIT: calc.py\n"
        "<<<<<<< SEARCH\n"
        "return 0\n"
        "=======\n"
        "return a + b\n"
        ">>>>>>> REPLACE\n"
    )
    act = parse_agent_action(raw_edit)
    assert act.startswith("JSON_EDIT::")
    assert '"path": "calc.py"' in act

    assert parse_agent_action("BASH: cat calc.py") == "cat calc.py"


def test_priority1_unconstrained_rollout_and_bon_bloat_benchmark():
    def scripted_llm(prompt: str, rollout_idx: int) -> str:
        # Rollout 0: noisy bloated failing trajectory; Rollout 1: clean concise fix
        if rollout_idx == 0:
            if "Recent[-1]" not in prompt and "Initial repository state" in prompt:
                return "BASH: ls"
            return "BASH: echo still guessing"
        if "Initial repository state" in prompt:
            return "BASH: cat app.py"
        return (
            "EDIT: app.py\n"
            "<<<<<<< SEARCH\n"
            "def add(a, b):\n    return 0\n"
            "=======\n"
            "def add(a, b):\n    return a + b\n"
            ">>>>>>> REPLACE\n"
        )

    with tempfile.TemporaryDirectory() as tmp:
        repo_src = os.path.join(tmp, "mini_repo")
        os.makedirs(repo_src)
        with open(os.path.join(repo_src, "app.py"), "w", encoding="utf-8") as f:
            f.write("def add(a, b):\n    return 0\n")
        with open(os.path.join(repo_src, "test_app.py"), "w", encoding="utf-8") as f:
            f.write("import app\ndef test_add():\n    assert app.add(2, 3) == 5\n")

        tasks = [{
            "instance_id": "mini__add-bug",
            "repo": "mini/repo",
            "src_dir": repo_src,
            "test_file": "test_app.py",
            "hint_files": ["app.py"],
            "mutations": [("app.py", "def add(a, b):", "def add(a, b):")],
            "problem_statement": "Fix app.add(a, b) so it returns a + b.",
            "source_type": "local_real_repo",
        }]

        agent = LLMCodingAgent(custom_generator=scripted_llm)
        causal_scorer = lambda hist, act: 1.0 if act.startswith("JSON_EDIT::") else 0.0
        agent_scorer = lambda hist, act: 0.9 if "echo still guessing" in act else 0.2

        summary = evaluate_priority1_benchmark(
            tasks=tasks,
            agent=agent,
            causal_scorer=causal_scorer,
            agent_scorer=agent_scorer,
            num_rollouts=2,
            max_steps=4,
            max_workers=2,
            save_jsonl_path=os.path.join(tmp, "out.jsonl"),
            save_summary_path=os.path.join(tmp, "summary.json"),
        )
        assert summary["greedy_pass_at_1"] == 0.0
        assert summary["agent_prm_bon_pass_at_1"] == 0.0
        assert summary["causal_prm_bon_pass_at_1"] == 1.0
        assert summary["avg_steps"]["causal_prm_bon"] <= summary["avg_steps"]["greedy"]
        assert compute_patch_bloat([{"action": "ls"}])["edit_steps"] == 0.0