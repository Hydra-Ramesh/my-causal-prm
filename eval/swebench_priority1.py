import os
import sys
import json
import subprocess
import argparse
from typing import Callable, Dict, List, Optional, Tuple
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from causal.group_bisection import GroupTestingCausalSurgeon
from agents.llm_coding_agent import LLMCodingAgent, compute_patch_bloat
from data.build_real_dataset import populate_repo, format_state_history
from models.causal_prm import CausalPRM


def load_swebench_hf_tasks(dataset_name: str = "princeton-nlp/SWE-bench_Lite", split: str = "test", limit: int = 10) -> List[Dict]:
    """Loads real SWE-bench issues via HuggingFace `datasets`."""
    from datasets import load_dataset
    ds = load_dataset(dataset_name, split=split)
    tasks = []
    for row in ds.select(range(min(limit, len(ds)))):
        f2p = row.get("FAIL_TO_PASS", "[]")
        if isinstance(f2p, str):
            try:
                f2p = json.loads(f2p)
            except Exception:
                f2p = []
        tasks.append({
            "instance_id": row["instance_id"],
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "problem_statement": row["problem_statement"],
            "test_patch": row.get("test_patch", ""),
            "fail_to_pass": f2p,
            "source_type": "huggingface_swebench",
        })
    return tasks


def load_local_real_swebench_tasks() -> List[Dict]:
    """Offline SWE-bench-schema tasks backed by real cloned GitHub repositories."""
    return [
        {
            "instance_id": "pallets__itsdangerous-signer-keyorder",
            "repo": "pallets/itsdangerous",
            "src_dir": "repos/itsdangerous",
            "test_file": "tests/test_itsdangerous/test_signer.py",
            "hint_files": ["src/itsdangerous/signer.py"],
            "mutations": [
                ("src/itsdangerous/signer.py", "for secret_key in reversed(self.secret_keys):", "for secret_key in self.secret_keys[-1:]:")
            ],
            "problem_statement": (
                "Signer signature verification fails when multiple secret_keys are configured "
                "because unsign() only checks the newest key instead of iterating reversed(self.secret_keys) "
                "in src/itsdangerous/signer.py."
            ),
            "source_type": "local_real_repo",
        },
        {
            "instance_id": "pallets__click-usage-rstrip",
            "repo": "pallets/click",
            "src_dir": "repos/click",
            "test_file": "tests/test_formatting.py",
            "hint_files": ["src/click/formatting.py"],
            "mutations": [
                ("src/click/formatting.py", 'self.write(usage_prefix.rstrip(" "))', "self.write(usage_prefix)")
            ],
            "problem_statement": (
                "HelpFormatter.write_usage emits trailing whitespace when args is empty "
                "in src/click/formatting.py instead of calling usage_prefix.rstrip(' ')."
            ),
            "source_type": "local_real_repo",
        },
        {
            "instance_id": "pytest-dev__iniconfig-utf8-bom",
            "repo": "pytest-dev/iniconfig",
            "src_dir": "repos/iniconfig",
            "test_file": "testing/test_iniconfig.py",
            "hint_files": ["src/iniconfig/_parse.py"],
            "mutations": [
                ("src/iniconfig/_parse.py", "data = data.removeprefix(UTF8_BOM)", 'data = data.removeprefix("\\x00")')
            ],
            "problem_statement": (
                "parse_ini_data in src/iniconfig/_parse.py fails to strip UTF8_BOM from input files, "
                "breaking BOM-encoded ini files."
            ),
            "source_type": "local_real_repo",
        },
    ]


def setup_task_sandbox(task: Dict, cache_dir: str = "data/swebench_repos") -> Tuple[LocalGitSandbox, str, List[str]]:
    """Checks out either a real SWE-bench commit or a local real-repo bug in LocalGitSandbox."""
    sb = LocalGitSandbox()
    if task.get("source_type") == "huggingface_swebench":
        repo_slug = task["repo"].replace("/", "__")
        mirror_dir = os.path.join(cache_dir, repo_slug)
        if not os.path.isdir(mirror_dir):
            os.makedirs(cache_dir, exist_ok=True)
            subprocess.run(["git", "clone", f"https://github.com/{task['repo']}.git", mirror_dir], check=True)
        subprocess.run(["git", "clone", mirror_dir, sb.repo_dir + "_tmp"], check=True)
        subprocess.run(["git", "-C", sb.repo_dir + "_tmp", "checkout", "-f", task["base_commit"]], check=True)
        populate_repo(sb, sb.repo_dir + "_tmp")
        if task.get("test_patch"):
            sb.write_file("_swe_test.patch", task["test_patch"])
            sb.run_git("apply", "_swe_test.patch", check=False)
            if os.path.exists(os.path.join(sb.repo_dir, "_swe_test.patch")):
                os.remove(os.path.join(sb.repo_dir, "_swe_test.patch"))
        sb.set_baseline()
        targets = " ".join(task.get("fail_to_pass", [])[:4])
        test_cmd = f"pytest -q {targets}".strip()
        return sb, test_cmd, []

    populate_repo(sb, task["src_dir"])
    for target_file, old_orig, buggy_line in task["mutations"]:
        txt = sb.read_file(target_file)
        assert txt is not None and old_orig in txt, f"Snippet not found in {target_file}"
        sb.write_file(target_file, txt.replace(old_orig, buggy_line, 1))
    sb.write_file(
        "_run_tests.py",
        f"import sys\nsys.path.insert(0, 'src')\nimport pytest\nsys.exit(pytest.main([{task['test_file']!r}, '-q']))\n",
    )
    sb.set_baseline()
    return sb, "python _run_tests.py", task.get("hint_files", [])


def score_rollout_mean(scorer: Callable[[str, str], float], trajectory: List[Dict]) -> float:
    if not trajectory:
        return -1.0
    scores = [scorer(format_state_history(trajectory[:t]), st["action"]) for t, st in enumerate(trajectory)]
    return float(sum(scores) / len(scores))


def evaluate_priority1_benchmark(
    tasks: List[Dict],
    agent: LLMCodingAgent,
    causal_scorer: Optional[Callable[[str, str], float]] = None,
    agent_scorer: Optional[Callable[[str, str], float]] = None,
    causal_ckpt: Optional[str] = None,
    agent_ckpt: Optional[str] = None,
    num_rollouts: int = 4,
    max_steps: int = 6,
    max_workers: int = 2,
    save_jsonl_path: str = "data/swebench_organic_causal.jsonl",
    save_summary_path: str = "results/priority1_swebench_eval.json",
) -> Dict:
    # Phase 1: Collect unconstrained rollouts + audit with GroupTestingCausalSurgeon (only agent in VRAM)
    staged = []
    audited_records: List[Dict] = []

    for task in tasks:
        sb, test_cmd, hint_files = setup_task_sandbox(task)
        try:
            rollouts = []
            for r_idx in range(num_rollouts):
                traj, prog, passed = agent.run_rollout(
                    sb, task["problem_statement"], test_cmd,
                    hint_files=hint_files, max_steps=max_steps, rollout_idx=r_idx,
                )
                bloat = compute_patch_bloat(traj)
                rollouts.append({"traj": traj, "prog": prog, "passed": passed, "bloat": bloat})

            audit_target = max(rollouts, key=lambda r: (r["passed"], r["prog"], -len(r["traj"])))
            tr = StateTransporter(sb)
            surgeon = GroupTestingCausalSurgeon(sb, tr, test_cmd, reward_mode="graded", max_workers=max_workers)
            causal_labels = surgeon.attribute_trajectory(audit_target["traj"])

            for t, (st, sc) in enumerate(zip(audit_target["traj"], causal_labels)):
                is_piv = 1 if abs(sc) > 0.05 else 0
                audited_records.append({
                    "task_id": task["instance_id"],
                    "repo": task["repo"],
                    "step_idx": t,
                    "state_history": format_state_history(audit_target["traj"][:t]),
                    "candidate_action": st["action"],
                    "causal_score": float(sc),
                    "is_pivotal": is_piv,
                    "is_redundant_edit": 1.0 - float(is_piv),
                    "will_break_downstream": 1.0 if t in surgeon.dependency_graph else 0.0,
                    "terminal_outcome": audit_target["passed"],
                })

            staged.append({
                "task": task,
                "rollouts": rollouts,
                "audit_replays": surgeon.replay_count,
                "audit_causal_scores": causal_labels,
            })
        finally:
            sb.cleanup()

    # Free policy model VRAM before loading PRM critics
    agent.release()

    # Phase 2: Score rollouts sequentially with Causal-PRM then AgentPRM
    if causal_scorer is None and causal_ckpt:
        c_model = CausalPRM.from_checkpoint(causal_ckpt, load_in_4bit=torch.cuda.is_available())
        for item in staged:
            for r in item["rollouts"]:
                r["causal_rank_score"] = score_rollout_mean(c_model.predict_score, r["traj"]) - 0.03 * r["bloat"]["total_steps"]
        del c_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for item in staged:
            for r in item["rollouts"]:
                r["causal_rank_score"] = score_rollout_mean(causal_scorer, r["traj"]) - 0.03 * r["bloat"]["total_steps"]

    if agent_scorer is None and agent_ckpt:
        a_model = CausalPRM.from_checkpoint(agent_ckpt, load_in_4bit=torch.cuda.is_available())
        for item in staged:
            for r in item["rollouts"]:
                r["agent_rank_score"] = score_rollout_mean(a_model.predict_score, r["traj"])
        del a_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for item in staged:
            for r in item["rollouts"]:
                r["agent_rank_score"] = score_rollout_mean(agent_scorer, r["traj"])

    results_per_task = []
    greedy_pass, agent_bon_pass, causal_bon_pass = 0, 0, 0
    greedy_steps, agent_steps, causal_steps = [], [], []
    greedy_loc, agent_loc, causal_loc = [], [], []

    for item in staged:
        task = item["task"]
        rollouts = item["rollouts"]
        pick_greedy = rollouts[0]
        pick_agent = max(rollouts, key=lambda r: r["agent_rank_score"])
        pick_causal = max(rollouts, key=lambda r: r["causal_rank_score"])

        greedy_pass += pick_greedy["passed"]
        agent_bon_pass += pick_agent["passed"]
        causal_bon_pass += pick_causal["passed"]

        greedy_steps.append(pick_greedy["bloat"]["total_steps"])
        agent_steps.append(pick_agent["bloat"]["total_steps"])
        causal_steps.append(pick_causal["bloat"]["total_steps"])

        greedy_loc.append(pick_greedy["bloat"]["loc_churn"])
        agent_loc.append(pick_agent["bloat"]["loc_churn"])
        causal_loc.append(pick_causal["bloat"]["loc_churn"])

        results_per_task.append({
            "instance_id": task["instance_id"],
            "greedy_pass": pick_greedy["passed"],
            "agent_bon_pass": pick_agent["passed"],
            "causal_bon_pass": pick_causal["passed"],
            "audit_replays": item["audit_replays"],
            "audit_causal_scores": item["audit_causal_scores"],
        })
        print(
            f"[{task['instance_id']}] Greedy={pick_greedy['passed']} (edits={pick_greedy['bloat']['edit_steps']:.0f}) | "
            f"AgentPRM-BoN={pick_agent['passed']} (steps={pick_agent['bloat']['total_steps']:.0f}, edits={pick_agent['bloat']['edit_steps']:.0f}) | "
            f"CausalPRM-BoN={pick_causal['passed']} (steps={pick_causal['bloat']['total_steps']:.0f}, edits={pick_causal['bloat']['edit_steps']:.0f}) | "
            f"AuditReplays={item['audit_replays']}"
        )

    n = max(1, len(tasks))
    summary = {
        "num_tasks": len(tasks),
        "num_rollouts_per_task": num_rollouts,
        "greedy_pass_at_1": round(greedy_pass / n, 4),
        "agent_prm_bon_pass_at_1": round(agent_bon_pass / n, 4),
        "causal_prm_bon_pass_at_1": round(causal_bon_pass / n, 4),
        "avg_steps": {
            "greedy": round(sum(greedy_steps) / n, 2),
            "agent_prm_bon": round(sum(agent_steps) / n, 2),
            "causal_prm_bon": round(sum(causal_steps) / n, 2),
        },
        "avg_loc_churn": {
            "greedy": round(sum(greedy_loc) / n, 2),
            "agent_prm_bon": round(sum(agent_loc) / n, 2),
            "causal_prm_bon": round(sum(causal_loc) / n, 2),
        },
        "per_task": results_per_task,
    }

    if save_jsonl_path:
        os.makedirs(os.path.dirname(save_jsonl_path) or ".", exist_ok=True)
        with open(save_jsonl_path, "w", encoding="utf-8") as f:
            for r in audited_records:
                f.write(json.dumps(r) + "\n")
    if save_summary_path:
        os.makedirs(os.path.dirname(save_summary_path) or ".", exist_ok=True)
        with open(save_summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("\n=== Priority 1 End-to-End Resolve Rate & Bloat Summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_dataset", type=str, default=None, help="e.g. princeton-nlp/SWE-bench_Lite")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--policy_model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--causal_ckpt", type=str, default="checkpoints/causal_prm")
    parser.add_argument("--agent_ckpt", type=str, default="checkpoints/causal_prm_agent_baseline")
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=6)
    args = parser.parse_args()

    tasks = load_swebench_hf_tasks(args.hf_dataset, limit=args.limit) if args.hf_dataset else load_local_real_swebench_tasks()

    agent = LLMCodingAgent(model_name=args.policy_model, load_in_4bit=torch.cuda.is_available(), temperature=0.7)
    evaluate_priority1_benchmark(
        tasks=tasks,
        agent=agent,
        causal_ckpt=args.causal_ckpt,
        agent_ckpt=args.agent_ckpt,
        num_rollouts=args.rollouts,
        max_steps=args.max_steps,
        max_workers=2,
    )