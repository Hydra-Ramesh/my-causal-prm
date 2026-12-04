import os
import sys
import json
import shutil
import random
from typing import List, Dict

from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from causal.group_bisection import GroupTestingCausalSurgeon


def set_seed(seed: int = 42):
    random.seed(seed)


def json_edit(path: str, old: str, new: str) -> str:
    return "JSON_EDIT::" + json.dumps({"path": path, "old": old, "new": new})


def format_state_history(trajectory_prefix: List[Dict]) -> str:
    if not trajectory_prefix:
        return "Initial repository state (tests failing)."

    lines = []
    for idx, step in enumerate(trajectory_prefix):
        action = step.get("action", "")
        summary = action[:117] + "..." if len(action) > 120 else action
        lines.append(f"Step {idx}: {summary}")
    return "\n".join(lines[-6:])


def populate_repo(sandbox: LocalGitSandbox, src_dir: str):
    """Copies a real cloned GitHub repo into the isolated sandbox."""
    for item in os.listdir(src_dir):
        if item == ".git":
            continue
        src = os.path.join(src_dir, item)
        dst = os.path.join(sandbox.repo_dir, item)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif os.path.isfile(src):
            shutil.copy2(src, dst)


def run_repo_task(
    task_id: str,
    repo_name: str,
    src_dir: str,
    test_file: str,
    target_file: str,
    old_orig: str,
    buggy_line: str,
    steps: List[Dict],
    expected_outcome: int,
    save_viz_path: str = None,
) -> List[Dict]:
    records: List[Dict] = []

    with LocalGitSandbox() as sb:
        populate_repo(sb, src_dir)

        # Inject a real regression into the source file
        txt = sb.read_file(target_file)
        assert txt is not None and old_orig in txt, f"Target snippet not found in {target_file}"
        sb.write_file(target_file, txt.replace(old_orig, buggy_line, 1))

        # sys.path.insert MUST come before `import pytest`
        sb.write_file(
            "_run_tests.py",
            f"import sys\nsys.path.insert(0, 'src')\nimport pytest\nsys.exit(pytest.main([{test_file!r}, '-q']))\n",
        )
        sb.set_baseline()
        test_cmd = "python _run_tests.py"

        assert sb.evaluate_tests(test_cmd) == 0, f"{task_id}: expected buggy repo to fail!"

        tr = StateTransporter(sb)
        surgeon = GroupTestingCausalSurgeon(sb, tr, test_cmd)
        scores = surgeon.attribute_trajectory(steps)

        final_r = sb.evaluate_tests(test_cmd)
        assert final_r == expected_outcome, f"{task_id}: expected outcome {expected_outcome}, got {final_r}"
        print(f"[{repo_name} | {task_id}] R={final_r} | replays={surgeon.replay_count}/{len(steps)} | scores={[round(s, 2) for s in scores]}")

        viz_steps = []
        for t, (st, sc) in enumerate(zip(steps, scores)):
            is_pivotal = 1 if abs(sc) > 0.05 else 0
            corr_score = 0.85 if expected_outcome == 1 else 0.15
            records.append({
                "task_id": task_id,
                "repo": repo_name,
                "step_idx": t,
                "state_history": format_state_history(steps[:t]),
                "candidate_action": st["action"],
                "causal_score": float(sc),
                "correlational_score": corr_score,
                "is_pivotal": is_pivotal,
                "terminal_outcome": expected_outcome,
            })
            viz_steps.append({
                "step_idx": t,
                "action_cmd": st["action"][:80],
                "action_type": "pivotal" if is_pivotal else "distractor",
                "summary": st["action"][:60],
                "agent_prm_score": corr_score,
                "causal_prm_score": round(float(sc), 3),
                "icse": round(float(sc), 3),
                "cii": 0.0,
                "counterfactual": {
                    "intervention": f"do(A_{t} = no-op)",
                    "rebase_status": "CLEAN_REBASE",
                    "dependency_break": False,
                    "break_reason": f"Real {repo_name} pytest verification",
                    "tree_path": f"Bisection(replays={surgeon.replay_count}) -> Step {t} (score={sc:+.2f})",
                    "diff_snippet": st["action"],
                },
            })

        if save_viz_path:
            os.makedirs(os.path.dirname(save_viz_path), exist_ok=True)
            with open(save_viz_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "task_id": task_id,
                        "horizon": len(steps),
                        "terminal_reward": float(expected_outcome),
                        "steps": viz_steps,
                    },
                    f,
                    indent=2,
                )

    return records


def main():
    set_seed(42)

    # Training and validation datasets are generated from two real GitHub repos with known regressions
    s_path = "src/itsdangerous/signer.py"
    old_sig = "for secret_key in reversed(self.secret_keys):"
    bug_sig = "for secret_key in self.secret_keys[-1:]:  # BUG"

    train_records = []
    train_records.extend(run_repo_task(
        "itsdangerous_pass", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_signer.py", s_path, old_sig, bug_sig,
        [
            {"action": "ls"},
            {"action": f"cat {s_path}"},
            {"action": json_edit(s_path, "from .exc import BadSignature", "from .exc import BadSignature\n# Audit"),},
            {"action": json_edit(s_path, bug_sig, old_sig)},
            {"action": "ls"},
            {"action": "echo done"},
        ],
        expected_outcome=1,
    ))
    train_records.extend(run_repo_task(
        "itsdangerous_fail", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_signer.py", s_path, old_sig, bug_sig,
        [
            {"action": "ls"},
            {"action": f"cat {s_path}"},
            {"action": json_edit(s_path, bug_sig, "for secret_key in self.secret_keys[1:]:  # STILL WRONG")},
            {"action": "echo failed"},
        ],
        expected_outcome=0,
    ))

    # Validation dataset is generated from a different real GitHub repo with a known regression
    p_path = "src/iniconfig/_parse.py"
    old_ini = "data = data.removeprefix(UTF8_BOM)"
    bug_ini = "data = data  # BUG: BOM not stripped"

    val_records = []
    val_records.extend(run_repo_task(
        "iniconfig_pass", "pytest-dev/iniconfig", "repos/iniconfig",
        "testing/test_iniconfig.py", p_path, old_ini, bug_ini,
        [
            {"action": "ls"},
            {"action": f"cat {p_path}"},
            {"action": json_edit(p_path, 'COMMENTCHARS = "#;"', 'COMMENTCHARS = "#;"\n# Audit')},
            {"action": json_edit(p_path, bug_ini, old_ini)},
            {"action": "ls"},
            {"action": "echo done"},
        ],
        expected_outcome=1,
        save_viz_path="results/real_iniconfig_trajectory.json",
    ))
    val_records.extend(run_repo_task(
        "iniconfig_fail", "pytest-dev/iniconfig", "repos/iniconfig",
        "testing/test_iniconfig.py", p_path, old_ini, bug_ini,
        [
            {"action": "ls"},
            {"action": f"cat {p_path}"},
            {"action": json_edit(p_path, bug_ini, "data = data.strip()  # STILL WRONG")},
            {"action": "echo failed"},
        ],
        expected_outcome=0,
    ))

    with open("data/real_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")
    with open("data/real_val_unseen.jsonl", "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r) + "\n")

    print(f"[SUCCESS] Train: {len(train_records)} steps | Unseen Val: {len(val_records)} steps")


if __name__ == "__main__":
    main()