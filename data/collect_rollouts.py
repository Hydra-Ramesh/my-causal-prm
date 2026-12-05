import os
import sys
import json
import random
from typing import Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter
from causal.group_bisection import GroupTestingCausalSurgeon
from data.build_real_dataset import populate_repo, format_state_history, json_edit


def generate_organic_rollout(
    sandbox: LocalGitSandbox,
    transporter: StateTransporter,
    test_cmd: str,
    action_pool: List[str],
    policy_scorer: Optional[Callable[[str, str], float]] = None,
    max_steps: int = 12,
    epsilon: float = 0.45,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict], float]:
    """Executes an organic epsilon-greedy coding rollout with dead ends and retries."""
    rng = rng or random.Random(42)
    trajectory: List[Dict] = []
    used_edits = set()

    for _ in range(max_steps):
        hist = format_state_history(trajectory)
        candidates = [a for a in action_pool if not (a.startswith("JSON_EDIT::") and a in used_edits)]
        if not candidates:
            candidates = list(action_pool)

        if policy_scorer is not None and rng.random() > epsilon:
            scored = [(policy_scorer(hist, act), act) for act in candidates]
            scored.sort(key=lambda x: x[0], reverse=True)
            top_k = scored[: min(2, len(scored))]
            action = rng.choice(top_k)[1]
        else:
            action = rng.choice(candidates)

        if action.startswith("JSON_EDIT::"):
            used_edits.add(action)

        transporter.transport_and_execute(action)
        trajectory.append({"action": action})

        progress = sandbox.evaluate_test_progress(test_cmd)
        if progress >= 1.0 - 1e-6:
            break

    final_progress = sandbox.evaluate_test_progress(test_cmd)
    return trajectory, float(final_progress)


def collect_organic_dataset(
    output_path: str = "data/organic_rollouts.jsonl",
    rollouts_per_task: int = 3,
    max_steps: int = 12,
    max_workers: int = 2,
    prm_scorer: Optional[Callable[[str, str], float]] = None,
    seed: int = 42,
) -> List[Dict]:
    rng = random.Random(seed)
    s_path = "src/itsdangerous/signer.py"
    e_path = "src/itsdangerous/encoding.py"
    f_path = "src/click/formatting.py"

    task_specs = [
        {
            "task_id": "organic_itsdangerous_signer",
            "repo": "pallets/itsdangerous",
            "src_dir": "repos/itsdangerous",
            "test_file": "tests/test_itsdangerous/test_signer.py",
            "mutations": [
                (s_path, "for secret_key in reversed(self.secret_keys):", "for secret_key in self.secret_keys[-1:]:"),
            ],
            "action_pool": [
                "ls",
                f"cat {s_path}",
                "cat src/itsdangerous/serializer.py",
                "echo checking signature verification",
                json_edit(s_path, "from .exc import BadSignature", "from .exc import BadSignature\n_UNUSED_FLAG = False"),
                json_edit(s_path, "for secret_key in self.secret_keys[-1:]:", "for secret_key in self.secret_keys[1:]:"),
                json_edit(s_path, "for secret_key in self.secret_keys[-1:]:", "for secret_key in reversed(self.secret_keys):"),
            ],
        },
        {
            "task_id": "organic_itsdangerous_urlsafe",
            "repo": "pallets/itsdangerous",
            "src_dir": "repos/itsdangerous",
            "test_file": "tests/test_itsdangerous/test_url_safe.py",
            "mutations": [
                (e_path, '    string += b"=" * (-len(string) % 4)', '    string = string.rstrip(b"=")')
            ],
            "action_pool": [
                "ls",
                f"cat {e_path}",
                "cat src/itsdangerous/url_safe.py",
                "echo inspecting padding",
                json_edit(e_path, '    string = string.rstrip(b"=")', '    string += b"=" * (len(string) % 2)'),
                json_edit(e_path, '    string = string.rstrip(b"=")', '    string += b"=" * (-len(string) % 4)'),
            ],
        },
        {
            "task_id": "organic_click_formatting",
            "repo": "pallets/click",
            "src_dir": "repos/click",
            "test_file": "tests/test_formatting.py",
            "mutations": [
                (f_path, 'self.write(usage_prefix.rstrip(" "))', "self.write(usage_prefix)"),
            ],
            "action_pool": [
                "ls",
                f"cat {f_path}",
                "cat tests/test_formatting.py",
                "echo auditing HelpFormatter",
                json_edit(f_path, '"""Returns the buffer contents."""', '"""Returns formatted buffer text."""'),
                json_edit(f_path, "self.write(usage_prefix)", 'self.write(usage_prefix.rstrip(" "))'),
            ],
        },
    ]

    records: List[Dict] = []
    for spec in task_specs:
        for r_idx in range(rollouts_per_task):
            with LocalGitSandbox() as sb:
                populate_repo(sb, spec["src_dir"])
                for target_file, old_orig, buggy_line in spec["mutations"]:
                    txt = sb.read_file(target_file)
                    assert txt is not None and old_orig in txt
                    sb.write_file(target_file, txt.replace(old_orig, buggy_line, 1))

                sb.write_file(
                    "_run_tests.py",
                    f"import sys\nsys.path.insert(0, 'src')\nimport pytest\nsys.exit(pytest.main([{spec['test_file']!r}, '-q']))\n",
                )
                sb.set_baseline()
                test_cmd = "python _run_tests.py"

                traj, outcome = generate_organic_rollout(
                    sb, StateTransporter(sb), test_cmd, spec["action_pool"],
                    policy_scorer=prm_scorer, max_steps=max_steps, epsilon=0.55, rng=rng,
                )

                tr = StateTransporter(sb)
                surgeon = GroupTestingCausalSurgeon(
                    sb, tr, test_cmd, reward_mode="graded", max_workers=max_workers
                )
                scores = surgeon.attribute_trajectory(traj)
                print(
                    f"[Organic | {spec['task_id']} #{r_idx}] T={len(traj)} R={outcome:.2f} "
                    f"replays={surgeon.replay_count} piv={sum(abs(s) > 0.05 for s in scores)}"
                )

                for t, (st, sc) in enumerate(zip(traj, scores)):
                    is_piv = 1 if abs(sc) > 0.05 else 0
                    records.append({
                        "task_id": f"{spec['task_id']}_r{r_idx}",
                        "repo": spec["repo"],
                        "step_idx": t,
                        "state_history": format_state_history(traj[:t]),
                        "candidate_action": st["action"],
                        "causal_score": float(sc),
                        "correlational_score": float(outcome),
                        "is_pivotal": is_piv,
                        "is_redundant_edit": 1.0 - float(is_piv),
                        "will_break_downstream": 1.0 if t in surgeon.dependency_graph else 0.0,
                        "terminal_outcome": 1 if outcome >= 1.0 - 1e-6 else 0,
                    })

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"[SUCCESS] Collected {len(records)} organic steps -> {output_path}")
    return records


if __name__ == "__main__":
    collect_organic_dataset()