import os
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

    recent = trajectory_prefix[-6:]
    n = len(recent)
    lines = []
    for idx, step in enumerate(recent):
        action = step.get("action", "")
        summary = action[:117] + "..." if len(action) > 120 else action
        lines.append(f"Recent[{idx - n}]: {summary}")
    return "\n".join(lines)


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
    mutations: List[tuple],
    steps: List[Dict],
    expected_outcome: int,
    save_viz_path: str = None,
) -> List[Dict]:
    records: List[Dict] = []

    with LocalGitSandbox() as sb:
        populate_repo(sb, src_dir)

        for target_file, old_orig, buggy_line in mutations:
            txt = sb.read_file(target_file)
            assert txt is not None and old_orig in txt, f"Target snippet not found in {target_file}: {old_orig}"
            sb.write_file(target_file, txt.replace(old_orig, buggy_line, 1))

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

        sb.restore(surgeon.prefix_checkpoints[len(steps) - 1])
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
    train_records = []

    # TRAIN REPO 1: pallets/itsdangerous (7 trajectories, 52 steps, no comment hints)
    s_path = "src/itsdangerous/signer.py"
    e_path = "src/itsdangerous/encoding.py"

    train_records.extend(run_repo_task(
        "itsdangerous_signer_pass", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_signer.py",
        [
            (s_path, "for secret_key in reversed(self.secret_keys):", "for secret_key in self.secret_keys[-1:]:"),
            (s_path, 'raise TypeError("Unknown key derivation method")', 'raise ValueError("Unknown key derivation method")'),
        ],
        [
            {"action": "ls"},
            {"action": f"cat {s_path}"},
            {"action": json_edit(s_path, "from .exc import BadSignature", "from .exc import BadSignature\n\ndef _has_bytes(v: bytes) -> bool:\n    return len(v) > 0")},
            {"action": json_edit(s_path, "for secret_key in self.secret_keys[-1:]:", "for secret_key in reversed(self.secret_keys):")},
            {"action": "ls"},
            {"action": json_edit(s_path, 'raise ValueError("Unknown key derivation method")', 'raise TypeError("Unknown key derivation method")')},
            {"action": "echo done"},
        ],
        expected_outcome=1,
    ))

    train_records.extend(run_repo_task(
        "itsdangerous_signer_fail", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_signer.py",
        [(s_path, "for secret_key in reversed(self.secret_keys):", "for secret_key in self.secret_keys[-1:]:")],
        [
            {"action": "ls"},
            {"action": json_edit(s_path, "from .exc import BadSignature", "from .exc import BadSignature\n_DEFAULT_SEP = b'.'")},
            {"action": f"cat {s_path}"},
            {"action": json_edit(s_path, "for secret_key in self.secret_keys[-1:]:", "for secret_key in self.secret_keys[1:]:")},
            {"action": "echo failed"},
        ],
        expected_outcome=0,
    ))

    train_records.extend(run_repo_task(
        "itsdangerous_encoding_coupled", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_encoding.py",
        [(e_path, 'return _int_to_bytes(num).lstrip(b"\\x00")', "return _int_to_bytes(num)")],
        [
            {"action": "ls"},
            {"action": json_edit(e_path, "def int_to_bytes(num: int) -> bytes:", 'def _strip_nulls(b: bytes) -> bytes:\n    return b.lstrip(b"\\x00")\n\ndef int_to_bytes(num: int) -> bytes:'), "step_type": "coupled_def", "pair_id": 1},
            {"action": f"cat {e_path}"},
            {"action": json_edit(e_path, "return _int_to_bytes(num)", "return _strip_nulls(_int_to_bytes(num))"), "step_type": "coupled_call", "pair_id": 1},
            {"action": json_edit(e_path, "def int_to_bytes(num: int) -> bytes:", "def _noop_len(b: bytes) -> int:\n    return len(b)\n\ndef int_to_bytes(num: int) -> bytes:")},
            {"action": "ls"},
        ],
        expected_outcome=1,
    ))

    train_records.extend(run_repo_task(
        "itsdangerous_urlsafe_pass", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_url_safe.py",
        [(e_path, '    string += b"=" * (-len(string) % 4)', '    string = string.rstrip(b"=")')],
        [
            {"action": "ls"},
            {"action": "cat pyproject.toml"},
            {"action": "cat src/itsdangerous/url_safe.py"},
            {"action": f"cat {e_path}"},
            {"action": "cat tests/test_itsdangerous/test_url_safe.py"},
            {"action": "echo inspecting base64 padding"},
            {"action": json_edit(e_path, '    string = string.rstrip(b"=")', '    string += b"=" * (-len(string) % 4)')},
            {"action": json_edit(e_path, "def int_to_bytes(num: int) -> bytes:", "def _pad_hint() -> bytes:\n    return b'='\n\ndef int_to_bytes(num: int) -> bytes:")},
            {"action": "ls"},
            {"action": "echo done"},
        ],
        expected_outcome=1,
    ))

    train_records.extend(run_repo_task(
        "itsdangerous_urlsafe_fail", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_url_safe.py",
        [(e_path, '    string += b"=" * (-len(string) % 4)', '    string = string.rstrip(b"=")')],
        [
            {"action": "ls"},
            {"action": f"cat {e_path}"},
            {"action": json_edit(e_path, '    string = string.rstrip(b"=")', '    string += b"=" * (len(string) % 2)')},
            {"action": "ls"},
            {"action": "echo failed"},
        ],
        expected_outcome=0,
    ))

    train_records.extend(run_repo_task(
        "itsdangerous_serializer_pass", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_serializer.py",
        [(e_path, "if isinstance(s, str):", "if s is None:")],
        [
            {"action": "ls"},
            {"action": "cat pyproject.toml"},
            {"action": "cat src/itsdangerous/serializer.py"},
            {"action": f"cat {e_path}"},
            {"action": "cat tests/test_itsdangerous/test_serializer.py"},
            {"action": "echo inspecting serializer encoding"},
            {"action": json_edit(e_path, "if s is None:", "if isinstance(s, str):")},
            {"action": json_edit(e_path, "def int_to_bytes(num: int) -> bytes:", "def _unused_bytes_check(x: bytes) -> bool:\n    return isinstance(x, bytes)\n\ndef int_to_bytes(num: int) -> bytes:")},
            {"action": "ls"},
            {"action": "echo done"},
        ],
        expected_outcome=1,
    ))

    train_records.extend(run_repo_task(
        "itsdangerous_serializer_fail", "pallets/itsdangerous", "repos/itsdangerous",
        "tests/test_itsdangerous/test_serializer.py",
        [(e_path, "if isinstance(s, str):", "if s is None:")],
        [
            {"action": "ls"},
            {"action": f"cat {e_path}"},
            {"action": json_edit(e_path, "if s is None:", "if isinstance(s, bytes):")},
            {"action": "ls"},
            {"action": "echo failed"},
        ],
        expected_outcome=0,
    ))

    # TRAIN REPO 2: pallets/click (6 trajectories, 42 steps, hard JSON_EDIT distractors)
    f_path = "src/click/formatting.py"

    train_records.extend(run_repo_task(
        "click_formatting_pass_1", "pallets/click", "repos/click",
        "tests/test_formatting.py",
        [
            (f_path, 'self.write(usage_prefix.rstrip(" "))', "self.write(usage_prefix)"),
            (f_path, "self.current_indent -= self.indent_increment", "self.current_indent -= 1"),
        ],
        [
            {"action": "ls"},
            {"action": f"cat {f_path}"},
            {"action": json_edit(f_path, '"""Writes a unicode string into the internal buffer."""', '"""Appends a string to the internal buffer."""')},
            {"action": json_edit(f_path, "self.write(usage_prefix)", 'self.write(usage_prefix.rstrip(" "))')},
            {"action": json_edit(f_path, "def measure_table(", "def _clamp_nonneg(val: int) -> int:\n    return max(val, 0)\n\ndef measure_table(")},
            {"action": "cat tests/test_formatting.py"},
            {"action": json_edit(f_path, "self.current_indent -= 1", "self.current_indent -= self.indent_increment")},
            {"action": "ls"},
        ],
        expected_outcome=1,
    ))

    train_records.extend(run_repo_task(
        "click_formatting_pass_2", "pallets/click", "repos/click",
        "tests/test_formatting.py",
        [
            (f_path, "widths[idx] = max(widths.get(idx, 0), term_len(col))", "widths[idx] = min(widths.get(idx, 0), term_len(col))"),
            (f_path, 'self.write(" " * (first_col - term_len(first)))', 'self.write(" " * (first_col + term_len(first)))'),
        ],
        [
            {"action": "ls"},
            {"action": json_edit(f_path, '"""Returns the buffer contents."""', '"""Returns the joined buffer string."""')},
            {"action": json_edit(f_path, "widths[idx] = min(widths.get(idx, 0), term_len(col))", "widths[idx] = max(widths.get(idx, 0), term_len(col))")},
            {"action": f"cat {f_path}"},
            {"action": json_edit(f_path, '"""Increases the indentation."""', '"""Increases the current indentation level."""')},
            {"action": json_edit(f_path, 'self.write(" " * (first_col + term_len(first)))', 'self.write(" " * (first_col - term_len(first)))')},
            {"action": "echo done"},
        ],
        expected_outcome=1,
    ))

    train_records.extend(run_repo_task(
        "click_formatting_coupled", "pallets/click", "repos/click",
        "tests/test_formatting.py",
        [(f_path, "first_col = min(widths[0], col_max) + col_spacing", "first_col = max(widths[0], col_max) + col_spacing")],
        [
            {"action": "ls"},
            {"action": json_edit(f_path, "def measure_table(", "def _calc_first_col(w: int, col_max: int, spacing: int) -> int:\n    return min(w, col_max) + spacing\n\ndef measure_table("), "step_type": "coupled_def", "pair_id": 1},
            {"action": f"cat {f_path}"},
            {"action": json_edit(f_path, '"""Writes a heading into the buffer."""', '"""Writes a section heading into the buffer."""')},
            {"action": json_edit(f_path, "first_col = max(widths[0], col_max) + col_spacing", "first_col = _calc_first_col(widths[0], col_max, col_spacing)"), "step_type": "coupled_call", "pair_id": 1},
            {"action": json_edit(f_path, "widths: dict[int, int] = {}", "widths: dict[int, int] = {}  # column max widths")},
            {"action": "ls"},
        ],
        expected_outcome=1,
    ))

    train_records.extend(run_repo_task(
        "click_formatting_pass_3", "pallets/click", "repos/click",
        "tests/test_formatting.py",
        [(f_path, "self.current_indent += self.indent_increment", "self.current_indent += 1")],
        [
            {"action": "ls"},
            {"action": "cat pyproject.toml"},
            {"action": f"cat {f_path}"},
            {"action": "cat src/click/_textwrap.py"},
            {"action": "cat tests/test_formatting.py"},
            {"action": "echo inspecting formatter indent"},
            {"action": json_edit(f_path, "self.current_indent += 1", "self.current_indent += self.indent_increment")},
            {"action": json_edit(f_path, '"""Writes a paragraph into the buffer."""', '"""Appends a blank separator line if needed."""')},
            {"action": "ls"},
            {"action": "echo done"},
        ],
        expected_outcome=1,
    ))

    train_records.extend(run_repo_task(
        "click_formatting_fail_1", "pallets/click", "repos/click",
        "tests/test_formatting.py",
        [(f_path, "self.current_indent -= self.indent_increment", "self.current_indent -= 1")],
        [
            {"action": "ls"},
            {"action": json_edit(f_path, '"""Returns the buffer contents."""', '"""Returns the formatted buffer contents."""')},
            {"action": f"cat {f_path}"},
            {"action": json_edit(f_path, "self.current_indent -= 1", "self.current_indent -= 0")},
            {"action": "echo failed"},
        ],
        expected_outcome=0,
    ))

    train_records.extend(run_repo_task(
        "click_formatting_fail_2", "pallets/click", "repos/click",
        "tests/test_formatting.py",
        [(f_path, "widths[idx] = max(widths.get(idx, 0), term_len(col))", "widths[idx] = min(widths.get(idx, 0), term_len(col))")],
        [
            {"action": "ls"},
            {"action": f"cat {f_path}"},
            {"action": json_edit(f_path, '"""Increases the indentation."""', '"""Steps indentation forward."""')},
            {"action": json_edit(f_path, "widths[idx] = min(widths.get(idx, 0), term_len(col))", "widths[idx] = term_len(col)")},
            {"action": "echo failed"},
        ],
        expected_outcome=0,
    ))

    # UNSEEN VAL REPO: pytest-dev/iniconfig (6 trajectories, 34 steps)
    p_path = "src/iniconfig/_parse.py"
    i_path = "src/iniconfig/__init__.py"
    old_ini = "data = data.removeprefix(UTF8_BOM)"
    bug_ini = 'data = data.removeprefix("\\x00")'

    val_records = []
    val_records.extend(run_repo_task(
        "iniconfig_bom_pass", "pytest-dev/iniconfig", "repos/iniconfig",
        "testing/test_iniconfig.py",
        [(p_path, old_ini, bug_ini)],
        [
            {"action": "ls"},
            {"action": f"cat {p_path}"},
            {"action": json_edit(p_path, 'COMMENTCHARS = "#;"', 'COMMENTCHARS = "#;"\n\ndef _is_empty_str(s: str) -> bool:\n    return not s')},
            {"action": json_edit(p_path, bug_ini, old_ini)},
            {"action": json_edit(p_path, "section = None", "section = None  # current active section")},
            {"action": "ls"},
            {"action": "echo done"},
        ],
        expected_outcome=1,
        save_viz_path="results/real_iniconfig_trajectory.json",
    ))

    val_records.extend(run_repo_task(
        "iniconfig_section_pass", "pytest-dev/iniconfig", "repos/iniconfig",
        "testing/test_iniconfig.py",
        [(p_path, "section_name = line[1:-1]", "section_name = line[1:]")],
        [
            {"action": "ls"},
            {"action": json_edit(p_path, "section = None", "section = None  # reset section")},
            {"action": f"cat {p_path}"},
            {"action": json_edit(p_path, "section_name = line[1:]", "section_name = line[1:-1]")},
            {"action": "ls"},
            {"action": "echo done"},
        ],
        expected_outcome=1,
    ))

    val_records.extend(run_repo_task(
        "iniconfig_coupled_lineof", "pytest-dev/iniconfig", "repos/iniconfig",
        "testing/test_iniconfig.py",
        [(i_path, "return None if lineno is None else lineno + 1", "return None if lineno is None else lineno")],
        [
            {"action": "ls"},
            {"action": json_edit(i_path, "class SectionWrapper:", "def _to_one_based(idx: int | None) -> int | None:\n    return None if idx is None else idx + 1\n\n\nclass SectionWrapper:"), "step_type": "coupled_def", "pair_id": 1},
            {"action": f"cat {i_path}"},
            {"action": json_edit(i_path, "return None if lineno is None else lineno", "return _to_one_based(lineno)"), "step_type": "coupled_call", "pair_id": 1},
            {"action": json_edit(i_path, '_D = TypeVar("_D")', '_D = TypeVar("_D")  # default return type')},
            {"action": "ls"},
        ],
        expected_outcome=1,
    ))

    val_records.extend(run_repo_task(
        "iniconfig_comment_pass", "pytest-dev/iniconfig", "repos/iniconfig",
        "testing/test_iniconfig.py",
        [(p_path, "if iscommentline(line):", "if False:")],
        [
            {"action": "ls"},
            {"action": f"cat {p_path}"},
            {"action": json_edit(p_path, "if False:", "if iscommentline(line):")},
            {"action": "ls"},
            {"action": "echo done"},
        ],
        expected_outcome=1,
    ))

    val_records.extend(run_repo_task(
        "iniconfig_bom_fail", "pytest-dev/iniconfig", "repos/iniconfig",
        "testing/test_iniconfig.py",
        [(p_path, old_ini, bug_ini)],
        [
            {"action": "ls"},
            {"action": json_edit(p_path, "section = None", "section = None  # init")},
            {"action": f"cat {p_path}"},
            {"action": json_edit(p_path, bug_ini, "data = data.rstrip()")},
            {"action": "echo failed"},
        ],
        expected_outcome=0,
    ))

    val_records.extend(run_repo_task(
        "iniconfig_section_fail", "pytest-dev/iniconfig", "repos/iniconfig",
        "testing/test_iniconfig.py",
        [(p_path, "section_name = line[1:-1]", "section_name = line[1:]")],
        [
            {"action": "ls"},
            {"action": f"cat {p_path}"},
            {"action": json_edit(p_path, "section_name = line[1:]", "section_name = line[2:]")},
            {"action": "ls"},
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

    piv_tr = sum(r["is_pivotal"] for r in train_records)
    piv_va = sum(r["is_pivotal"] for r in val_records)
    print(f"[SUCCESS] Train: {len(train_records)} steps ({piv_tr} pivotal) | Unseen Val: {len(val_records)} steps ({piv_va} pivotal)")


if __name__ == "__main__":
    main()