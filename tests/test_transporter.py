import json
from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter


def test_fuzzy_rebase_succeeds():
    with LocalGitSandbox() as sb:
        tr = StateTransporter(sb)
        sb.write_file(
            "app.py",
            "# header line\n"
            "def compute(x):\n"
            "    # slightly changed comment\n"
            "    total = x + 1\n"
            "    return total - 1\n",
        )
        sb.set_baseline()

        cmd = (
            'JSON_EDIT::{"path": "app.py", '
            '"old": "def compute(x):\\n    # original comment\\n    total = x + 1\\n    return total - 1", '
            '"new": "def compute(x):\\n    total = x + 1\\n    return total"}'
        )
        obs, broke = tr.transport_and_execute(cmd)
        assert not broke, f"Expected clean rebase, got: {obs}"
        assert "Rebased and patched" in obs
        assert "return total\n" in sb.read_file("app.py") or sb.read_file("app.py").endswith("return total")


def test_missing_symbol_flags_dependency_break():
    with LocalGitSandbox() as sb:
        tr = StateTransporter(sb)
        sb.write_file("app.py", "print(missing_helper(42))\n")
        sb.set_baseline()

        obs, broke = tr.transport_and_execute("python app.py")
        assert broke is True
        assert "NameError" in obs


def test_ast_rebase_survives_moved_function_and_reformatting():
    with LocalGitSandbox() as sb:
        tr = StateTransporter(sb)
        filler = "\n".join(f"CONST_{i} = {i}" for i in range(15))
        sb.write_file(
            "service.py",
            f"{filler}\n\n"
            "def calculate_fee(amount):\n"
            "    # refactored spacing and comments\n"
            "    base = amount * 2\n\n"
            "    return base + 1\n",
        )
        sb.set_baseline()

        payload = {
            "path": "service.py",
            "old": "def calculate_fee(amount):\n    # old comment\n    base = amount * 2\n    return base + 1",
            "new": "def calculate_fee(amount):\n    return amount * 2",
        }
        obs, broke = tr.transport_and_execute("JSON_EDIT::" + json.dumps(payload))
        assert not broke, f"AST rebase should succeed, got: {obs}"
        assert "AST structural" in obs
        assert "return amount * 2" in sb.read_file("service.py")


def test_ast_detects_missing_introduced_helper():
    with LocalGitSandbox() as sb:
        tr = StateTransporter(sb)
        sb.write_file(
            "worker.py",
            "def process(val):\n    return val\n",
        )
        sb.set_baseline()

        # Simulates coupled call when helper definition step was counterfactually omitted
        payload = {
            "path": "worker.py",
            "old": "    return val",
            "new": "    return _omitted_helper(val)",
        }
        obs, broke = tr.transport_and_execute("JSON_EDIT::" + json.dumps(payload))
        assert broke is True
        assert "UnresolvedSymbolError" in obs


def test_cross_file_dependency_dag_detects_broken_import():
    with LocalGitSandbox() as sb:
        tr = StateTransporter(sb)
        sb.write_file("helpers.py", "def calc_bonus(x):\n    return x + 10\n\ndef other():\n    return 1\n")
        sb.write_file("main_app.py", "from helpers import calc_bonus\n\nprint(calc_bonus(5))\n")
        sb.set_baseline()

        impacted = tr.get_impacted_files("helpers.py")
        assert "main_app.py" in impacted

        payload = {
            "path": "helpers.py",
            "old": "def calc_bonus(x):\n    return x + 10\n",
            "new": "",
        }
        obs, broke = tr.transport_and_execute("JSON_EDIT::" + json.dumps(payload))
        assert broke is True
        assert "ImportDependencyBreak" in obs