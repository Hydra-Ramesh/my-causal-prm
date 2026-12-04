from env.local_git_sandbox import LocalGitSandbox
from env.state_transport import StateTransporter


def test_fuzzy_rebase_succeeds():
    with LocalGitSandbox() as sb:
        tr = StateTransporter(sb)
        # File has slightly shifted context compared to old_snippet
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