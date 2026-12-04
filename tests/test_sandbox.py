from env.local_git_sandbox import LocalGitSandbox


def test_sandbox_checkpoint_and_restore():
    with LocalGitSandbox() as sb:
        sb.write_file("calc.py", "def add(a, b):\n    return a - b\n")
        sb.write_file("test_calc.py", "import calc\nassert calc.add(2, 3) == 5\n")
        sb.set_baseline()

        assert sb.evaluate_tests("python test_calc.py") == 0

        res = sb.step('JSON_EDIT::{"path": "calc.py", "old": "return a - b", "new": "return a + b"}')
        assert "Successfully patched" in res
        fixed_commit = sb.checkpoint()
        assert sb.evaluate_tests("python test_calc.py") == 1

        sb.reset()
        assert sb.evaluate_tests("python test_calc.py") == 0

        sb.restore(fixed_commit)
        assert sb.evaluate_tests("python test_calc.py") == 1