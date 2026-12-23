"""Plant bugs on purpose, one at a time, and check that a test fails for each.

    ./run.sh test && uv run python tools/plant_bugs.py

Works on copies in a temporary folder. The Go bugs need the quorum checkout in
.work/ that run.sh makes.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (what is broken, file, the right line, the wrong one)
PYTHON = [
    ("interval of no width when nothing is seen", "qa/stats.py",
     "if value in (0.0, 1.0):", "if False:"),
    ("interval ignores the training seeds", "qa/stats.py",
     "return rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=REPS) / seeds",
     "return np.full((REPS, seeds), 1 / seeds)"),
    ("precision forgets that healthy runs are the majority", "qa/stats.py",
     "false = (1 - prevalence) * np.asarray(false_alarms, float)",
     "false = prevalence * np.asarray(false_alarms, float)"),
    ("prior shift with the wrong sign", "qa/stats.py",
     "- logit(fitted_rate) + logit(prevalence)", "+ logit(fitted_rate) - logit(prevalence)"),
    ("strict threshold chosen on test runs", "qa/report.py",
     'healthy = self.raw("calib_healthy", method, tag)', 'healthy = self.raw("test_healthy", method, tag)'),
    ("the left-out fault is still in the training runs", "qa/train.py",
     'keep = np.flatnonzero(part["kind"] != fault)', 'keep = np.flatnonzero(part["kind"] != "none")'),
    ("left-out model judged at the full model's threshold", "qa/report.py",
     "return self.raw(part, method, tag) >= self.thresholds(method, point, fault)[:, None]",
     "return self.raw(part, method, tag) >= self.thresholds(method, point)[:, None]"),
    ("test seeds overlap calibration seeds", "qa/seeds.py",
     '"test": Set(range(100_000, 104_000)),', '"test": Set(range(23_000, 27_000)),'),
    ("CI run reaches a frozen test seed", "qa/seeds.py",
     '"test": Set(range(52_000, 52_160)),', '"test": Set(range(100_000, 100_160)),'),
    ("a rule that never fires", "qa/rules.py",
     "if term == p_term and p_vote and vote != p_vote:", "if False:"),
]

GO = [
    ("early_commit counted although no follower got ahead", "main.go",
     "net.Nodes[victim].Committed() > committedByLeader", "net.Nodes[victim].Committed() > 0"),
    ("a new fault changes the schedule before it acts", "main.go",
     "first := ids[sched.Intn(nodes)]", 'if kind == "forgot_vote" {\n\t\tsched.Intn(2)\n\t}\n\tfirst := ids[sched.Intn(nodes)]'),
    ("forgot_vote also forgets the term", "main.go",
     "fresh.Restore(term, 0, entries)", "fresh.Restore(0, 0, entries)"),
    ("adding a fault changed the older traces", "main.go",
     "lose := 1 + fault.Intn(8)", "lose := 1 + fault.Intn(7)"),
]


# Without the checks on committed results, which say nothing about the code.
PYTEST = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
          "--ignore=tests/test_published.py"]


def plant(path: Path, right: str, wrong: str):
    source = path.read_text()
    assert source.count(right) == 1, f"{path}: expected one line like {right!r}"
    path.write_text(source.replace(right, wrong))


def fails(cmd, cwd) -> bool:
    return subprocess.run(cmd, cwd=cwd, capture_output=True).returncode != 0


def main():
    missed = []
    skip = shutil.ignore_patterns(".git", ".venv", ".work", "__pycache__", ".pytest_cache")
    # If the untouched code failed, every planted bug would look caught.
    assert not fails(PYTEST, ROOT), "the tests fail before anything is planted"
    for name, file, right, wrong in PYTHON:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "repo"
            shutil.copytree(ROOT, copy, ignore=skip)
            plant(copy / file, right, wrong)
            caught = fails(PYTEST, copy)
        print(f"{'caught' if caught else 'MISSED'}: {name}")
        missed += [] if caught else [name]

    quorum = ROOT / ".work/quorum"
    if not quorum.is_dir():
        sys.exit("run ./run.sh test first: the Go bugs need .work/quorum")
    assert not fails(["go", "test", "-count=1", "./cmd/quorum-trace"], quorum), "the Go tests fail unplanted"
    for name, file, right, wrong in GO:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "quorum"
            shutil.copytree(quorum, copy)
            plant(copy / "cmd/quorum-trace" / file, right, wrong)
            # A bug that does not compile proves nothing about the tests.
            assert not fails(["go", "vet", "./cmd/quorum-trace"], copy), f"{name}: does not build"
            caught = fails(["go", "test", "-count=1", "./cmd/quorum-trace"], copy)
        print(f"{'caught' if caught else 'MISSED'}: {name}")
        missed += [] if caught else [name]

    total = len(PYTHON) + len(GO)
    print(f"{total - len(missed)} of {total} planted bugs caught")
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
