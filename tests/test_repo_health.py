"""Guards against the class of bug the first rerun found: files that do not even compile.

generate.py and metrics_logger.py shipped with a raw newline inside a string literal. No test
imported them, so 20 passing tests coexisted with a broken CLI and a broken DDP launcher.
"""

import importlib
import os
import py_compile
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tracked_python_files():
    out = subprocess.run(["git", "-C", ROOT, "ls-files", "-co", "--exclude-standard", "*.py"],
                         capture_output=True, text=True)
    files = [f for f in out.stdout.split()
             if not f.startswith(".venv") and os.path.exists(os.path.join(ROOT, f))]
    return files or [os.path.relpath(os.path.join(d, f), ROOT)
                     for d, _, fs in os.walk(ROOT) if ".venv" not in d for f in fs if f.endswith(".py")]


@pytest.mark.parametrize("rel", tracked_python_files())
def test_every_python_file_compiles(rel):
    py_compile.compile(os.path.join(ROOT, rel), doraise=True)


@pytest.mark.parametrize(
    "module",
    ["model", "train", "generate", "engine", "parallel", "envinfo", "checkpoint_utils",
     "metrics_logger", "gpu_monitor", "dgpt_kernels.ops", "dgpt_kernels.bindings.build",
     "dgpt_dist.ddp_train", "dgpt_dist.fsdp_train", "dgpt_dist.verify_equivalence",
     "dgpt_dist.launch_local", "inference.api"],
)
def test_module_imports(module):
    sys.path.insert(0, os.path.join(ROOT, "monitoring"))
    importlib.import_module(module)


def test_cli_help_runs_for_entry_points():
    for script in ["src/train.py", "src/generate.py", "dgpt_dist/ddp_train.py",
                   "dgpt_dist/fsdp_train.py", "dgpt_dist/launch_local.py",
                   "dgpt_dist/verify_equivalence.py", "scripts/prepare_data.py"]:
        r = subprocess.run([sys.executable, os.path.join(ROOT, script), "--help"], capture_output=True, text=True)
        assert r.returncode == 0, f"{script} --help failed:\n{r.stderr[-500:]}"


def test_repo_packages_cannot_be_shadowed_by_installed_ones():
    """The first T4 run died with `No module named 'distributed.verify_equivalence'`.

    Colab ships dask's `distributed` package; our own `distributed/` directory had no
    __init__.py, so it was a namespace package and any regular package of that name won.
    Every top-level package here must (a) be a regular package and (b) not share its name
    with anything importable from outside the repo.
    """
    import importlib.util

    pkgs = [d for d in sorted(os.listdir(ROOT))
            if os.path.isfile(os.path.join(ROOT, d, "__init__.py")) and not d.startswith((".", "tests"))]
    assert {"dgpt_dist", "dgpt_kernels", "inference", "benchmarks"} <= set(pkgs)
    outside = [p for p in sys.path
               if os.path.abspath(p or os.getcwd()) not in (ROOT, os.path.join(ROOT, "src"),
                                                            os.path.join(ROOT, "monitoring"))]
    def lives_outside_repo(name):
        spec = importlib.util.find_spec(name)
        if spec is None:
            return False
        where = spec.origin if spec.origin not in (None, "namespace") else None
        where = where or next(iter(spec.submodule_search_locations or []), "")
        return not os.path.abspath(where).startswith(ROOT)  # an editable install maps back into the repo

    saved, sys.path[:] = sys.path[:], outside
    try:
        clashes = [p for p in pkgs if lives_outside_repo(p)]
    finally:
        sys.path[:] = saved
    assert not clashes, f"{clashes} shadow (or are shadowed by) installed packages; rename them"


def test_untracked_result_files_do_not_mark_the_commit_dirty(tmp_path, monkeypatch):
    """The first T4 run reported `commit 5aebe52 (+local changes)` because the run itself had
    written untracked result JSON; only tracked modifications may count."""
    import envinfo

    calls = []

    def fake_git(*args):
        calls.append(args)
        return "abc1234" if args[0] == "rev-parse" else ""

    monkeypatch.setattr(envinfo, "_git", fake_git)
    env = envinfo.collect_environment("cpu")
    status = next(c for c in calls if c[0] == "status")
    assert "--untracked-files=no" in status
    assert env["git_dirty"] is False


def test_rerecording_results_does_not_mark_the_commit_dirty_but_code_changes_do(tmp_path):
    """Second T4 run: the run overwrote its own *tracked* result files from the previous run and was tagged
    `+local changes`. Run outputs are excluded; a real source edit still counts."""
    import subprocess

    import envinfo

    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), *a], capture_output=True, text=True, check=True).stdout

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    for rel in ("benchmarks/results/a.json", "runs/x/summary.json", "README.md", "src/model.py"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("1")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    assert git(*envinfo.DIRTY_STATUS_ARGS).strip() == ""
    for rel in ("benchmarks/results/a.json", "runs/x/summary.json", "README.md"):
        (tmp_path / rel).write_text("2")
    assert git(*envinfo.DIRTY_STATUS_ARGS).strip() == ""          # re-recorded outputs: still clean
    (tmp_path / "src/model.py").write_text("2")
    assert "src/model.py" in git(*envinfo.DIRTY_STATUS_ARGS)       # a code edit: dirty
