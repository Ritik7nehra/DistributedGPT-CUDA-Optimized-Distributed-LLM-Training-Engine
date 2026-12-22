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
     "distributed.ddp_train", "distributed.fsdp_train", "distributed.verify_equivalence",
     "distributed.launch_local", "inference.api"],
)
def test_module_imports(module):
    sys.path.insert(0, os.path.join(ROOT, "monitoring"))
    importlib.import_module(module)


def test_cli_help_runs_for_entry_points():
    for script in ["src/train.py", "src/generate.py", "distributed/ddp_train.py",
                   "distributed/fsdp_train.py", "distributed/launch_local.py",
                   "distributed/verify_equivalence.py", "scripts/prepare_data.py"]:
        r = subprocess.run([sys.executable, os.path.join(ROOT, script), "--help"], capture_output=True, text=True)
        assert r.returncode == 0, f"{script} --help failed:\n{r.stderr[-500:]}"
