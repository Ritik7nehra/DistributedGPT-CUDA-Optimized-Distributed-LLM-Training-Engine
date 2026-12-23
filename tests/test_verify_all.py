"""scripts/verify_all.py: failed tests must be named in the record, not just counted."""

import importlib.util
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
spec = importlib.util.spec_from_file_location("verify_all", os.path.join(ROOT, "scripts", "verify_all.py"))
verify_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_all)

SAMPLE = """\
......F.....E
=========================== short test summary info ============================
FAILED tests/test_api.py::test_generate_greedy - AssertionError: assert 'a' == 'b'
FAILED tests/test_cuda_kernels.py::test_cuda_rmsnorm[False-33-1000]
ERROR tests/test_x.py::test_setup - RuntimeError: CUDA out of memory
2 failed, 190 passed, 3 skipped, 1 error in 94.14s (0:01:34)
"""


def test_parse_failures_extracts_ids_and_messages():
    got = verify_all.parse_failures(SAMPLE)
    assert [(f["kind"], f["test"]) for f in got] == [
        ("FAILED", "tests/test_api.py::test_generate_greedy"),
        ("FAILED", "tests/test_cuda_kernels.py::test_cuda_rmsnorm[False-33-1000]"),
        ("ERROR", "tests/test_x.py::test_setup")]
    assert got[0]["message"].startswith("AssertionError") and got[1]["message"] == ""


def test_parse_failures_ignores_everything_else_and_caps_the_list():
    assert verify_all.parse_failures("....\n3 passed in 1s\n") == []
    many = "\n".join(f"FAILED tests/t.py::t{i} - boom" for i in range(100))
    assert len(verify_all.parse_failures(many, limit=30)) == 30


def test_a_failing_pytest_run_keeps_the_names_and_the_tail(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_bad.py").write_text("def test_a():\n    assert 1 == 2\n\ndef test_b():\n    pass\n")
    monkeypatch.setattr(verify_all, "ROOT", str(tmp_path))
    res = verify_all.run_pytest()
    assert res["ok"] is False and res["failed"] == 1 and res["passed"] == 1
    assert [f["test"] for f in res["failed_tests"]] == ["tests/test_bad.py::test_a"]
    assert "assert 1 == 2" in res["output_tail"]
    json.dumps(res)  # must be storable


def test_a_passing_pytest_run_records_no_failure_fields(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ok.py").write_text("def test_a():\n    pass\n")
    monkeypatch.setattr(verify_all, "ROOT", str(tmp_path))
    res = verify_all.run_pytest()
    assert res["ok"] is True and "failed_tests" not in res and "output_tail" not in res
