"""Profiler summary arithmetic (no GPU needed) and an end-to-end CPU run of the script."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from profile_decode import summarize_events  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def test_summary_counts_per_step_and_idle_share():
    steps = 10
    events = (
        [("cudaLaunchKernel", False, 0.0)] * 50  # host launches
        + [("cudaGraphLaunch", False, 0.0)] * 2
        + [("aten::linear", False, 0.0)] * 30
        + [("sgemm", True, 100.0)] * 40  # 4000 us on the device
        + [("copy_kernel", True, 50.0)] * 20)  # 1000 us
    s = summarize_events(events, steps, wall_ms_per_step=1.0)
    assert s["launches_per_step"] == 5.2 and s["aten_calls_per_step"] == 3 and s["device_ops_per_step"] == 6
    assert s["gpu_busy_ms_per_step"] == pytest.approx(0.5)
    assert s["gpu_idle_fraction"] == pytest.approx(0.5)
    assert s["top_kernels"][0]["name"] == "sgemm" and s["top_kernels"][0]["total_ms_per_step"] == pytest.approx(0.4)


def test_summary_without_device_events_reports_na_not_zero():
    s = summarize_events([("aten::add", False, 0.0)] * 4, steps=2, wall_ms_per_step=1.0)
    assert s["gpu_busy_ms_per_step"] is None and s["gpu_idle_fraction"] is None and s["aten_calls_per_step"] == 2


def test_hidden_durations_or_launches_give_na_instead_of_misleading_numbers():
    s = summarize_events([("k", True, 0.0)] * 5, steps=1, wall_ms_per_step=1.0)  # durations not exposed
    assert s["gpu_busy_ms_per_step"] is None and s["gpu_idle_fraction"] is None  # NOT "100% idle"
    assert s["launches_per_step"] is None and s["device_ops_per_step"] == 5      # device ops but no launch events


def test_idle_fraction_never_negative():
    s = summarize_events([("k", True, 5000.0)], steps=1, wall_ms_per_step=1.0)
    assert s["gpu_idle_fraction"] == 0.0


def test_script_runs_on_cpu_and_writes_a_result(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "profile_decode.py"), "--device", "cpu",
                          "--size", "tiny", "--new", "8", "--label", "unit", "--out-dir", str(tmp_path)],
                         capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    data = json.loads((tmp_path / "profile-unit.json").read_text())
    assert "suites" not in data  # report.py treats any file with `suites` as a benchmark result
    v = data["profile"]["variants"]
    assert set(v) == {"dynamic KV cache", "static cache (eager)"}  # no CUDA graph on CPU
    assert all(x["aten_calls_per_step"] > 0 and x["wall_ms_per_step"] > 0 for x in v.values())
