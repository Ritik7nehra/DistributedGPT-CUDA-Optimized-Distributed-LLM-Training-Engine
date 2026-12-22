"""Benchmark harness and report generator: failure handling and recorded-result rendering."""

import json
import os

import pytest
import torch

import benchmarks.report as report
import benchmarks.run_all as run_all

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "results")


def test_train_suite_keeps_other_rows_when_one_variant_runs_out_of_memory(monkeypatch):
    """The first T4 run lost the whole `train` suite to one manual-attention OOM at the medium size."""
    real = run_all.train_step

    def flaky(model, opt, micro, clip, device, **kw):
        if not model.config.flash:
            raise torch.OutOfMemoryError("simulated: CUDA out of memory")
        return real(model, opt, micro, clip, device, **kw)

    monkeypatch.setattr(run_all, "train_step", flaky)
    res = run_all.suite_train("cpu", quick=True)
    assert res["status"] == "ok"
    by = {row[1]: row for row in res["rows"]}
    assert by["manual attn + LayerNorm"][2:4] == ["OOM", "OOM"]
    assert isinstance(by["SDPA + LayerNorm"][3], (int, float))  # the other rows survived
    assert "peak GB" in res["columns"]


def load(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.skipif(not os.path.exists(os.path.join(RESULTS, "tesla-t4-x1.json")), reason="no T4 result recorded")
def test_recorded_t4_results_render_without_inventing_numbers():
    t4 = load("tesla-t4-x1.json")
    ks = report.kernel_summary(t4)
    assert ks["shapes"] == ["4096x1024", "16384x1024", "4096x4096"]
    # speedups are recomputed from the recorded milliseconds, not typed
    rows = {(r[0], r[1]): r[2] for r in t4["suites"]["kernels"]["rows"]}
    expect = rows[("4096x4096", "torch eager (reference)")] / rows[("4096x4096", "CUDA optimized (block/row, smem reduce)")]
    assert ks["vs_eager"][0] == pytest.approx(expect)
    assert ks["peak_gbps"] == 320.0
    # the errored train suite must not break the headline table or the web evidence
    head = report.build_headline([t4], [], [], [])
    assert "Custom CUDA RMSNorm kernel" in head
    ev = report.build_evidence([t4], [])
    assert "kernel" in ev and ev["kernel"]["hardware"] == "Tesla T4"


@pytest.mark.skipif(not os.path.exists(os.path.join(RESULTS, "train-tesla-t4-x1.json")), reason="no T4 run recorded")
def test_old_training_summaries_report_the_dtype_they_really_used():
    run = load("train-tesla-t4-x1.json")
    assert "amp_dtype_used" not in run            # recorded before the field existed
    assert report.amp_label(run) == "bf16"        # train.py autocast to the configured dtype on CUDA then
    assert report.amp_label({"amp_dtype_used": "float16", "environment": {}}) == "float16"
    assert report.amp_label({"amp_dtype_used": None, "environment": {}}) == "fp32"
