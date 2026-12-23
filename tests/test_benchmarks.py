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


def test_old_training_summaries_report_the_dtype_they_really_used():
    """The first T4 run was recorded before ``amp_dtype_used`` existed; a record in that format must still read right."""
    old = {"config": {"train": {"amp": True, "amp_dtype": "bfloat16"}}, "environment": {"device": "cuda"}}
    assert "amp_dtype_used" not in old
    assert report.amp_label(old) == "bf16"        # train.py autocast to the configured dtype on CUDA then
    assert report.amp_label({**old, "environment": {"device": "cpu"}}) == "fp32"   # AMP stays off on CPU
    assert report.amp_label({"amp_dtype_used": "float16", "environment": {}}) == "float16"
    assert report.amp_label({"amp_dtype_used": None, "environment": {}}) == "fp32"


@pytest.mark.skipif(not os.path.exists(os.path.join(RESULTS, "train-tesla-t4-x1.json")), reason="no T4 run recorded")
def test_recorded_t4_training_run_says_which_precision_it_used():
    run = load("train-tesla-t4-x1.json")
    assert report.amp_label(run) in ("float16", "bfloat16", "bf16", "fp32")
    assert run["environment"]["gpu_name"] == "Tesla T4" and run["steps"] > 0 and run["tokens_per_sec"] > 0
    if run.get("amp_dtype_used") == "float16":  # a GPU without native bf16 must not be trained with emulated bf16
        assert "no native bf16" in run["precision_note"]


def test_markdown_tables_escape_pipes_inside_cells():
    """`max |diff|` in a header or cell used to add phantom columns and break the table."""
    out = report.md_table(["a", "max |diff|"], [["x", "1e-7 |err|"]])
    for line in out.splitlines():
        assert line.replace("\\|", "").count("|") == 3  # exactly two columns


def readme_text():
    with open(os.path.join(os.path.dirname(RESULTS), "..", "README.md"), encoding="utf-8") as f:
        return f.read()


def recorded():
    perf = [r for r in report.load("*.json") if "suites" in r]
    return (perf, report.load("verification-*.json"), report.load("study-*.json"), report.load("train-*.json"),
            report.load("profile-*.json"))


def test_readme_result_blocks_are_in_sync_with_the_recorded_json():
    """README numbers are generated, never typed: if someone edits the JSON or the README by hand
    (or forgets `python benchmarks/report.py`), this fails."""
    perf, verif, studies, runs, profiles = recorded()
    text = readme_text()
    assert report.build_headline(perf, verif, studies, runs) in text
    assert report.build_cuda_section(perf, verif, studies, runs, profiles) in text


def test_cuda_section_lists_everything_recorded_for_the_gpu_including_failures():
    perf, verif, studies, runs, profiles = recorded()
    gpu = next((r for r in perf if (r["environment"].get("device") or "").startswith("cuda")), None)
    if gpu is None:
        pytest.skip("no CUDA result recorded")
    section = report.build_cuda_section(perf, verif, studies, runs, profiles)
    for res in gpu["suites"].values():
        assert res["title"] in section or res["status"] == "error"  # every suite appears, ok or not
        if res["status"] != "ok":
            assert res["status"] in section                          # failures/skips are stated, not hidden
    assert "Custom CUDA kernels vs PyTorch" in section


def test_decode_overhead_suite_runs_on_cpu_and_outputs_are_identical():
    res = run_all.suite_decode_overhead("cpu", quick=True)
    assert res["status"] == "ok"
    row = dict(zip(res["columns"], res["rows"][0]))
    assert row["identical output"] == "yes"  # static cache must reproduce the dynamic cache token for token
    assert row["static+graph tok/s"].startswith("n/a") and row["floor ms/step"] == "n/a"  # no CUDA, no datasheet


def test_decode_vs_roofline_is_derived_from_the_recorded_t4_decode_rows():
    t4 = next((r for r in report.load("*.json") if "suites" in r and r["environment"].get("gpu_name") == "Tesla T4"
               and "decode" in r["suites"]), None)
    if t4 is None:
        pytest.skip("no T4 result recorded")
    md = "\n".join(report.decode_roofline_md(t4))
    assert "memory" in md and "pure decode" in md
    assert "re-encodes the window" in md  # tiny with 192 new tokens overflows block_size 128: not pure decode
    assert "measured step time varies" in md


def test_decode_vs_roofline_is_empty_without_a_datasheet_spec():
    cpu = {"environment": {"gpu_name": None}, "suites": {"decode": {"status": "ok", "rows": []}}}
    assert report.decode_roofline_md(cpu) == []


def test_profile_table_renders_and_marks_missing_numbers():
    prof = {"profile": {"size": "small", "batch": 1, "new_tokens": 64, "graph_error": "RuntimeError: capture failed",
                        "variants": {"dynamic KV cache": {"wall_ms_per_step": 3.0, "launches_per_step": 400.0,
                                                          "device_ops_per_step": 410.0, "aten_calls_per_step": 575.0,
                                                          "gpu_busy_ms_per_step": 0.4, "gpu_idle_fraction": 0.87},
                                     "static cache (eager)": {"wall_ms_per_step": 0.2, "launches_per_step": 0.0,
                                                              "device_ops_per_step": 0.0, "aten_calls_per_step": 659.0,
                                                              "gpu_busy_ms_per_step": None,
                                                              "gpu_idle_fraction": None}}}}
    md = "\n".join(report.profile_md(prof))
    assert "87%" in md and "n/a" in md and "capture failed" in md


def test_serving_section_is_generated_from_the_recorded_json_and_in_sync_with_the_readme():
    serving = report.load("serving-*.json")
    section = report.build_serving_section(serving)
    assert section in readme_text()
    for r in serving:
        for key in report.SERVING_KEYS:
            assert r["serving"][key]["title"] in section  # every recorded table is rendered
    assert "Not measured here" in section  # the vLLM / Hugging Face / GPU gap is stated, not hidden


def test_serving_section_without_results_says_so():
    assert "No serving benchmark is recorded yet" in report.build_serving_section([])


def test_perfmodel_and_fault_tolerance_sections_are_generated_and_in_sync_with_the_readme():
    pm, ft = report.load("perfmodel-*.json"), report.load("ft-*.json")
    text = readme_text()
    assert report.build_perfmodel_section(pm) in text and report.build_ft_section(ft) in text
    for r in pm:
        assert all(r["perfmodel"][k]["title"] in report.build_perfmodel_section(pm) for k in report.PERF_KEYS)
    for r in ft:
        assert all(r["faulttol"][k]["title"] in report.build_ft_section(ft) for k in report.FT_KEYS)
    if pm and not report.has_nccl(pm):
        assert "Not measured here: NCCL" in report.build_perfmodel_section(pm)  # the missing GPU rows are stated
    assert "No performance-model run" in report.build_perfmodel_section([])
    assert "No fault-tolerance run" in report.build_ft_section([])


def test_rl_section_is_generated_from_the_recorded_json_and_in_sync_with_the_readme():
    rl = report.load("rl-*.json")
    section = report.build_rl_section(rl)
    assert section in readme_text()
    for r in rl:
        assert all(r["rl"][k]["title"] in section for k in report.RL_KEYS)
    assert "Not measured here" in section and "No RL-loop study" in report.build_rl_section([])


def _verification(chip, passed, failed, device="cpu", commit="abc1234"):
    env = {"platform": "x", "machine": "m", "python": "3.12", "torch": "2.0", "cpu_count": 4, "cpu_model": chip,
           "device": device, "git_commit": commit}
    return {"label": chip, "environment": env,
            "pytest": {"passed": passed, "failed": failed, "skipped": 1, "seconds": 1.0},
            "equivalence": [{"strategy": "ddp", "world": 2, "accum": 1, "backend": "gloo", "max_abs_param_diff": 1e-9,
                             "passed": True}]}


def test_headline_shows_every_machines_test_result_so_failures_cannot_hide():
    """The headline used to print only the first verification record (an old Mac run) and hide a GPU run's failures."""
    old_mac, gpu = _verification("Old Mac", 128, 0), _verification("Big GPU", 190, 2, device="cuda", commit="def5678")
    head = report.build_headline([], [old_mac, gpu], [], [])
    assert "Test suite (Old Mac)" in head and "**128 passed**" in head
    assert "Test suite (Big GPU)" in head and "**190 passed**" in head and "**2 failed**" in head
    assert "DDP / FSDP2 = single process (Big GPU)" in head
    assert "`def5678`" in head and "`abc1234`" in head


def test_headline_training_throughput_is_the_fastest_layernorm_variant_not_the_fp32_one():
    rows = [["small", "SDPA + LayerNorm", 10.0, 100.0, "n/a"],
            ["medium", "manual attn + LayerNorm", "OOM", "OOM", "n/a"],
            ["medium", "SDPA + LayerNorm", 30.0, 5000.0, "n/a"],
            ["medium", "SDPA + RMSNorm", 30.0, 5100.0, "n/a"],            # a different norm: not the default, not counted
            ["medium", "SDPA + LayerNorm + fp16", 8.0, 20000.0, "n/a"]]
    best, fp32 = report.best_training_row(rows)
    assert best[1] == "SDPA + LayerNorm + fp16" and fp32[3] == 5000.0
    rec = {"environment": {"platform": "x", "machine": "m", "python": "3.12", "torch": "2", "cpu_count": 1, "device": "cuda",
                           "gpu_name": "Some GPU"}, "suites": {"train": {"status": "ok", "rows": rows}}}
    head = report.build_headline([rec], [], [], [])
    assert "20,000 tokens/s (medium model, fp16, Some GPU)" in head and "4.0x the fp32 run" in head
    assert report.best_training_row([["tiny", "SDPA + RMSNorm", 1.0, 1.0, "n/a"]]) is None


def test_every_headline_row_names_its_hardware():
    perf, verif, studies, runs, _ = recorded()
    head = report.build_headline(perf, verif, studies, runs)
    rows = [ln for ln in head.splitlines() if ln.startswith("| ") and not ln.startswith(("| Area", "|---"))]
    assert rows
    chips = {report.chip(r["environment"]) for r in list(perf) + list(verif) + list(studies) + list(runs)}
    unnamed = [ln for ln in rows if not any(c in ln for c in chips)]
    assert not unnamed, unnamed
