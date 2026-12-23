"""Spawned-worker teardown: a Gloo abort after the work is done must not look like a failed run.

CI recorded `terminate called without an active exception` (a C++ thread destroyed while joinable)
killing a rank during teardown, in two different distributed tests on two Python versions. The
helpers under test keep that crash visible but separate from real failures.
"""

import os
import signal
import time

import pytest
from torch.multiprocessing.spawn import ProcessExitedException, ProcessRaisedException

import parallel


# --------------------------------------------------------------------------- worker bodies (module level: spawn pickles by name)
def _wait_for_all_markers(done_dir, nprocs, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if all(os.path.exists(os.path.join(done_dir, f"done-{r}")) for r in range(nprocs)):
            return
        time.sleep(0.05)
    raise TimeoutError("peers never finished")


def _clean(rank, done_dir):
    with parallel.worker_scope(rank, 2, done_dir):
        pass


def _abort_after_everyone_is_done(rank, done_dir):
    parallel.mark_done(done_dir, rank)
    _wait_for_all_markers(done_dir, 2)
    if rank == 1:
        os.abort()  # SIGABRT, like the Gloo teardown crash
    time.sleep(30)  # rank 0 is still "tearing down" when the parent notices


def _abort_before_finishing(rank, done_dir):
    if rank == 1:
        os.abort()
    parallel.mark_done(done_dir, rank)
    time.sleep(30)


def _segfault_after_done(rank, done_dir):
    parallel.mark_done(done_dir, rank)
    _wait_for_all_markers(done_dir, 2)
    if rank == 1:
        os.kill(os.getpid(), signal.SIGSEGV)
    time.sleep(30)


def _raises(rank, done_dir):
    with parallel.worker_scope(rank, 2, done_dir):
        if rank == 1:
            raise ValueError("training bug")


# --------------------------------------------------------------------------- real processes
def test_clean_workers_exit_zero_and_report_nothing():
    assert parallel.spawn_workers(_clean, (), nprocs=2) is None


def test_abort_after_all_ranks_finished_is_reported_not_raised():
    with pytest.warns(RuntimeWarning, match="aborted during process-group teardown"):
        note = parallel.spawn_workers(_abort_after_everyone_is_done, (), nprocs=2)
    assert "rank 1" in note


def test_abort_before_the_work_finished_still_fails():
    with pytest.raises(ProcessExitedException, match="SIGABRT"):
        parallel.spawn_workers(_abort_before_finishing, (), nprocs=2)


def test_other_signals_are_never_excused():
    with pytest.raises(ProcessExitedException, match="SIGSEGV"):
        parallel.spawn_workers(_segfault_after_done, (), nprocs=2)


def test_a_python_exception_in_a_worker_propagates():
    with pytest.raises(ProcessRaisedException, match="training bug"):
        parallel.spawn_workers(_raises, (), nprocs=2)


# --------------------------------------------------------------------------- the pieces
class _Exc(Exception):
    def __init__(self, signal_name):
        self.signal_name = signal_name


def test_teardown_only_abort_needs_sigabrt_and_every_marker(tmp_path):
    d = str(tmp_path)
    parallel.mark_done(d, 0)
    assert not parallel.teardown_only_abort(_Exc("SIGABRT"), d, 2)  # rank 1 never finished
    parallel.mark_done(d, 1)
    assert parallel.teardown_only_abort(_Exc("SIGABRT"), d, 2)
    assert not parallel.teardown_only_abort(_Exc("SIGSEGV"), d, 2)
    assert not parallel.teardown_only_abort(_Exc(None), d, 2)  # plain non-zero exit code


def test_worker_scope_order_on_success_and_on_error(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(parallel.dist, "barrier", lambda *a, **k: calls.append("barrier"))
    monkeypatch.setattr(parallel.dist, "destroy_process_group", lambda *a, **k: calls.append("destroy"))
    monkeypatch.setattr(parallel, "finish_worker", lambda code=0: calls.append(f"exit{code}"))
    monkeypatch.setattr(parallel.multiprocessing, "parent_process", lambda: object())  # pretend: spawned child

    with parallel.worker_scope(1, 2, str(tmp_path)):
        calls.append("work")
    assert calls == ["work", "barrier", "destroy", "exit0"]
    assert (tmp_path / "done-1").exists()  # marked before the teardown that may crash

    calls.clear()
    (tmp_path / "done-1").unlink()
    with pytest.raises(ValueError):
        with parallel.worker_scope(1, 2, str(tmp_path)):
            raise ValueError("boom")
    assert calls == ["destroy"]  # no barrier (a crashed peer never arrives), no hard exit, no marker
    assert not (tmp_path / "done-1").exists()


def test_finish_worker_flushes_then_exits_without_finalisation(monkeypatch):
    events = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def flush(self):
            events.append(f"flush-{self.name}")

    monkeypatch.setattr(parallel.sys, "stdout", Stream("out"))
    monkeypatch.setattr(parallel.sys, "stderr", Stream("err"))
    monkeypatch.setattr(parallel.os, "_exit", lambda code: events.append(f"_exit({code})"))
    parallel.finish_worker(3)
    assert events == ["flush-out", "flush-err", "_exit(3)"]


def test_worker_scope_never_exits_the_callers_own_process(tmp_path):
    """Called from the main process (a test, a notebook) the scope must return, not kill it."""
    with parallel.worker_scope(0, 1, str(tmp_path)):
        pass
    assert (tmp_path / "done-0").exists()  # reached: the interpreter is still alive
