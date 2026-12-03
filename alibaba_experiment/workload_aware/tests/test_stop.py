"""Điều kiện dừng sạch dùng chung (`wa.stop`)."""

from __future__ import annotations

import signal
import time
from pathlib import Path

import pytest

from wa.stop import EXIT_STOPPED, StopCondition, StopRequested, install_sigint


def test_exit_code_and_exception_type() -> None:
    assert EXIT_STOPPED == 75
    assert issubclass(StopRequested, Exception)


def test_stop_file_triggers(tmp_path: Path) -> None:
    f = tmp_path / "STOP"
    stop = StopCondition(stop_file=f)
    assert not stop.should_stop()
    f.write_text("", encoding="utf-8")
    assert stop.should_stop()
    assert "STOP" in stop.reason()


def test_deadline_triggers() -> None:
    assert StopCondition(deadline=time.time() - 1).should_stop()
    assert not StopCondition(deadline=time.time() + 3600).should_stop()


def test_max_runs_zero_stops_immediately() -> None:
    assert StopCondition(max_runs=0).should_stop()


def test_note_run_counts_to_max() -> None:
    stop = StopCondition(max_runs=2)
    assert not stop.should_stop()
    stop.note_run()
    assert not stop.should_stop()
    stop.note_run()
    assert stop.should_stop()
    assert stop.runs_done == 2


def test_no_limits_never_stops() -> None:
    stop = StopCondition()
    for _ in range(5):
        stop.note_run()
    assert not stop.should_stop()


def test_from_args_sets_deadline_and_limits(tmp_path: Path) -> None:
    stop = StopCondition.from_args(tmp_path / "STOP", 60.0, 3)
    assert stop.max_runs == 3 and stop.stop_file == tmp_path / "STOP"
    assert stop.deadline is not None and 0 < stop.deadline - time.time() <= 60.0
    none = StopCondition.from_args(None, None, None)
    assert none.deadline is None and none.max_runs is None and not none.should_stop()


def test_sigint_sets_interrupted_once() -> None:
    old = signal.getsignal(signal.SIGINT)
    try:
        stop = StopCondition()
        install_sigint(stop)
        handler = signal.getsignal(signal.SIGINT)
        assert not stop.should_stop()
        handler(signal.SIGINT, None)  # lần 1: dừng sạch
        assert stop.should_stop() and "Ctrl+C" in stop.reason()
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGINT, None)  # lần 2: ngắt cứng
    finally:
        signal.signal(signal.SIGINT, old)


# ---------------------------------------------- cờ dòng lệnh dùng chung cho script stage


def test_add_stop_args_and_stop_from_args(tmp_path: Path) -> None:
    import argparse

    from wa.stop import add_stop_args, stop_from_args

    ap = argparse.ArgumentParser()
    add_stop_args(ap)
    args = ap.parse_args(["--time-limit", "30", "--max-runs", "4"])
    stop = stop_from_args(args, tmp_path)
    assert stop.max_runs == 4 and stop.deadline is not None
    assert stop.stop_file == tmp_path / "STOP"  # mặc định: results/<budget>/STOP
    custom = stop_from_args(ap.parse_args(["--stop-file", str(tmp_path / "X")]), tmp_path)
    assert custom.stop_file == tmp_path / "X"


def test_note_stopped_writes_progress_and_exits_75(tmp_path: Path) -> None:
    from wa.stop import note_stopped

    stop = StopCondition(max_runs=0)
    with pytest.raises(SystemExit) as exc:
        note_stopped(tmp_path, "tune", 3, 10, stop)
    assert exc.value.code == EXIT_STOPPED
    log = (tmp_path / "progress.log").read_text(encoding="utf-8")
    assert "[tune]" in log and "3/10" in log and "còn 7" in log
