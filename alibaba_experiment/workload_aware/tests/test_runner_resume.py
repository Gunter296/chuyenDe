"""`run_once` giữ lại run dở khi `keep_partial` cho phép (Spec §5.2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from wa.runner import run_once
from wa.stop import StopRequested


def _has_state(d: Path) -> bool:
    return (d / "state.pt").exists()


def test_done_run_skipped(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    (run / "DONE").write_text("ok", encoding="utf-8")
    called = []
    assert run_once(run, lambda d: called.append(d), keep_partial=_has_state) is False
    assert called == []


def test_partial_without_state_deleted(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    (run / "stale.txt").write_text("dở", encoding="utf-8")
    assert run_once(run, lambda d: None, keep_partial=_has_state) is True
    assert not (run / "stale.txt").exists() and (run / "DONE").exists()


def test_partial_with_state_kept(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    (run / "state.pt").write_text("x", encoding="utf-8")
    seen = []
    run_once(run, lambda d: seen.append((d / "state.pt").exists()), keep_partial=_has_state)
    assert seen == [True] and (run / "DONE").exists()


def test_default_still_deletes_partial(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    (run / "state.pt").write_text("x", encoding="utf-8")
    run_once(run, lambda d: None)
    assert not (run / "state.pt").exists()


def test_stop_requested_propagates_without_done(tmp_path: Path) -> None:
    run = tmp_path / "r"

    def body(d: Path) -> None:
        (d / "state.pt").write_text("x", encoding="utf-8")
        raise StopRequested("dừng")

    with pytest.raises(StopRequested):
        run_once(run, body, keep_partial=_has_state)
    assert (run / "state.pt").exists() and not (run / "DONE").exists()
