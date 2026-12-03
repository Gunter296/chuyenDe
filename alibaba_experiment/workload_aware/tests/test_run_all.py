"""`run_all`: dừng chủ động (mã 75), cờ chia lượt, STOP file còn sót (Spec §5.1)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from wa.config import WA_ROOT, apply_budget_scope, load_config, stage_dir


def _load_run_all():
    path = WA_ROOT / "scripts" / "run_all.py"
    spec = importlib.util.spec_from_file_location("run_all_script_t4", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Proc:
    """Giả `subprocess.Popen`: `poll()` trả None `ticks` lần rồi trả mã thoát."""

    def __init__(self, code: int, ticks: int = 0) -> None:
        self.code, self.ticks, self.returncode = code, ticks, None

    def poll(self):
        if self.ticks > 0:
            self.ticks -= 1
            return None
        self.returncode = self.code
        return self.code

    def wait(self, timeout=None):
        self.returncode = self.code
        return self.code


class _FakeRun:
    """Giả `subprocess.Popen`: ghi lại lệnh, trả tiến trình giả theo tên script (mặc định mã 0)."""

    def __init__(self, codes: dict[str, int] | None = None, ticks: int = 0) -> None:
        self.codes, self.cmds, self.ticks = codes or {}, [], ticks

    def __call__(self, cmd, **kwargs):
        self.cmds.append(list(cmd))
        script = Path(cmd[1]).name
        return _Proc(self.codes.get(script, 0), self.ticks)

    def scripts(self) -> list[str]:
        return [Path(c[1]).name for c in self.cmds]


class _Sub:
    """Thay riêng tham chiếu `subprocess` của run_all (không vá `subprocess.Popen` toàn cục).

    Vá toàn cục làm `import asyncio` lần đầu (do torch/unittest.mock) hỏng giữa chừng, gây lỗi
    dây chuyền ở các test sau.
    """

    def __init__(self, popen) -> None:
        self.Popen = popen


@pytest.fixture
def ra(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for k in ("cache", "results"):
        monkeypatch.setenv(f"WA_{k.upper()}_DIR", str(tmp_path / k))
    monkeypatch.setenv("WA_DATA_DIR", str(tmp_path / "data"))
    return _load_run_all()


def _cfg(budget: str = "A") -> dict:
    cfg = load_config()
    apply_budget_scope(cfg, budget)
    return cfg


def test_exit_75_means_stopped_not_failed(ra, monkeypatch) -> None:
    cfg = _cfg()
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun({"03_forecast.py": 75})))
    assert ra.run_stage("03", "A", cfg, ["03"], force=True) == "stopped"
    assert not ra.stage_marker(stage_dir(cfg, "03")).exists()


def test_exit_0_is_done(ra, monkeypatch) -> None:
    cfg = _cfg()
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun()))
    assert ra.run_stage("03", "A", cfg, ["03"], force=True) == "done"
    assert ra.stage_marker(stage_dir(cfg, "03")).exists()


def test_exit_1_still_raises(ra, monkeypatch) -> None:
    cfg = _cfg()
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun({"03_forecast.py": 1})))
    with pytest.raises(RuntimeError, match="Stage 03"):
        ra.run_stage("03", "A", cfg, ["03"], force=True)


def test_stopped_stage_does_not_invalidate_later(ra, monkeypatch) -> None:
    cfg = _cfg()
    for st in ("05", "06"):
        ra.mark_stage_done(stage_dir(cfg, st))
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun({"04_tune_moms.py": 75})))
    assert ra.run_stage("04", "A", cfg, ["04"], force=True) == "stopped"
    assert ra.stage_marker(stage_dir(cfg, "05")).exists()
    assert ra.stage_marker(stage_dir(cfg, "06")).exists()


def test_stage_cmd_extra_args_only_for_stoppable(ra, monkeypatch) -> None:
    cfg = _cfg()
    fake = _FakeRun()
    monkeypatch.setattr(ra, "subprocess", _Sub(fake))
    ra.run_stage("03", "A", cfg, ["03"], force=True, extra=["--max-runs", "2"])
    ra.run_stage("06", "A", cfg, ["06"], force=True, extra=["--max-runs", "2"])
    assert fake.cmds[0][-2:] == ["--max-runs", "2"]
    assert "--max-runs" not in fake.cmds[1]


def _main(ra, monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["run_all.py", *argv])
    ra.main()


def test_main_stops_after_stopped_stage(ra, monkeypatch) -> None:
    fake = _FakeRun({"03_forecast.py": 75})
    monkeypatch.setattr(ra, "subprocess", _Sub(fake))
    _main(ra, monkeypatch, "--budget", "smoke", "--from", "03", "--max-runs", "5")
    assert fake.scripts() == ["03_forecast.py"]
    assert fake.cmds[0][-2:] == ["--max-runs", "5"]
    cfg = _cfg("smoke")
    log = (Path(cfg["results_dir"]) / "progress.log").read_text(encoding="utf-8")
    assert "dừng chủ động" in log and "chạy lại đúng lệnh cũ" in log


def test_stale_stop_file_removed_at_start(ra, monkeypatch) -> None:
    cfg = _cfg("smoke")
    stop = Path(cfg["results_dir"]) / "STOP"
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text("", encoding="utf-8")
    fake = _FakeRun()
    monkeypatch.setattr(ra, "subprocess", _Sub(fake))
    _main(ra, monkeypatch, "--budget", "smoke", "--only", "06")
    assert not stop.exists() and fake.scripts() == ["06_report.py"]
    log = (Path(cfg["results_dir"]) / "progress.log").read_text(encoding="utf-8")
    assert "STOP" in log


def test_time_limit_already_expired_runs_nothing(ra, monkeypatch) -> None:
    fake = _FakeRun()
    monkeypatch.setattr(ra, "subprocess", _Sub(fake))
    _main(ra, monkeypatch, "--budget", "smoke", "--time-limit", "0")
    assert fake.cmds == []


def test_time_limit_passed_as_remaining_seconds(ra, monkeypatch) -> None:
    fake = _FakeRun()
    monkeypatch.setattr(ra, "subprocess", _Sub(fake))
    _main(ra, monkeypatch, "--budget", "smoke", "--only", "03", "--time-limit", "600")
    cmd = fake.cmds[0]
    assert 0 < float(cmd[cmd.index("--time-limit") + 1]) <= 600


# ------------------------------------------------------------------ trang HTML khi stage đang chạy


def _recording_pages(ra, monkeypatch):
    """Bọc `write_stage_page`: ghi lại trạng thái và kiểm thẻ refresh của trang đang chạy."""
    seen: list[str] = []
    real = ra.write_stage_page

    def wrapper(stage, cfg, status):
        path = real(stage, cfg, status)
        seen.append(status.state)
        text = path.read_text(encoding="utf-8")
        assert ('http-equiv="refresh"' in text) == (status.state == "running")
        return path

    monkeypatch.setattr(ra, "write_stage_page", wrapper)
    return seen


def test_pages_written_while_running(ra, monkeypatch) -> None:
    cfg = _cfg()
    monkeypatch.setattr(ra, "PAGE_REFRESH_S", 0)
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun(ticks=3)))
    seen = _recording_pages(ra, monkeypatch)
    assert ra.run_stage("04", "A", cfg, ["04"], force=True) == "done"
    assert seen.count("running") >= 3 and seen[-1] == "done"


def test_final_page_has_no_refresh_and_index_written(ra, monkeypatch) -> None:
    cfg = _cfg()
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun()))
    ra.run_stage("03", "A", cfg, ["03"], force=True)
    pages = Path(cfg["results_dir"]) / "pages"
    text = (pages / "03.html").read_text(encoding="utf-8")
    assert "refresh" not in text and "Đã xong" in text
    assert (pages / "index.html").is_file()


def test_stopped_and_failed_pages(ra, monkeypatch) -> None:
    cfg = _cfg()
    pages = Path(cfg["results_dir"]) / "pages"
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun({"03_forecast.py": 75})))
    ra.run_stage("03", "A", cfg, ["03"], force=True)
    assert "dừng chủ động" in (pages / "03.html").read_text(encoding="utf-8")
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun({"04_tune_moms.py": 1})))
    with pytest.raises(RuntimeError):
        ra.run_stage("04", "A", cfg, ["04"], force=True)
    assert "Lỗi" in (pages / "04.html").read_text(encoding="utf-8")


def test_skipped_done_stage_gets_done_page(ra, monkeypatch) -> None:
    cfg = _cfg()
    ra.mark_stage_done(stage_dir(cfg, "03"))
    fake = _FakeRun()
    monkeypatch.setattr(ra, "subprocess", _Sub(fake))
    assert ra.run_stage("03", "A", cfg, ["03"], force=False) == "done"
    assert fake.cmds == []
    assert "Đã xong" in (Path(cfg["results_dir"]) / "pages" / "03.html").read_text(encoding="utf-8")


def test_page_failure_does_not_fail_stage(ra, monkeypatch) -> None:
    cfg = _cfg()

    def boom(*a, **k):
        raise RuntimeError("không ghi được trang")

    monkeypatch.setattr(ra, "write_stage_page", boom)
    monkeypatch.setattr(ra, "write_index", boom)
    monkeypatch.setattr(ra, "subprocess", _Sub(_FakeRun()))
    assert ra.run_stage("03", "A", cfg, ["03"], force=True) == "done"
