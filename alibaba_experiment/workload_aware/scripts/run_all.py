"""Chạy tuần tự các stage 00 -> 06 của pipeline (Spec §12.3).

Chạy: `python scripts/run_all.py --budget {B,A,smoke} [--from STAGE] [--only STAGE]
[--time-limit GIÂY] [--max-runs N]`. Chia lượt: `--time-limit` (tính cho cả lần chạy), `--max-runs`
(áp cho mỗi lần gọi stage có nhiều run), hoặc tạo file `results/<budget>/STOP`, hoặc Ctrl+C thì
dừng sạch; stage thoát mã 75 là dừng chủ động (không lỗi), chạy lại đúng lệnh cũ để tiếp tục.
Mỗi stage là một script chạy bằng subprocess (Windows spawn an toàn). Stage xong thì ghi `DONE`
vào `stages/NN/` (stage 01-02: trong cache; còn lại: trong results), nên dừng hay tắt máy rồi chạy
lại sẽ bỏ qua các stage đã xong; các stage 03-05 còn tự resume theo từng run. Tiến độ và ETA ghi
vào `results/progress.log` (đã scope theo budget). Stage 00 cần cache để benchmark: nếu lần đầu chưa
có cache thì nó chỉ kiểm tra môi trường, và được chạy lại ngay sau stage 02 để có ETA cho 03-05.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.config import WA_ROOT, apply_budget_scope, load_config, stage_dir  # noqa: E402
from wa.report.stage_pages import StageStatus, write_index, write_stage_page  # noqa: E402
from wa.runner import mark_stage_done, setup_logging, stage_marker  # noqa: E402
from wa.stop import EXIT_STOPPED  # noqa: E402

logger = logging.getLogger("run_all")
SCRIPTS = WA_ROOT / "scripts"
STAGES: dict[str, str] = {
    "00": "00_env_benchmark.py",
    "01": "01_build_cache.py",
    "02": "02_precompute_snapshots.py",
    "03": "03_forecast.py",
    "04": "04_tune_moms.py",
    "05": "05_run_sched.py",
    "06": "06_report.py",
}
# Stage chạy lại thì kết quả của các stage này cũ đi: 04 có thể đổi `selected.json` nên 05-06
# phải chạy lại (H1 scenario 3); 05 có run mới nên report 06 phải dựng lại.
INVALIDATES: dict[str, tuple[str, ...]] = {"04": ("05", "06"), "05": ("06",)}
# Stage nhận cờ chia lượt (`--time-limit`, `--max-runs`, `--stop-file`).
STOPPABLE: tuple[str, ...] = ("03", "04", "05")
_INTERRUPTED = {"hit": False}  # đặt khi run_all nhận Ctrl+C (stage con tự dừng sạch)
PAGE_REFRESH_S = 15  # chu kỳ dựng lại trang HTML khi stage đang chạy


def parse_stage(text: str) -> str:
    """Chuẩn hoá mã stage (`3`, `03` đều hợp lệ).

    Raises:
        argparse.ArgumentTypeError: Mã không thuộc `00`..`06`.
    """
    st = text.strip().zfill(2)
    if st not in STAGES:
        raise argparse.ArgumentTypeError(f"Stage không hợp lệ: {text!r}; chọn từ {sorted(STAGES)}")
    return st


def select_stages(first: str | None, only: str | None) -> list[str]:
    """Danh sách stage cần chạy theo `--from` / `--only`.

    Args:
        first: Stage bắt đầu (chạy từ đây đến hết); None là từ đầu.
        only: Chỉ chạy đúng stage này; không dùng chung với `first`.

    Returns:
        Danh sách mã stage theo thứ tự.

    Raises:
        ValueError: Dùng cả `--from` và `--only`.
    """
    ids = list(STAGES)
    if only is not None:
        if first is not None:
            raise ValueError("Không dùng chung --from và --only")
        return [only]
    return ids[ids.index(first) :] if first is not None else ids


def stage_cmd(stage: str, budget: str, extra: list[str] | None = None) -> list[str]:
    """Lệnh chạy một stage; `extra` (cờ chia lượt) chỉ được thêm cho stage trong `STOPPABLE`."""
    cmd = [sys.executable, str(SCRIPTS / STAGES[stage]), "--budget", budget]
    return cmd + list(extra or []) if stage in STOPPABLE else cmd


def _estimate(cfg: dict) -> dict | None:
    """`estimate.stage_s` từ `benchmark.json` của budget, hoặc None nếu chưa có benchmark."""
    path = Path(cfg["results_dir"]) / "benchmark.json"
    if not path.is_file():
        return None
    est = json.loads(path.read_text(encoding="utf-8")).get("estimate")
    return est["stage_s"] if est else None


def _eta_seconds(cfg: dict, remaining: list[str]) -> float | None:
    """ETA (giây) còn lại cho các stage `remaining` theo benchmark; None nếu không biết."""
    stage_s = _estimate(cfg)
    known = [stage_s[s] for s in remaining if stage_s and s in stage_s]
    return float(sum(known)) if stage_s and known else None


def _disk_state(cfg: dict, stage: str) -> str:
    """Trạng thái suy từ marker `DONE` (cho stage không chạy trong lần gọi này)."""
    return "done" if stage_marker(stage_dir(cfg, stage)).exists() else "pending"


def _page(
    stage: str, cfg: dict, state: str, t0: float, plan: list[str], states: dict[str, str]
) -> None:
    """Dựng lại trang của stage và index; mọi lỗi chỉ được log, không làm hỏng stage."""
    try:
        states[stage] = state
        status = StageStatus(
            state,
            elapsed_s=time.time() - t0,
            eta_s=_eta_seconds(cfg, plan) if state == "running" else None,
            updated=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        write_stage_page(stage, cfg, status)
        write_index(cfg, {st: StageStatus(states.get(st) or _disk_state(cfg, st)) for st in STAGES})
    except Exception:  # noqa: BLE001 (trang chỉ để theo dõi)
        logger.exception("Không dựng được trang HTML của stage %s", stage)


def _eta_text(cfg: dict, remaining: list[str]) -> str:
    """ETA (giây) còn lại cho các stage `remaining` theo benchmark; `n/a` nếu không biết."""
    eta = _eta_seconds(cfg, remaining)
    if eta is None:
        return "n/a (chưa có benchmark)"
    return f"~{eta:.0f} s theo benchmark (chưa gồm stage 01-02)"


def _benchmarked(cfg: dict) -> bool:
    """True nếu `benchmark.json` đã có kết quả đo thật (không chỉ báo cáo môi trường)."""
    path = Path(cfg["results_dir"]) / "benchmark.json"
    return path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("bench") is not None


def _note(cfg: dict, msg: str) -> None:
    """Ghi một dòng vào `progress.log` và log chuẩn."""
    logger.info(msg)
    path = Path(cfg["results_dir"]) / "progress.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [run_all] {msg}\n")


def run_stage(
    stage: str,
    budget: str,
    cfg: dict,
    plan: list[str],
    force: bool,
    extra: list[str] | None = None,
    states: dict[str, str] | None = None,
) -> str:
    """Chạy một stage (trừ khi đã có `DONE`) và ghi tiến độ.

    Stage chạy thật (không bỏ qua) thì xoá `DONE` của các stage phụ thuộc (`INVALIDATES`).

    Args:
        stage: Mã stage.
        budget: `B`, `A` hoặc `smoke`.
        cfg: Cấu hình đã scope theo budget.
        plan: Các stage còn lại (kể cả stage này) để tính ETA.
        force: True thì xoá `DONE` cũ và chạy lại (dùng cho `--only`).
        extra: Cờ chia lượt truyền cho stage trong `STOPPABLE`.
        states: Trạng thái các stage trong lần gọi này (cho `pages/index.html`); None là bỏ qua.

    Returns:
        `"done"` (xong hoặc đã bỏ qua) hoặc `"stopped"` (stage thoát mã 75: dừng chủ động, không
        ghi `DONE`, không xoá `DONE` của stage sau).

    Raises:
        RuntimeError: Script stage thoát với mã khác 0 (kèm mã và tên stage).
    """
    states = {} if states is None else states
    marker = stage_marker(stage_dir(cfg, stage))
    if force and marker.exists():
        marker.unlink()
    if marker.exists() and (stage != "00" or _benchmarked(cfg)):
        _note(cfg, f"Stage {stage}: bỏ qua (DONE)")
        _page(stage, cfg, "done", time.time(), plan, states)
        return "done"
    _note(cfg, f"Stage {stage} bắt đầu; ETA các stage còn lại {_eta_text(cfg, plan)}")
    t0 = time.time()
    # Ép UTF-8 cho subprocess: console Windows mặc định cp1252, không in được tiếng Việt.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    cmd = stage_cmd(stage, budget, extra)
    _page(stage, cfg, "running", t0, plan, states)
    proc = subprocess.Popen(cmd, env=env, cwd=WA_ROOT)
    while proc.poll() is None:
        time.sleep(PAGE_REFRESH_S)
        _page(stage, cfg, "running", t0, plan, states)
    code = int(proc.returncode)
    if code == EXIT_STOPPED or (code != 0 and _INTERRUPTED["hit"]):
        _note(cfg, f"Stage {stage} dừng chủ động sau {time.time() - t0:.0f} s (mã thoát {code})")
        _page(stage, cfg, "stopped", t0, plan, states)
        return "stopped"
    if code != 0:
        _page(stage, cfg, "failed", t0, plan, states)
        _note(cfg, f"ERROR stage {stage} thất bại (mã thoát {code}) sau {time.time() - t0:.0f} s")
        raise RuntimeError(f"Stage {stage} ({STAGES[stage]}) thoát với mã {code}")
    # Stage 00 không benchmark được khi chưa có cache: chưa đánh dấu DONE để chạy lại sau stage 02.
    if stage != "00" or _benchmarked(cfg):
        mark_stage_done(stage_dir(cfg, stage))
    for later in INVALIDATES.get(stage, ()):
        stale = stage_marker(stage_dir(cfg, later))
        if stale.exists():
            stale.unlink()
            _note(cfg, f"Stage {later}: xoá DONE vì stage {stage} vừa chạy lại")
    _note(cfg, f"Stage {stage} xong sau {time.time() - t0:.0f} s")
    _page(stage, cfg, "done", t0, plan, states)
    return "done"


def _stop_reason(args: argparse.Namespace, t0: float, stop_file: Path) -> str:
    """Lý do phải dừng trước khi bắt đầu stage kế tiếp (rỗng nếu chưa cần)."""
    if _INTERRUPTED["hit"]:
        return "nhận Ctrl+C"
    if stop_file.exists():
        return f"có file STOP ({stop_file})"
    if args.time_limit is not None and time.time() - t0 >= args.time_limit:
        return "hết --time-limit"
    return ""


def _stop_args(args: argparse.Namespace, t0: float, stop_file: Path) -> list[str]:
    """Cờ chia lượt truyền cho stage con: thời gian còn lại, `--max-runs`, file STOP."""
    extra = ["--stop-file", str(stop_file)]
    if args.time_limit is not None:
        extra += ["--time-limit", f"{max(args.time_limit - (time.time() - t0), 0.0):.1f}"]
    if args.max_runs is not None:
        extra += ["--max-runs", str(args.max_runs)]
    return extra


def main() -> None:
    """Chạy các stage đã chọn; dừng ở stage đầu tiên lỗi hoặc khi dừng chủ động."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    ap.add_argument("--from", dest="first", type=parse_stage, help="chạy từ stage này đến hết")
    ap.add_argument("--only", type=parse_stage, help="chỉ chạy đúng stage này")
    ap.add_argument("--time-limit", type=float, default=None, help="dừng sạch sau ngần này giây")
    ap.add_argument("--max-runs", type=int, default=None, help="tối đa N run mới mỗi lần gọi stage")
    args = ap.parse_args()
    cfg = load_config()
    apply_budget_scope(cfg, args.budget)
    setup_logging(Path(cfg["results_dir"]) / "run_all.log")
    plan = select_stages(args.first, args.only)
    t0 = time.time()
    stop_file = Path(cfg["results_dir"]) / "STOP"
    if stop_file.exists():
        stop_file.unlink()
        _note(cfg, f"Đã xoá file STOP còn sót từ lần trước ({stop_file})")
    signal.signal(signal.SIGINT, lambda *_: _INTERRUPTED.update(hit=True))
    states: dict[str, str] = {}
    _note(cfg, f"Budget {args.budget}: chạy stage {', '.join(plan)}")
    for i, stage in enumerate(plan):
        reason = _stop_reason(args, t0, stop_file)
        if reason:
            _note(
                cfg,
                f"Dừng chủ động trước stage {stage}: {reason}; chạy lại đúng lệnh cũ để tiếp tục",
            )
            return
        extra = _stop_args(args, t0, stop_file)
        result = run_stage(stage, args.budget, cfg, plan[i:], args.only is not None, extra, states)
        if result == "stopped":
            _note(cfg, f"Dừng chủ động ở stage {stage}; chạy lại đúng lệnh cũ để tiếp tục")
            return
        if stage == "02" and args.only is None and not _benchmarked(cfg):
            # Có cache rồi: chạy lại stage 00 để benchmark (lần trước chưa đo được vì thiếu cache).
            run_stage("00", args.budget, cfg, plan[i + 1 :], force=True, states=states)
    _note(cfg, f"Xong toàn bộ sau {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
