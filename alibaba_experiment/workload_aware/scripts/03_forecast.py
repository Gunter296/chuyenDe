"""Stage 03: chạy registry x seed theo budget rồi ghi summary forecasting (Spec §4.7, §12).

Chạy: `python scripts/03_forecast.py [--budget B|A|smoke] [--models ...] [--summary-only]
[--time-limit GIÂY] [--max-runs N] [--stop-file PATH]`. Chia lượt: hết giờ, đủ N run mới, có
file STOP (mặc định `results/<budget>/STOP`) hoặc Ctrl+C thì dừng sạch (cuối epoch đã lưu state,
hoặc trước run kế tiếp), không ghi summary và thoát mã 75; chạy lại đúng lệnh cũ để tiếp tục.
Mỗi run nằm trong `results/forecast/{model}/seed{s}/` và được bọc bởi `run_once`: run đã có
`DONE` thì bỏ qua, run dở bị xoá rồi chạy lại. Summary ghi vào `results/forecast/summary/`:
`per_machine_mae.csv`, `pooled.csv`, `mase.csv`, `overload.csv`, `mean200.csv`, `tests.csv`,
`latency.csv`. Cần `cache/` (script 01) và `cache/snapshots/` + `scalers.json` (script 02).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.config import apply_budget_scope, load_config  # noqa: E402
from wa.eval.forecast_summary import build_latency, build_summary  # noqa: E402
from wa.runner import setup_logging  # noqa: E402
from wa.stop import EXIT_STOPPED, StopCondition, StopRequested, install_sigint  # noqa: E402
from wa.train.predict import MODEL_REGISTRY, seeds_for, train_and_predict  # noqa: E402

logger = logging.getLogger("forecast")


def apply_budget(cfg: dict, budget: str) -> None:
    """Áp budget lên cấu hình (tại chỗ).

    Budget B và A dùng nguyên seed forecasting trong `seeds` (budget A chỉ khác ở stage tune
    MOMS). Budget `smoke` (Spec §12.3): seed và `max_epochs` lấy từ `budget.smoke`. Budget khác B/A
    ghi vào `results/{budget}/` và `cache/{budget}/` (`apply_budget_scope`; smoke còn thu nhỏ
    số machine và số bin) để không trộn với run thật.

    Args:
        cfg: Cấu hình sửa được (từ `load_config`).
        budget: `B`, `A` hoặc `smoke`.

    Raises:
        ValueError: Budget không có trong cấu hình.
    """
    apply_budget_scope(cfg, budget)  # raise ValueError nếu budget lạ; scope results + cache
    if budget == "smoke":
        sm = cfg["budget"]["smoke"]
        for key in ("forecast_main", "forecast_ablation"):
            cfg["seeds"][key] = list(sm["seeds"])
        cfg["train"]["max_epochs"] = int(sm["max_epochs"])


def _is_done(cfg: dict, name: str, seed: int) -> bool:
    """Run `name`/`seed` đã có `DONE` chưa."""
    return (Path(cfg["results_dir"]) / "forecast" / name / f"seed{seed}" / "DONE").exists()


def run_jobs(cfg: dict, jobs: list[tuple[str, int]], stop: StopCondition) -> tuple[int, int, bool]:
    """Chạy tuần tự các job (model, seed) còn thiếu, dừng sạch khi `stop` kích hoạt.

    Chỉ job chưa `DONE` mới bị chặn bởi điều kiện dừng (job đã xong không tốn gì).

    Args:
        cfg: Cấu hình đã scope theo budget.
        jobs: Danh sách `(model, seed)`.
        stop: Điều kiện dừng; `train_and_predict` gọi `stop.note_run()` cho mỗi run mới.

    Returns:
        `(số job đã DONE, tổng job, đã dừng sớm)`.
    """
    t0 = time.time()
    try:
        for i, (name, seed) in enumerate(jobs, 1):
            if not _is_done(cfg, name, seed) and stop.should_stop():
                logger.info("Dừng sạch trước %s seed%d: %s", name, seed, stop.reason())
                return sum(_is_done(cfg, n, s) for n, s in jobs), len(jobs), True
            logger.info("[%d/%d] %s seed%d (%.0f s)", i, len(jobs), name, seed, time.time() - t0)
            train_and_predict(name, seed, cfg, stop=stop)
    except StopRequested as exc:
        logger.info("Dừng sạch giữa run: %s", exc)
        return sum(_is_done(cfg, n, s) for n, s in jobs), len(jobs), True
    return len(jobs), len(jobs), False


def main() -> None:
    """Chạy các run còn thiếu, rồi ghi summary và latency (thoát 75 nếu dừng chủ động)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    ap.add_argument(
        "--models", nargs="+", default=list(MODEL_REGISTRY), choices=list(MODEL_REGISTRY)
    )
    ap.add_argument("--summary-only", action="store_true", help="bỏ qua train, chỉ tổng hợp")
    ap.add_argument("--no-latency", action="store_true", help="bỏ đo latency")
    ap.add_argument("--time-limit", type=float, default=None, help="dừng sạch sau ngần này giây")
    ap.add_argument("--max-runs", type=int, default=None, help="chỉ chạy tối đa N run mới")
    ap.add_argument("--stop-file", type=Path, default=None, help="tồn tại file này thì dừng sạch")
    args = ap.parse_args()
    cfg = load_config()
    apply_budget(cfg, args.budget)
    setup_logging(cfg["results_dir"] / "forecast" / "forecast.log")
    t0 = time.time()
    if not args.summary_only:
        stop_file = args.stop_file or Path(cfg["results_dir"]) / "STOP"
        stop = StopCondition.from_args(stop_file, args.time_limit, args.max_runs)
        install_sigint(stop)
        jobs = [(m, s) for m in args.models for s in seeds_for(m, cfg)]
        done, total, stopped = run_jobs(cfg, jobs, stop)
        if stopped:
            msg = (
                f"[forecast] dừng chủ động: {done}/{total} run xong, "
                f"còn {total - done} ({stop.reason()})"
            )
            logger.info(msg)
            with (Path(cfg["results_dir"]) / "progress.log").open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
            sys.exit(EXIT_STOPPED)
    out = build_summary(cfg, args.models)
    logger.info("Summary: %s", out)
    if not args.no_latency:
        logger.info("Latency: %s", build_latency(cfg, args.models))
    logger.info("Xong stage 03 (%.0f s)", time.time() - t0)


if __name__ == "__main__":
    main()
