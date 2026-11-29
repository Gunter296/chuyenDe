"""Stage 03: chạy registry x seed theo budget rồi ghi summary forecasting (Spec §4.7, §12).

Chạy: `python scripts/03_forecast.py [--budget B|A|smoke] [--models ...] [--summary-only]`.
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

from wa.config import load_config, scope_results_to_budget  # noqa: E402
from wa.eval.forecast_summary import build_latency, build_summary  # noqa: E402
from wa.runner import setup_logging  # noqa: E402
from wa.train.predict import MODEL_REGISTRY, seeds_for, train_and_predict  # noqa: E402

logger = logging.getLogger("forecast")


def apply_budget(cfg: dict, budget: str) -> None:
    """Áp budget lên cấu hình (tại chỗ).

    Budget B và A dùng nguyên seed forecasting trong `seeds` (budget A chỉ khác ở stage tune
    MOMS). Budget `smoke` (Spec §12.3): seed và `max_epochs` lấy từ `budget.smoke`. Budget khác B/A
    ghi vào `results/{budget}/` (`scope_results_to_budget`) để không trộn với run thật.

    Args:
        cfg: Cấu hình sửa được (từ `load_config`).
        budget: `B`, `A` hoặc `smoke`.

    Raises:
        ValueError: Budget không có trong cấu hình.
    """
    if budget not in cfg["budget"]:
        raise ValueError(f"Budget không hợp lệ: {budget!r}; chọn từ {sorted(cfg['budget'])}")
    scope_results_to_budget(cfg, budget)
    if budget == "smoke":
        sm = cfg["budget"]["smoke"]
        for key in ("forecast_main", "forecast_ablation"):
            cfg["seeds"][key] = list(sm["seeds"])
        cfg["train"]["max_epochs"] = int(sm["max_epochs"])


def main() -> None:
    """Chạy các run còn thiếu, rồi ghi summary và latency."""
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
    args = ap.parse_args()
    cfg = load_config()
    apply_budget(cfg, args.budget)
    setup_logging(cfg["results_dir"] / "forecast" / "forecast.log")
    t0 = time.time()
    if not args.summary_only:
        jobs = [(m, s) for m in args.models for s in seeds_for(m, cfg)]
        for i, (name, seed) in enumerate(jobs, 1):
            logger.info("[%d/%d] %s seed%d (%.0f s)", i, len(jobs), name, seed, time.time() - t0)
            train_and_predict(name, seed, cfg)
    out = build_summary(cfg, args.models)
    logger.info("Summary: %s", out)
    if not args.no_latency:
        logger.info("Latency: %s", build_latency(cfg, args.models))
    logger.info("Xong stage 03 (%.0f s)", time.time() - t0)


if __name__ == "__main__":
    main()
