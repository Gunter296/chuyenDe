"""Stage 05: thí nghiệm scheduling trên test (Spec §6.5, §12.1).

Chạy: `python scripts/05_run_sched.py [--budget B|A|smoke] [--time-limit GIÂY] [--max-runs N]
[--stop-file PATH]`. Dừng sạch (hết giờ, đủ N spec mới, file STOP, Ctrl+C) thì thoát mã 75; chạy
lại đúng lệnh cũ để tiếp tục. Đọc `results/tune/selected.json`
(script 04). Ma trận: chính, robustness, nhiễu, ablation MOMS, scalability (10 policy, quyết định
người dùng 2026-11-29). Mỗi run bọc bởi `run_once` (resumable), chạy song song tối đa
`sim.max_workers` tiến trình, tiến độ ghi vào `results/progress.log`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.config import apply_budget_scope, load_config  # noqa: E402
from wa.runner import setup_logging  # noqa: E402
from wa.sim.experiments import run_is_current, run_specs_ex, sched_matrix  # noqa: E402
from wa.stop import add_stop_args, note_stopped, stop_from_args  # noqa: E402

logger = logging.getLogger("sched")


def main() -> None:
    """Chạy các run scheduling còn thiếu."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    add_stop_args(ap)
    args = ap.parse_args()
    cfg = load_config()
    apply_budget_scope(cfg, args.budget)
    setup_logging(cfg["results_dir"] / "sched" / "sched.log")
    sel_path = cfg["results_dir"] / "tune" / "selected.json"
    if not sel_path.is_file():
        raise FileNotFoundError(f"Thiếu {sel_path}; chạy scripts/04_tune_moms.py trước")
    selected = json.loads(sel_path.read_text(encoding="utf-8"))
    specs = sched_matrix(args.budget, cfg, selected)
    stop = stop_from_args(args, cfg["results_dir"])
    n, stopped = run_specs_ex(specs, cfg, "sched", stop)
    if stopped:
        done = sum(run_is_current(s, cfg) for s in specs)
        note_stopped(cfg["results_dir"], "sched", done, len(specs), stop)
    logger.info("Xong stage 05: %d run mới / %d spec", n, len(specs))


if __name__ == "__main__":
    main()
