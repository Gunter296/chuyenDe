"""Stage 04: tune trọng số MOMS (w, tau_OR) trên cal cho từng nguồn dự báo (Spec §5.3 D15, §12.1).

Chạy: `python scripts/04_tune_moms.py [--budget B|A|smoke] [--time-limit GIÂY] [--max-runs N]
[--stop-file PATH]`. Dừng sạch (hết giờ, đủ N spec mới, file STOP, Ctrl+C) thì không chọn trọng số
và thoát mã 75; chạy lại đúng lệnh cũ để tiếp tục. Ma trận sinh từ `configs/default.yaml`
(budget B: 15 tổ hợp x 3 tau x seed {0, 1} x 5 nguồn = 450 run MOMS, thêm LL trên cal). Mỗi run bọc
bởi `run_once` (resumable); chạy song song tối đa `sim.max_workers` tiến trình. Ghi
`results/tune/selected.json` và `pareto.csv`. Chỉ dùng cal, không chạm test. Cần cache (script
01-02) và dự báo (script 03).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.config import apply_budget_scope, load_config  # noqa: E402
from wa.runner import setup_logging  # noqa: E402
from wa.sim.experiments import (  # noqa: E402
    collect_tune,
    run_is_current,
    run_specs_ex,
    select_weights,
    tune_matrix,
    write_tune_outputs,
)
from wa.stop import add_stop_args, note_stopped, stop_from_args  # noqa: E402

logger = logging.getLogger("tune")


def main() -> None:
    """Chạy các run tune còn thiếu rồi chọn trọng số."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    add_stop_args(ap)
    args = ap.parse_args()
    cfg = load_config()
    apply_budget_scope(cfg, args.budget)
    setup_logging(cfg["results_dir"] / "tune" / "tune.log")
    specs = tune_matrix(args.budget, cfg)
    stop = stop_from_args(args, cfg["results_dir"])
    _, stopped = run_specs_ex(specs, cfg, "tune", stop)
    if stopped:
        done = sum(run_is_current(s, cfg) for s in specs)
        note_stopped(cfg["results_dir"], "tune", done, len(specs), stop)
    df = collect_tune(specs, cfg)
    selected = select_weights(df, args.budget)
    out = write_tune_outputs(df, selected, cfg)
    logger.info("Đã ghi %s", out)


if __name__ == "__main__":
    main()
