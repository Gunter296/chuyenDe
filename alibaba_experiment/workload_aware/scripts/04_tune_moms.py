"""Stage 04: tune trọng số MOMS (w, tau_OR) trên cal cho từng nguồn dự báo (Spec §5.3 D15, §12.1).

Chạy: `python scripts/04_tune_moms.py [--budget B|A|smoke]`. Ma trận sinh từ `configs/default.yaml`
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

from wa.config import load_config, scope_results_to_budget  # noqa: E402
from wa.runner import setup_logging  # noqa: E402
from wa.sim.experiments import (  # noqa: E402
    collect_tune,
    run_specs,
    select_weights,
    tune_matrix,
    write_tune_outputs,
)

logger = logging.getLogger("tune")


def main() -> None:
    """Chạy các run tune còn thiếu rồi chọn trọng số."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    args = ap.parse_args()
    cfg = load_config()
    scope_results_to_budget(cfg, args.budget)
    setup_logging(cfg["results_dir"] / "tune" / "tune.log")
    specs = tune_matrix(args.budget, cfg)
    run_specs(specs, cfg, "tune")
    df = collect_tune(specs, cfg)
    selected = select_weights(df, args.budget)
    out = write_tune_outputs(df, selected, cfg)
    logger.info("Đã ghi %s", out)


if __name__ == "__main__":
    main()
