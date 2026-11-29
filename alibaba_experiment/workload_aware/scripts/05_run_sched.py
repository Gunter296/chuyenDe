"""Stage 05: thí nghiệm scheduling trên test (Spec §6.5, §12.1).

Chạy: `python scripts/05_run_sched.py [--budget B|A|smoke]`. Đọc `results/tune/selected.json`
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

from wa.config import load_config, scope_results_to_budget  # noqa: E402
from wa.runner import setup_logging  # noqa: E402
from wa.sim.experiments import run_specs, sched_matrix  # noqa: E402

logger = logging.getLogger("sched")


def main() -> None:
    """Chạy các run scheduling còn thiếu."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    args = ap.parse_args()
    cfg = load_config()
    scope_results_to_budget(cfg, args.budget)
    setup_logging(cfg["results_dir"] / "sched" / "sched.log")
    sel_path = cfg["results_dir"] / "tune" / "selected.json"
    if not sel_path.is_file():
        raise FileNotFoundError(f"Thiếu {sel_path}; chạy scripts/04_tune_moms.py trước")
    selected = json.loads(sel_path.read_text(encoding="utf-8"))
    specs = sched_matrix(args.budget, cfg, selected)
    n = run_specs(specs, cfg, "sched")
    logger.info("Xong stage 05: %d run mới / %d spec", n, len(specs))


if __name__ == "__main__":
    main()
