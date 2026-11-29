"""Stage 06: sinh report HTML tự chứa (Spec §7.1).

Chạy: `python scripts/06_report.py [--budget B|A|smoke]`. Đọc `results/` (đã scope theo budget) và
`alibaba_experiment/results/pattern_summary.csv` (chỉ đọc); ghi `results/report/` gồm
`report.html`, `tables/*.csv`, `summary.md`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.config import WA_ROOT, apply_budget_scope, load_config  # noqa: E402
from wa.report.build_html import build_report  # noqa: E402
from wa.runner import setup_logging  # noqa: E402

logger = logging.getLogger("report")
BASELINE = WA_ROOT.parent / "results" / "pattern_summary.csv"  # baseline gốc, chỉ đọc


def main() -> None:
    """Sinh report cho budget được chọn."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    args = ap.parse_args()
    cfg = load_config()
    apply_budget_scope(cfg, args.budget)
    res = Path(cfg["results_dir"])
    setup_logging(res / "report" / "report.log")
    path = build_report(res, BASELINE, res / "report", cache_dir=cfg["cache_dir"])
    logger.info("Xong stage 06: %s", path)


if __name__ == "__main__":
    main()
