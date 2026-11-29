"""Fit scaler node rồi precompute snapshot G_k cho 4 edge_set (Spec §3.3, §4.2).

Chạy: `python scripts/02_precompute_snapshots.py [--budget B|A|smoke] [--edge-sets ...]`.
Scaler chỉ fit trên bin < fit_end và lưu vào `cache/scalers.json` (mục `node`).
Snapshot ghi vào `cache/snapshots/{edge_set}/G_{k:04d}.pt`; file đã có được bỏ qua.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.config import apply_budget_scope, load_config, split_bounds, stage_dir  # noqa: E402
from wa.graph.snapshot import (  # noqa: E402
    EDGE_SETS,
    CacheStore,
    fit_scalers,
    precompute,
    save_scalers,
)
from wa.runner import mark_stage_done, setup_logging  # noqa: E402

logger = logging.getLogger("precompute_snapshots")


def main() -> None:
    """Nạp cache, fit scaler trên đoạn fit, dựng snapshot cho từng edge_set."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edge-sets", nargs="+", default=list(EDGE_SETS), choices=list(EDGE_SETS))
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    args = ap.parse_args()
    cfg = load_config()
    apply_budget_scope(cfg, args.budget)
    cache: Path = cfg["cache_dir"]
    setup_logging(cache / "precompute_snapshots.log")
    t0 = time.time()

    store = CacheStore(cache)
    n_bins = cfg["n_bins"]
    if store.n_bins != n_bins:
        raise ValueError(f"Cache có {store.n_bins} bin, cấu hình kỳ vọng {n_bins}")
    fit_end = split_bounds(n_bins)["fit"][1]
    scalers = fit_scalers(store, fit_end)
    save_scalers(cache / "scalers.json", scalers)
    logger.info("Fit scaler trên bin < %d xong (%.1f s)", fit_end, time.time() - t0)
    for es in args.edge_sets:
        precompute(store, es, cache / "snapshots" / es, range(n_bins), scalers)
        logger.info("%s xong (%.1f s)", es, time.time() - t0)
    if set(args.edge_sets) == set(EDGE_SETS):  # marker chỉ khi đủ 4 edge_set
        mark_stage_done(stage_dir(cfg, "02"))


if __name__ == "__main__":
    main()
