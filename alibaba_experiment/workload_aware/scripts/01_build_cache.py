"""Dựng cache machine/container: chọn machine, gộp bin, ghi parquet (Spec §3.1, §4.1).

Chạy: `python scripts/01_build_cache.py`. Phần instance/workload thuộc task khác.
Pass 1: coverage -> chọn machine; pass 2: gộp bin trên chỉ các machine đã chọn.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.config import load_config  # noqa: E402
from wa.data.loaders import iter_csv  # noqa: E402
from wa.data.preprocess import (  # noqa: E402
    bin_container_usage,
    bin_machine_usage,
    container_assignment,
    coverage_by_machine,
    machines_with_container_usage,
    select_machines,
)
from wa.data.schema import SCHEMAS  # noqa: E402
from wa.runner import setup_logging  # noqa: E402

logger = logging.getLogger("build_cache")
_GB = 1024**3  # byte -> GB


def _stage(name: str, t0: float) -> None:
    """Log thời gian đã trôi và RAM của process (GB)."""
    rss = psutil.Process().memory_info().rss / _GB
    logger.info("%s xong: %.1f s, RAM %.2f GB", name, time.time() - t0, rss)


def _read_filtered(
    name: str, data_dir: Path, machines: set[str] | None, chunksize: int
) -> pd.DataFrame:
    """Đọc cả file theo chunk nhưng chỉ giữ dòng thuộc `machines`."""
    parts = list(iter_csv(name, data_dir, machines=machines, chunksize=chunksize))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=SCHEMAS[name])


def main() -> None:
    """Chạy pass 1 (coverage, chọn machine) và pass 2 (bin + parquet)."""
    cfg = load_config()
    cache: Path = cfg["cache_dir"]
    cache.mkdir(parents=True, exist_ok=True)
    setup_logging(cache / "build_cache.log")
    data_dir: Path = cfg["data_dir"]
    n_bins, chunk = cfg["n_bins"], cfg["io"]["chunksize"]
    t0 = time.time()

    cov = coverage_by_machine(data_dir, n_bins)
    _stage("Pass 1 coverage", t0)
    machines = select_machines(
        cov,
        machines_with_container_usage(data_dir),
        n=cfg["n_machines"],
        seed=cfg["machine_seed"],
        min_cov=cfg["min_coverage"],
    )
    (cache / "machines.json").write_text(json.dumps(machines), encoding="utf-8")
    sel = set(machines)
    logger.info("Chọn %d machine", len(machines))
    _stage("Chọn machine", t0)

    mu = _read_filtered("machine_usage_bigger", data_dir, sel, chunk)
    bin_machine_usage(mu, n_bins).reset_index().to_parquet(cache / "machine_bins.parquet")
    del mu
    _stage("Pass 2 machine_usage", t0)

    cu = _read_filtered("container_usage", data_dir, sel, chunk)
    bin_container_usage(cu, n_bins).reset_index().to_parquet(cache / "container_bins.parquet")
    del cu
    _stage("Pass 2 container_usage", t0)

    # Không lọc meta theo machine trước: phải thấy cả bản ghi chuyển sang machine ngoài tập.
    meta = _read_filtered("container_meta", data_dir, None, chunk)
    container_assignment(meta, n_bins, sel).to_parquet(cache / "container_assign.parquet")
    _stage("Pass 2 container_meta", t0)


if __name__ == "__main__":
    main()
