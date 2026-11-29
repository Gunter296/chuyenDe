"""Stream instance cho simulator replay dồn tải (Spec §6.1).

Lấy mọi instance của cả cụm có start_time trong split (cộng `warmup_bins` bin trước split),
sắp theo start_time. Cột cpu_avg, mem_avg chỉ dùng cho ground truth (§6.2) và Full Oracle;
policy khác không được đọc (chống leakage, xem `wa.sched.policies.InstanceView`).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wa.config import split_bounds

logger = logging.getLogger(__name__)

STREAM_COLS = ["start", "end", "censored", "task_type", "r_cpu", "r_mem", "cpu_avg", "mem_avg"]
_SRC_COLS = {
    "start_time": "start",
    "end_time": "end",
    "censored": "censored",
    "task_type": "task_type",
    "r_cpu": "r_cpu",
    "r_mem": "r_mem",
    "cpu_avg": "cpu_avg",
    "mem_avg": "mem_avg",
}


def load_stream(
    cfg: dict[str, Any], split: str, sample_p: float = 1.0, seed: int = 0
) -> pd.DataFrame:
    """Đọc stream instance của một split từ `instances_all.parquet` (Spec §6.1).

    Lấy instance có start ∈ [300·(k0 − warmup_bins), 300·k1) với (k0, k1) là khoảng bin của
    split (warm-up kẹp ở 0). Instance censored (end_time = 0, F8) có `end = trace_end_s`
    (chạy tới hết trace, §6.2). cpu_avg/mem_avg rỗng được điền 0 (chỉ ảnh hưởng ground truth)
    và ghi cảnh báo. Khi `sample_p < 1` giữ ngẫu nhiên round(p·n) instance (seed cố định),
    dùng cho chế độ lấy mẫu của §6.1 (người gọi tự dùng N' = round(pN)).

    Args:
        cfg: Cấu hình (`cache_dir, n_bins, bin_s, trace_end_s, sim.warmup_bins`).
        split: `fit`, `val`, `cal` hoặc `test`.
        sample_p: Tỉ lệ giữ lại, thuộc (0, 1].
        seed: Seed của phép lấy mẫu.

    Returns:
        DataFrame cột `STREAM_COLS`, index 0..J−1, sắp theo `start` (ổn định theo thứ tự file):
        `start, end` int64 (giây), `censored` bool, `task_type` int64, `r_cpu, r_mem` (%),
        `cpu_avg` (1/100 core), `mem_avg` (%) float64.

    Raises:
        ValueError: split lạ, sample_p ngoài (0, 1], hoặc có end < start.
        FileNotFoundError: Không thấy `instances_all.parquet`.
    """
    bounds = split_bounds(int(cfg["n_bins"]))
    if split not in bounds:
        raise ValueError(f"Split lạ: {split!r}; chọn từ {sorted(bounds)}")
    if not 0.0 < sample_p <= 1.0:
        raise ValueError(f"sample_p phải thuộc (0, 1], nhận {sample_p}")
    path = Path(cfg["cache_dir"]) / "instances_all.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy {path} (chạy scripts/01_build_cache.py trước)")
    bin_s = int(cfg["bin_s"])
    k0, k1 = bounds[split]
    lo = max(k0 - int(cfg["sim"]["warmup_bins"]), 0) * bin_s
    hi = k1 * bin_s

    df = pd.read_parquet(
        path,
        columns=list(_SRC_COLS),
        filters=[("start_time", ">=", lo), ("start_time", "<", hi)],
    )
    start = df["start_time"].to_numpy(np.int64)
    df = df[(start >= lo) & (start < hi)].rename(columns=_SRC_COLS)
    df = df.sort_values("start", kind="stable").reset_index(drop=True)

    censored = df["censored"].to_numpy(bool)
    end = np.where(censored, int(cfg["trace_end_s"]), df["end"].to_numpy(np.int64))
    if (end < df["start"].to_numpy(np.int64)).any():
        raise ValueError(f"{path}: có instance end < start trong split {split}")
    df["end"] = end
    for col in ("cpu_avg", "mem_avg"):
        n_nan = int(df[col].isna().sum())
        if n_nan:
            logger.warning("%s: %d instance thiếu %s, điền 0 cho ground truth", split, n_nan, col)
        df[col] = df[col].fillna(0.0)

    if sample_p < 1.0:
        n_keep = round(sample_p * len(df))
        keep = np.sort(np.random.default_rng(seed).choice(len(df), n_keep, replace=False))
        df = df.iloc[keep].reset_index(drop=True)
        logger.info("Lấy mẫu p = %.3f: giữ %d instance", sample_p, n_keep)

    out = pd.DataFrame(
        {
            "start": df["start"].to_numpy(np.int64),
            "end": df["end"].to_numpy(np.int64),
            "censored": df["censored"].to_numpy(bool),
            "task_type": df["task_type"].to_numpy(np.int64),
            "r_cpu": df["r_cpu"].to_numpy(np.float64),
            "r_mem": df["r_mem"].to_numpy(np.float64),
            "cpu_avg": df["cpu_avg"].to_numpy(np.float64),
            "mem_avg": df["mem_avg"].to_numpy(np.float64),
        }
    )
    logger.info("Stream %s: %d instance, start ∈ [%d, %d) s", split, len(out), lo, hi)
    return out
