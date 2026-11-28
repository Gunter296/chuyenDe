"""Chọn machine, gộp usage theo bin 300 s, mask và gán container (Spec §3.1, §4.1)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from wa.config import load_config
from wa.data.loaders import iter_csv

logger = logging.getLogger(__name__)

MACHINE_COLS = {
    "cpu_util_percent": "cpu",
    "mem_util_percent": "mem",
    "net_in": "net_in",
    "net_out": "net_out",
    "disk_io_percent": "disk_io",
}


def _bin_s() -> int:
    """Độ dài bin (giây) từ cấu hình (Spec §3.2)."""
    return int(load_config()["bin_s"])


def coverage_by_machine(data_dir: Path, n_bins: int) -> pd.Series:
    """Tỉ lệ bin có >= 1 mẫu machine_usage của mỗi machine (Spec §3.1 (a)).

    Đọc theo chunk (file 95 triệu dòng), chỉ giữ một mảng bool `(n_bins,)` mỗi machine.

    Args:
        data_dir: Thư mục chứa `machine_usage_bigger.csv`.
        n_bins: Tổng số bin; mẫu có bin ngoài `[0, n_bins)` bị bỏ.

    Returns:
        Series `float` trong [0, 1], index `machine_id` (đã sort), tên `coverage`.
    """
    bin_s = _bin_s()
    seen: dict[str, np.ndarray] = {}
    for chunk in iter_csv("machine_usage_bigger", data_dir, usecols=["machine_id", "time_stamp"]):
        chunk = chunk.dropna(subset=["machine_id", "time_stamp"])
        chunk["k"] = (chunk["time_stamp"] // bin_s).astype(np.int64)
        chunk = chunk[(chunk["k"] >= 0) & (chunk["k"] < n_bins)]
        uniq = chunk[["machine_id", "k"]].drop_duplicates()
        for mid, ks in uniq.groupby("machine_id")["k"]:
            seen.setdefault(mid, np.zeros(n_bins, dtype=bool))[ks.to_numpy()] = True
    cov = pd.Series({m: a.mean() for m, a in seen.items()}, name="coverage", dtype=float)
    logger.info("Coverage: %d machine", len(cov))
    return cov.sort_index()


def machines_with_container_usage(data_dir: Path) -> set[str]:
    """Tập machine có >= 1 dòng container_usage (Spec §3.1 (b)).

    Args:
        data_dir: Thư mục chứa `container_usage.csv`.

    Returns:
        Tập `machine_id`.
    """
    out: set[str] = set()
    for chunk in iter_csv("container_usage", data_dir, usecols=["machine_id"]):
        out.update(chunk["machine_id"].dropna().unique().tolist())
    return out


def select_machines(
    coverage: pd.Series, eligible: set[str], n: int, seed: int, min_cov: float
) -> list[str]:
    """Chọn ngẫu nhiên n machine thoả coverage >= min_cov và thuộc `eligible` (Spec §3.1).

    Ứng viên được sort trước khi bốc mẫu nên kết quả chỉ phụ thuộc `seed`, không phụ thuộc
    thứ tự của `coverage`.

    Args:
        coverage: Series `machine_id -> tỉ lệ bin phủ`.
        eligible: Machine có container usage.
        n: Số machine cần chọn.
        seed: Seed cho RNG.
        min_cov: Ngưỡng coverage tối thiểu (0..1).

    Returns:
        Danh sách `machine_id` đã sort (thứ tự cố định mọi bước).

    Raises:
        ValueError: Số ứng viên ít hơn `n`.
    """
    cand = sorted(m for m, c in coverage.items() if c >= min_cov and m in eligible)
    if len(cand) < n:
        raise ValueError(f"Chỉ có {len(cand)} machine đạt điều kiện, cần {n} machine")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(cand), size=n, replace=False)
    return sorted(cand[i] for i in pick)


def _full_grid(ids: np.ndarray, k: np.ndarray, vals: np.ndarray, n_ids: int, n_bins: int):
    """Dựng lưới `(n_ids, n_bins, C)` với NaN ở ô không có mẫu và mảng bool `observed`."""
    grid = np.full((n_ids, n_bins, vals.shape[1]), np.nan)
    grid[ids, k] = vals
    obs = np.zeros((n_ids, n_bins), dtype=bool)
    obs[ids, k] = True
    return grid, obs


def _last_observed(obs: np.ndarray) -> np.ndarray:
    """Chỉ số bin có mẫu gần nhất tính đến (và gồm) mỗi bin; -1 nếu chưa có. Shape `(M, K)`."""
    idx = np.arange(obs.shape[1])
    return np.maximum.accumulate(np.where(obs, idx, -1), axis=1)


def bin_machine_usage(df: pd.DataFrame, n_bins: int, ffill_max: int | None = None) -> pd.DataFrame:
    """Gộp machine_usage theo bin: trung bình, forward-fill khoảng thiếu ngắn (Spec §4.1).

    Bin `k = time_stamp // 300 s`. Bin không có mẫu: nếu đoạn thiếu liên tiếp chứa bin đó dài
    <= `ffill_max` và đã có mẫu trước đó thì forward-fill (mask = 1); ngược lại giá trị 0,
    mask = 0 (cả đoạn, kể cả đoạn đầu chưa có mẫu để fill). Không backfill.

    Args:
        df: Cột `machine_id, time_stamp (giây), cpu_util_percent, mem_util_percent, net_in,
            net_out, disk_io_percent`.
        n_bins: Tổng số bin; mẫu ngoài `[0, n_bins)` bị bỏ.
        ffill_max: Số bin thiếu liên tiếp tối đa được fill; None là lấy `ffill_max_bins`
            trong cấu hình (2).

    Returns:
        DataFrame index `(machine_id, k)` đủ `n_bins` bin cho mỗi machine có trong `df`;
        cột `cpu, mem, net_in, net_out, disk_io` (%, hoặc đơn vị gốc) và `mask` (int8).
    """
    if ffill_max is None:
        ffill_max = int(load_config()["ffill_max_bins"])
    src = list(MACHINE_COLS)
    d = df[["machine_id", "time_stamp", *src]].copy()
    d["k"] = (d["time_stamp"] // _bin_s()).astype(np.int64)
    d = d[(d["k"] >= 0) & (d["k"] < n_bins)]
    mean = d.groupby(["machine_id", "k"])[src].mean()
    machines = np.sort(df["machine_id"].dropna().unique())
    mid = pd.Index(machines).get_indexer(mean.index.get_level_values(0))
    k = mean.index.get_level_values(1).to_numpy()
    grid, obs = _full_grid(mid, k, mean.to_numpy(), len(machines), n_bins)
    grid = np.nan_to_num(grid, nan=0.0)  # cột riêng lẻ NaN trong bin có mẫu: coi là 0

    last = _last_observed(obs)
    idx = np.arange(n_bins)
    nxt = np.minimum.accumulate(np.where(obs, idx, n_bins)[:, ::-1], axis=1)[:, ::-1]
    run_len = nxt - last - 1  # độ dài đoạn thiếu chứa bin đó (chỉ có nghĩa với bin thiếu)
    filled = ~obs & (last >= 0) & (run_len <= ffill_max)
    mask = obs | filled
    src_idx = np.where(mask, last, 0)
    vals = np.take_along_axis(grid, src_idx[:, :, None], axis=1)
    vals = np.where(mask[:, :, None], vals, 0.0)
    out = pd.DataFrame(
        vals.reshape(-1, len(src)),
        index=pd.MultiIndex.from_product([machines, idx], names=["machine_id", "k"]),
        columns=list(MACHINE_COLS.values()),
    )
    out["mask"] = mask.reshape(-1).astype(np.int8)
    return out


def bin_container_usage(df: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    """Gộp container_usage theo bin, chỉ forward-fill, kèm staleness (Spec §4.1, F7).

    Bỏ dòng có `container_id` rỗng/NaN. Bin chưa có mẫu thật nào trước đó: cpu = mem = 0,
    staleness = 0, mask = 0 (không backfill). Sau mẫu thật gần nhất: giữ giá trị cũ,
    mask = 1, staleness = số bin kể từ mẫu thật đó (0 tại bin có mẫu thật).

    Args:
        df: Cột `container_id, time_stamp (giây), cpu_util_percent, mem_util_percent`.
        n_bins: Tổng số bin.

    Returns:
        DataFrame index `(container_id, k)` đủ `n_bins` bin mỗi container; cột `cpu, mem` (%),
        `staleness` (bin, float), `mask` (int8).
    """
    d = df[["container_id", "time_stamp", "cpu_util_percent", "mem_util_percent"]].copy()
    d = d[d["container_id"].notna() & (d["container_id"].astype(str).str.strip() != "")]
    d["k"] = (d["time_stamp"] // _bin_s()).astype(np.int64)
    d = d[(d["k"] >= 0) & (d["k"] < n_bins)]
    mean = d.groupby(["container_id", "k"])[["cpu_util_percent", "mem_util_percent"]].mean()
    cids = np.sort(d["container_id"].unique())
    cid = pd.Index(cids).get_indexer(mean.index.get_level_values(0))
    k = mean.index.get_level_values(1).to_numpy()
    grid, obs = _full_grid(cid, k, mean.to_numpy(), len(cids), n_bins)
    grid = np.nan_to_num(grid, nan=0.0)

    last = _last_observed(obs)
    mask = last >= 0
    vals = np.take_along_axis(grid, np.where(mask, last, 0)[:, :, None], axis=1)
    vals = np.where(mask[:, :, None], vals, 0.0)
    # staleness = k - (bin của mẫu thật gần nhất); 0 nếu chưa có mẫu
    stale = np.where(mask, np.arange(n_bins)[None, :] - last, 0)
    out = pd.DataFrame(
        {
            "cpu": vals[:, :, 0].reshape(-1),
            "mem": vals[:, :, 1].reshape(-1),
            "staleness": stale.reshape(-1).astype(np.float64),
            "mask": mask.reshape(-1).astype(np.int8),
        },
        index=pd.MultiIndex.from_product([cids, np.arange(n_bins)], names=["container_id", "k"]),
    )
    return out


def container_assignment(
    meta: pd.DataFrame, n_bins: int, machines: set[str] | None = None
) -> pd.DataFrame:
    """Gán container -> machine theo bản ghi mới nhất có time_stamp <= đầu bin (Spec §4.1).

    Bản ghi i của một container có hiệu lực trên các bin k thoả
    `ts_i <= 300*k < ts_{i+1}`, tức `k_from = ceil(ts_i/300)`, `k_to = ceil(ts_{i+1}/300)`
    (bản ghi cuối: `k_to = n_bins`). Khoảng rỗng (hai bản ghi cùng bin) bị bỏ; container
    không có bản ghi thì không có cạnh. Dòng `container_id` rỗng bị bỏ.

    Args:
        meta: Cột theo schema `container_meta` (time_stamp tính bằng giây).
        n_bins: Tổng số bin.
        machines: Nếu có, chỉ giữ các dòng gán vào machine này. Lọc làm SAU khi dựng khoảng
            hiệu lực trên meta đầy đủ, để container đã chuyển sang machine ngoài tập không
            bị gán nhầm vào machine được chọn.

    Returns:
        DataFrame cột `container_id, machine_id, k_from, k_to (half-open, bin), app_du,
        cpu_request (1/100 core), mem_size`.
    """
    bin_s = _bin_s()
    cols = ["container_id", "machine_id", "time_stamp", "app_du", "cpu_request", "mem_size"]
    m = meta[cols].copy()
    m = m[m["container_id"].notna() & (m["container_id"].astype(str).str.strip() != "")]
    m = m.sort_values(["container_id", "time_stamp"], kind="stable").reset_index(drop=True)
    start = -(-m["time_stamp"].to_numpy(dtype=np.int64) // bin_s)  # ceil chia nguyên
    same_next = (m["container_id"] == m["container_id"].shift(-1)).to_numpy()
    nxt = np.roll(start, -1)
    m["k_from"] = np.maximum(start, 0)
    m["k_to"] = np.where(same_next, nxt, n_bins)
    m["k_to"] = np.minimum(m["k_to"], n_bins)
    m = m[m["k_from"] < m["k_to"]]
    if machines is not None:
        m = m[m["machine_id"].isin(machines)]
    return m[
        ["container_id", "machine_id", "k_from", "k_to", "app_du", "cpu_request", "mem_size"]
    ].reset_index(drop=True)


def subcluster_pool(mask: np.ndarray, k_from: int, k_to: int) -> np.ndarray:
    """Machine đủ điều kiện vào sub-cluster: mask = 1 trên toàn bộ `[k_from, k_to)`.

    Args:
        mask: Mask `(M, K)` của các machine (0/1 hoặc bool).
        k_from: Bin đầu (gồm).
        k_to: Bin cuối (không gồm).

    Returns:
        Mảng bool `(M,)`.

    Raises:
        ValueError: Khoảng `[k_from, k_to)` rỗng hoặc ngoài `[0, K]`.
    """
    mask = np.asarray(mask)
    if not 0 <= k_from < k_to <= mask.shape[1]:
        raise ValueError(f"Khoảng bin không hợp lệ: [{k_from}, {k_to}) với K={mask.shape[1]}")
    return mask[:, k_from:k_to].astype(bool).all(axis=1)
