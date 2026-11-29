"""Join instance–task, overlap theo bin và node InstAgg (Spec §4.1, §4.2, §6.2).

Đơn vị: thời gian tính bằng giây; `r_cpu` là % CPU của machine (plan_cpu/96, F5);
`r_mem` là % bộ nhớ đã chuẩn hoá (plan_mem, cùng thang 0–100).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from wa.config import get_config, split_bounds

logger = logging.getLogger(__name__)

_KEYS = ["job_name", "task_name"]


def join_tasks(
    inst: pd.DataFrame,
    task: pd.DataFrame,
    cpu_cores: int | None = None,
    fit_end_s: int | None = None,
) -> pd.DataFrame:
    """Gắn request của task vào từng instance (Spec §4.1, F1, F5, F8, F9).

    Join trái theo `(job_name, task_name)`. Request là **cho mỗi instance** (F9):
    `r_cpu = plan_cpu / cpu_cores` (%), `r_mem = plan_mem` (%). plan rỗng (hoặc instance
    không khớp task nào) được điền median theo `task_type`, tính **chỉ trên các instance có
    plan và start < fit_end_s** (chống leakage: r_cpu điền vào đi tiếp vào q_cpu, Γ và
    request scheduler thấy ở test); type không có mẫu nào trong fit thì dùng median chung của
    fit.

    Args:
        inst: batch_instance, cần cột `job_name, task_name, task_type, start_time, end_time`
            (giây). Các cột khác được giữ nguyên.
        task: batch_task, cần `job_name, task_name, plan_cpu, plan_mem` (plan_cpu theo
            1/100 core); `instance_num` nếu có cũng được giữ. Trùng khoá thì giữ dòng đầu.
        cpu_cores: Số core mỗi machine; None lấy `cpu_cores` từ config (96).
        fit_end_s: Ranh giới fit (giây) cho median điền; None lấy
            `split_bounds(n_bins)["fit"][1] * bin_s` từ config (483600).

    Returns:
        DataFrame cùng thứ tự dòng với `inst` (index 0..n-1), thêm `plan_cpu, plan_mem,
        r_cpu, r_mem, censored` (bool, `end_time == 0`) và `duration` (giây, float; NaN nếu
        censored, 0 nếu end = start).

    Raises:
        ValueError: Thiếu cột, có `end_time < start_time` với `end_time != 0`, hoặc không có
            plan nào trong fit để tính median.
    """
    need_i = {*_KEYS, "task_type", "start_time", "end_time"}
    need_t = {*_KEYS, "plan_cpu", "plan_mem"}
    if miss := need_i - set(inst.columns):
        raise ValueError(f"batch_instance thiếu cột: {sorted(miss)}")
    if miss := need_t - set(task.columns):
        raise ValueError(f"batch_task thiếu cột: {sorted(miss)}")
    if cpu_cores is None:
        cpu_cores = int(get_config()["cpu_cores"])
    if fit_end_s is None:
        cfg = get_config()
        fit_end_s = split_bounds(int(cfg["n_bins"]))["fit"][1] * int(cfg["bin_s"])

    start = inst["start_time"].to_numpy()
    end = inst["end_time"].to_numpy()
    bad = (end != 0) & (end < start)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} instance có end_time < start_time (end_time != 0), "
            f"ví dụ dòng {int(np.flatnonzero(bad)[0])}"
        )

    keep = [*_KEYS, "plan_cpu", "plan_mem"] + (["instance_num"] if "instance_num" in task else [])
    # Bỏ cột trùng tên ở inst (ngoài khoá) để merge không sinh hậu tố _x/_y.
    left = inst.drop(columns=[c for c in keep if c not in _KEYS and c in inst.columns])
    right = task[keep].drop_duplicates(subset=_KEYS, keep="first")
    out = left.merge(right, on=_KEYS, how="left", validate="many_to_one").reset_index(drop=True)

    in_fit = out["start_time"].to_numpy() < fit_end_s
    for col in ("plan_cpu", "plan_mem"):
        # Median chỉ từ instance của đoạn fit; plan thật sau fit vẫn giữ, chỉ không tham gia.
        ref = out.loc[in_fit, ["task_type", col]]
        med_type = out["task_type"].map(ref.groupby("task_type")[col].median())
        filled = out[col].fillna(med_type).fillna(ref[col].median())
        if filled.isna().any():
            raise ValueError(f"Không có giá trị {col} nào trong đoạn fit để điền median")
        n_fill = int(out[col].isna().sum())
        if n_fill:
            logger.info("Điền median theo task_type cho %d giá trị %s rỗng", n_fill, col)
        out[col] = filled.astype(np.float64)

    # F5: plan_cpu đo bằng 1/100 core -> % CPU của machine = plan_cpu / cpu_cores.
    out["r_cpu"] = out["plan_cpu"] / cpu_cores
    out["r_mem"] = out["plan_mem"]
    # F8: end_time = 0 là instance chưa kết thúc khi trace dừng (censored).
    out["censored"] = out["end_time"].to_numpy() == 0
    dur = (out["end_time"] - out["start_time"]).astype(np.float64)
    out["duration"] = dur.where(~out["censored"], np.nan)
    return out


def overlap_seconds(
    start: np.ndarray, end: np.ndarray, k: int, bin_s: int | None = None
) -> np.ndarray:
    """Số giây mỗi instance chạy trong bin k (Spec §6.2, F6).

    Công thức: ov_{j,k} = |[s_j, e_j) ∩ [bin_s·k, bin_s·(k+1))| = max(0, min(e, bin_s(k+1))
    − max(s, bin_s·k)). Instance end = start cho 0; không bao giờ âm.

    Args:
        start: Thời điểm bắt đầu, shape (n,), giây.
        end: Thời điểm kết thúc, shape (n,), giây. Instance censored phải được người gọi
            thay bằng `trace_end_s` trước (end = 0 ở đây cho 0).
        k: Chỉ số bin.
        bin_s: Độ dài bin (giây); None lấy `bin_s` từ config (300).

    Returns:
        Mảng shape (n,), giây, trong [0, bin_s].
    """
    if bin_s is None:
        bin_s = int(get_config()["bin_s"])
    start = np.asarray(start)
    end = np.asarray(end)
    lo = np.maximum(start, k * bin_s)
    hi = np.minimum(end, (k + 1) * bin_s)
    return np.maximum(hi - lo, 0)


def build_instagg(
    inst200: pd.DataFrame, n_bins: int, trace_end_s: int, bin_s: int | None = None
) -> pd.DataFrame:
    """Dựng node InstAgg cho mọi bin (Spec §4.2, D7).

    Instance j thuộc InstAgg của (task, machine) ở bin k khi
    start_j < t_k^end và (start_j ≥ bin_s·k hoặc end_j > t_k^end), với t_k^end = bin_s·(k+1):
    bắt đầu trong bin k hoặc vẫn chạy ở cuối bin. Instance censored coi như chạy tới
    `trace_end_s` (Spec §6.2). Biết "còn chạy ở cuối bin" là quan sát tại thời điểm đó nên không
    phải leakage; không có feature nào lấy từ end_time hay cpu_avg/mem_avg.

    Args:
        inst200: Kết quả `join_tasks` (đã lọc các machine được chọn), cần `machine_id,
            job_name, task_name, task_type, start_time, end_time, r_cpu, r_mem`; `censored`
            nếu không có thì suy ra từ `end_time == 0`.
        n_bins: Số bin; bin ≥ n_bins bị bỏ.
        trace_end_s: Thời điểm hết trace (giây), dùng làm end của instance censored.
        bin_s: Độ dài bin (giây); None lấy từ config.

    Returns:
        DataFrame một dòng cho mỗi `(k, machine_id, job_name, task_name)`, sắp theo thứ tự đó,
        cột `k, machine_id, job_name, task_name, n_run` (số instance còn chạy ở cuối bin),
        `n_new` (số instance bắt đầu trong bin), `sum_r_cpu, sum_r_mem` (%, tổng request của
        các instance trong nhóm), `mean_elapsed` (giây, trung bình t_k^end − start),
        `task_type`.
    """
    if bin_s is None:
        bin_s = int(get_config()["bin_s"])
    cols = ["k", *["machine_id", *_KEYS], "n_run", "n_new", "sum_r_cpu", "sum_r_mem"]
    cols += ["mean_elapsed", "task_type"]
    start = inst200["start_time"].to_numpy(np.int64)
    censored = (
        inst200["censored"].to_numpy(bool)
        if "censored" in inst200
        else inst200["end_time"].to_numpy() == 0
    )
    end_eff = np.where(censored, trace_end_s, inst200["end_time"].to_numpy(np.int64))

    # Bin đầu là bin chứa start; các bin sau chỉ khi còn chạy ở cuối bin:
    # end > bin_s(k+1)  <=>  k <= ceil(end/bin_s) − 2.
    k0 = start // bin_s
    k_last = np.maximum(k0, -(-end_eff // bin_s) - 2)
    k_last = np.minimum(k_last, n_bins - 1)
    valid = (start >= 0) & (k0 < n_bins)
    counts = np.where(valid, k_last - k0 + 1, 0)
    total = int(counts.sum())
    logger.info("InstAgg: %d instance -> %d cặp (instance, bin)", len(start), total)
    if total == 0:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in cols})

    # Mã hoá nhóm (machine, job, task) thành số nguyên trước khi bung theo bin để không lặp chuỗi.
    gkey = ["machine_id", *_KEYS]
    gcode = inst200.groupby(gkey, sort=True, dropna=False).ngroup().to_numpy(np.int64)
    idx = np.repeat(np.arange(len(start)), counts)
    offs = np.repeat(np.cumsum(counts) - counts, counts)
    k = k0[idx] + (np.arange(total) - offs)
    t_end = (k + 1) * bin_s
    long = pd.DataFrame(
        {
            "k": k,
            "g": gcode[idx],
            "n_run": (end_eff[idx] > t_end).astype(np.int64),
            "n_new": (k == k0[idx]).astype(np.int64),
            "sum_r_cpu": inst200["r_cpu"].to_numpy(np.float64)[idx],
            "sum_r_mem": inst200["r_mem"].to_numpy(np.float64)[idx],
            "mean_elapsed": (t_end - start[idx]).astype(np.float64),
        }
    )
    agg = (
        long.groupby(["k", "g"], sort=True)
        .agg(
            n_run=("n_run", "sum"),
            n_new=("n_new", "sum"),
            sum_r_cpu=("sum_r_cpu", "sum"),
            sum_r_mem=("sum_r_mem", "sum"),
            mean_elapsed=("mean_elapsed", "mean"),
        )
        .reset_index()
    )
    groups = inst200.assign(g=gcode).drop_duplicates("g").set_index("g")[[*gkey, "task_type"]]
    agg = agg.join(groups, on="g").drop(columns="g")
    return agg[cols].reset_index(drop=True)
