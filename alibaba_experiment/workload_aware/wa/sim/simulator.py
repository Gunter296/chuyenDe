"""Simulator trace-driven: replay dồn tải lên N máy, hàng đợi FIFO và ground truth (Spec §6).

Vòng lặp mỗi bin k (Spec §6.3):
  1. Xử lý completion có thời điểm ≤ 300k.
  2. Mở bin (tính lại I theo luật 1), thử lại hàng đợi theo FIFO tại t = 300k; instance có
     k − k_arrival > queue_max_bins bị reject trước khi thử (D8).
  3. Duyệt arrival và completion trong [300k, 300(k+1)) theo thời gian; completion đứng trước
     arrival khi trùng t.
Ground truth U (§6.2) được cộng dồn cho mọi bin sau khi chạy xong (tương đương cộng từng bin).

Chống leakage: policy chỉ nhận `InstanceView`; cpu_avg, mem_avg, end chỉ dùng cho ground truth,
thứ tự completion (scheduler được biết instance nào kết thúc khi việc đó xảy ra, §5.1) và
`OracleLoad` của Full Oracle.
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numba import njit

from wa.sched.policies import InstanceView, Policy, SimContext
from wa.sched.state import MEM_CAP, ClusterState, OracleLoad
from wa.sim.stream import STREAM_COLS

logger = logging.getLogger(__name__)

DECISION_COLS = ["j", "k", "m", "or_"]
_NS_PER_US = 1e3  # đổi ns → µs


@dataclass
class SimResult:
    """Kết quả một run simulator (Spec §6.2, §6.4).

    Attributes:
        U_cpu: float64[N, K], U^cpu_{m,k} = B^cpu + Σ cpu_avg/96 · ov/300 (%), K như B_true.
            Bin ngoài `k_range` chỉ chứa tải của instance đã đặt trong `k_range`.
        U_mem: float64[N, K], U^mem_{m,k} = B^mem + Σ mem_avg · ov/300 (%).
        m: int64[J], máy (cục bộ 0..N−1) của instance; −1 nếu không được đặt.
        start_eff: float64[J], s_j + d_j (giây); NaN nếu không được đặt.
        end_eff: float64[J], e_j + d_j (giây); NaN nếu không được đặt.
        waited_bins: int64[J], số bin chờ: bin của lần thử cuối − bin đến (rejected:
            queue_max_bins).
        rejected: bool[J], bị reject sau queue_max_bins bin.
        k_arrival: int64[J], bin đến ⌊s_j / 300⌋.
        queued_at_end: bool[J], còn trong hàng đợi khi hết `k_range` (không đặt, không reject).
        decisions: DataFrame `j, k, m, or_` của mỗi lần đặt (rỗng nếu không ghi); `or_` là OR
            của máy được chọn (NaN với policy không có OR).
        latency_us: float64[n_call], thời gian mỗi lần gọi `policy.choose` (µs), gồm cả lần
            thất bại; không gồm inference của model.
        latency_k: int64[n_call], bin của từng lần gọi (cùng thứ tự `latency_us`); cho phép
            metric chỉ lấy latency trong đoạn đo, loại warm-up (Spec §6.1, §12.1).
        k_range: Khoảng bin đã chạy (half-open).
    """

    U_cpu: np.ndarray  # noqa: N815 - ký hiệu U của spec
    U_mem: np.ndarray  # noqa: N815 - ký hiệu U của spec
    m: np.ndarray
    start_eff: np.ndarray
    end_eff: np.ndarray
    waited_bins: np.ndarray
    rejected: np.ndarray
    k_arrival: np.ndarray
    queued_at_end: np.ndarray
    decisions: pd.DataFrame
    latency_us: np.ndarray
    k_range: tuple[int, int]
    latency_k: np.ndarray | None = None


# ------------------------------------------------------------------------------ ground truth


@njit(cache=True)
def accumulate_overlap(
    m: np.ndarray,
    s_eff: np.ndarray,
    e_eff: np.ndarray,
    val: np.ndarray,
    n_machines: int,
    n_bins: int,
    bin_s: float,
) -> np.ndarray:
    """Cộng dồn val_j · ov_{j,k} / 300 theo (máy, bin) (Spec §6.2).

    Công thức: out[m, k] = Σ_{j: m(j) = m} val_j · |[s_j + d_j, e_j + d_j) ∩ [300k, 300(k+1))|
    / 300. Instance có m < 0 (không được đặt) hoặc e ≤ s (duration 0) không tạo tải; bin
    ≥ n_bins bị cắt.

    Args:
        m: int64[J], máy của instance (−1 nếu không đặt).
        s_eff: float64[J], start hiệu lực (giây).
        e_eff: float64[J], end hiệu lực (giây).
        val: float64[J], cpu_avg/96 (% CPU) hoặc mem_avg (% MEM).
        n_machines: N.
        n_bins: K.
        bin_s: Độ dài bin (giây).

    Returns:
        float64[N, K], ≥ 0.
    """
    out = np.zeros((n_machines, n_bins))
    for i in range(m.shape[0]):
        mi = m[i]
        s = s_eff[i]
        e = e_eff[i]
        if mi < 0 or not e > s:
            continue
        k0 = max(int(math.floor(s / bin_s)), 0)
        k1 = min(int(math.ceil(e / bin_s)), n_bins)
        for k in range(k0, k1):
            lo = max(s, k * bin_s)
            hi = min(e, (k + 1) * bin_s)
            if hi > lo:
                out[mi, k] += val[i] * (hi - lo) / bin_s
    return out


def accumulate_overlap_ref(
    m: np.ndarray,
    s_eff: np.ndarray,
    e_eff: np.ndarray,
    val: np.ndarray,
    n_machines: int,
    n_bins: int,
    bin_s: float,
) -> np.ndarray:
    """Bản numpy tham chiếu của `accumulate_overlap` (vector hoá theo bin)."""
    out = np.zeros((n_machines, n_bins))
    ok = m >= 0
    for k in range(n_bins):
        ov = np.maximum(np.minimum(e_eff, (k + 1) * bin_s) - np.maximum(s_eff, k * bin_s), 0.0)
        out[:, k] = np.bincount(m[ok], (val * ov / bin_s)[ok], minlength=n_machines)
    return out


# ------------------------------------------------------------------------------ vòng lặp


def _validate(stream: pd.DataFrame, ctx: SimContext, k_range: tuple[int, int]) -> None:
    """Kiểm tra đầu vào của `simulate`; raise ValueError với thông báo rõ."""
    if miss := set(STREAM_COLS) - set(stream.columns):
        raise ValueError(f"Stream thiếu cột: {sorted(miss)}")
    n, n_k = ctx.B_true_cpu.shape
    for name in ("B_true_mem", "container_mem_req"):
        if getattr(ctx, name).shape != (n, n_k):
            raise ValueError(f"ctx.{name} phải có shape {(n, n_k)}")
    k0, k1 = k_range
    if not 0 <= k0 < k1 <= n_k:
        raise ValueError(f"k_range {k_range} không hợp lệ với K = {n_k}")
    start = stream["start"].to_numpy(np.float64)
    end = stream["end"].to_numpy(np.float64)
    if not (np.isfinite(start).all() and np.isfinite(end).all()):
        raise ValueError("start/end của stream phải hữu hạn")
    if (end < start).any():
        raise ValueError("Stream có end < start (censored phải có end = trace_end_s)")
    if (np.diff(start) < 0).any():
        raise ValueError("Stream phải được sắp theo start")


def simulate(
    policy: Policy,
    stream: pd.DataFrame,
    ctx: SimContext,
    k_range: tuple[int, int],
    record_decisions: bool,
) -> SimResult:
    """Chạy simulator trên các bin `k_range` (Spec §6.3).

    Args:
        policy: Policy chọn máy (`wa.sched.policies`).
        stream: Kết quả `load_stream` (cột `STREAM_COLS`, sắp theo start). Chỉ instance có
            start ∈ [300·k0, 300·k1) được xử lý; các dòng khác giữ m = −1.
        ctx: Ngữ cảnh; `ctx.oracle` được simulator gán (bản sao ctx) chỉ khi policy có
            `uses_oracle = True`, ngược lại luôn là None.
        k_range: (k0, k1) half-open, gồm cả warm-up (metric do người gọi cắt).
        record_decisions: Ghi `decisions` (cho calibration OR, §6.4).

    Returns:
        `SimResult`.

    Raises:
        ValueError: Đầu vào sai (xem `_validate`).
        RuntimeError: Policy trả máy không khả thi về MEM (vi phạm luật chung §5.4).
    """
    _validate(stream, ctx, k_range)
    k0, k1 = int(k_range[0]), int(k_range[1])
    n, n_k = ctx.B_true_cpu.shape
    bin_s = int(ctx.bin_s)
    q_max = int(ctx.queue_max_bins)
    n_j = len(stream)

    start = stream["start"].to_numpy(np.float64)
    dur = stream["end"].to_numpy(np.float64) - start
    task_type = stream["task_type"].to_numpy(np.int64)
    r_cpu = stream["r_cpu"].to_numpy(np.float64)
    r_mem = stream["r_mem"].to_numpy(np.float64)
    cpu_avg = stream["cpu_avg"].to_numpy(np.float64)

    state = ClusterState(
        ctx.machine_idx(),
        ctx.container_mem_req,
        ctx.fit_tables,
        task_type=task_type,
        r_cpu=r_cpu,
        r_mem=r_mem,
        horizons=ctx.provider.horizons,
        bin_s=bin_s,
    )
    oracle = None
    if getattr(policy, "uses_oracle", False):
        oracle = OracleLoad(
            n, cpu_avg, dur, cpu_cores=ctx.cpu_cores, horizons=ctx.provider.horizons, bin_s=bin_s
        )
    # Bản sao ctx: policy không phải Full Oracle không bao giờ thấy tải thật.
    ctx = replace(ctx, oracle=oracle)

    m_of = np.full(n_j, -1, dtype=np.int64)
    s_eff = np.full(n_j, np.nan)
    e_eff = np.full(n_j, np.nan)
    waited = np.zeros(n_j, dtype=np.int64)
    rejected = np.zeros(n_j, dtype=bool)
    k_arr = np.floor(start / bin_s).astype(np.int64)
    latency: list[float] = []
    latency_bin: list[int] = []
    dec: list[tuple[int, int, int, float]] = []
    heap: list[tuple[float, int]] = []  # (end hiệu lực, j); hoà theo j cho tất định

    def finish_until(t_lim: float) -> None:
        # Completion có thời điểm ≤ t_lim (đứng trước arrival/thử lại cùng t).
        while heap and heap[0][0] <= t_lim:
            t_c, jj = heapq.heappop(heap)
            state.complete(jj, t_c)
            if oracle is not None:
                oracle.complete(jj, t_c)

    def attempt(jj: int, k: int, t: float) -> bool:
        view = InstanceView(int(jj), float(t), int(task_type[jj]), r_cpu[jj], r_mem[jj])
        t0 = time.perf_counter_ns()
        mm = policy.choose(view, state, k, t, ctx)
        latency.append((time.perf_counter_ns() - t0) / _NS_PER_US)
        latency_bin.append(k)
        waited[jj] = k - k_arr[jj]
        if mm is None:
            return False
        mm = int(mm)
        if not 0 <= mm < n or state.mem_req(k)[mm] + r_mem[jj] > MEM_CAP:
            raise RuntimeError(f"{type(policy).__name__} chọn máy {mm} không khả thi cho j={jj}")
        state.place(jj, mm, t, state.new_load(jj, t, k))
        if oracle is not None:
            oracle.place(jj, mm, t, oracle.new_load(jj, t, k))
        m_of[jj] = mm
        s_eff[jj] = t
        e_eff[jj] = t + dur[jj]  # giữ duration thật, dời theo thời gian chờ d = t − s
        heapq.heappush(heap, (e_eff[jj], int(jj)))
        if record_decisions:
            last_or = getattr(policy, "last_or", None)
            dec.append((int(jj), k, mm, np.nan if last_or is None else float(last_or)))
        return True

    ptr = int(np.searchsorted(start, k0 * bin_s, side="left"))
    queue: list[int] = []
    for k in range(k0, k1):
        t_bin = float(k * bin_s)
        t_end = t_bin + bin_s
        # 1. Completion ≤ 300k.
        finish_until(t_bin)
        # 2. Mở bin (luật 1 của I) rồi thử lại hàng đợi FIFO; không chặn đầu hàng.
        state.begin_bin(k)
        if oracle is not None:
            oracle.begin_bin(k)
        keep: list[int] = []
        for jj in queue:
            if k - k_arr[jj] > q_max:
                rejected[jj] = True
                waited[jj] = q_max
                continue
            finish_until(t_bin)  # completion của instance duration 0 vừa đặt tại 300k
            if not attempt(jj, k, t_bin):
                keep.append(jj)
        queue = keep
        # 3. Event trong bin theo thời gian; completion trước arrival khi trùng t.
        while True:
            t_arr = start[ptr] if ptr < n_j and start[ptr] < t_end else math.inf
            t_cmp = heap[0][0] if heap and heap[0][0] < t_end else math.inf
            if t_arr == math.inf and t_cmp == math.inf:
                break
            if t_cmp <= t_arr:
                finish_until(t_cmp)
                continue
            jj = ptr
            ptr += 1
            if not attempt(jj, k, t_arr):
                queue.append(jj)

    queued_end = np.zeros(n_j, dtype=bool)
    queued_end[queue] = True

    # Ground truth (§6.2): U = B + Σ val · ov/300 trên mọi bin của B_true.
    placed_s = np.where(m_of >= 0, s_eff, 0.0)
    placed_e = np.where(m_of >= 0, e_eff, 0.0)
    cpu_eff = cpu_avg / float(ctx.cpu_cores)
    mem_avg = stream["mem_avg"].to_numpy(np.float64)
    u_cpu = ctx.B_true_cpu + accumulate_overlap(
        m_of, placed_s, placed_e, cpu_eff, n, n_k, float(bin_s)
    )
    u_mem = ctx.B_true_mem + accumulate_overlap(
        m_of, placed_s, placed_e, mem_avg, n, n_k, float(bin_s)
    )
    decisions = pd.DataFrame(dec, columns=DECISION_COLS).astype(
        {"j": np.int64, "k": np.int64, "m": np.int64, "or_": np.float64}
    )
    logger.info(
        "%s: bin [%d, %d), %d đặt, %d reject, %d còn chờ",
        type(policy).__name__,
        k0,
        k1,
        int((m_of >= 0).sum()),
        int(rejected.sum()),
        len(queue),
    )
    return SimResult(
        U_cpu=u_cpu,
        U_mem=u_mem,
        m=m_of,
        start_eff=s_eff,
        end_eff=e_eff,
        waited_bins=waited,
        rejected=rejected,
        k_arrival=k_arr,
        queued_at_end=queued_end,
        decisions=decisions,
        latency_us=np.asarray(latency, dtype=np.float64),
        k_range=(k0, k1),
        latency_k=np.asarray(latency_bin, dtype=np.int64),
    )
