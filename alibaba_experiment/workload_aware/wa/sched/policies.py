"""Policy chọn máy: Random, FF, BF, LL, MOMS và MOMS + Full Oracle (Spec §5.3, §5.4).

Luật chung cho mọi policy (Spec §5.4): chỉ xét tập Feasible F = {m : MemReq_m + r_mem,j ≤ 100};
trả `None` khi không có máy khả thi (F rỗng, hoặc với MOMS mọi OR > τ_OR), và simulator đưa j
vào hàng đợi FIFO, reject sau `queue_max_bins` bin (D8). Hoà thì chọn chỉ số nhỏ nhất.

Chống leakage (Spec §5.1): policy chỉ thấy `InstanceView` (request, task_type, thời điểm),
`ClusterState`, dự báo của provider và quan sát B_{m,k−1}. Chỉ `FullOracleMOMS` đọc B thật
tương lai và `ctx.oracle` (tải instance thật), đúng định nghĩa Full Oracle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

from wa.config import get_config
from wa.sched.objectives import (
    frag_delta,
    gaussian_overload_risk,
    imbalance,
    joint_overload_risk,
    max_h_overload_risk,
)
from wa.sched.provider import Provider
from wa.sched.state import MEM_CAP, ClusterState, OracleLoad

OR_MODES = ("joint", "max", "gauss")


def _cfg_int(*keys: str) -> int:
    """Đọc một hằng số nguyên từ config (dùng cho giá trị mặc định của `SimContext`)."""
    node: Any = get_config()
    for key in keys:
        node = node[key]
    return int(node)


@dataclass(frozen=True, slots=True)
class InstanceView:
    """Những gì scheduler được biết về instance j lúc quyết định (Spec §5.1).

    Không có cpu_avg, mem_avg, end_time (chống leakage).

    Attributes:
        j: Chỉ số của instance trong stream.
        t: Thời điểm quyết định (giây): lúc đến, hoặc 300k khi thử lại từ hàng đợi.
        task_type: task_type τ_j.
        r_cpu: Request CPU (% machine).
        r_mem: Request MEM (%).
    """

    j: int
    t: float
    task_type: int
    r_cpu: float
    r_mem: float


@dataclass
class SimContext:
    """Ngữ cảnh dùng chung của một run simulator (Spec §5, §6).

    Attributes:
        provider: Nguồn B̂ (CPU, %) theo giao diện `Provider`.
        eps: float64[n, H], vector residual cal cho OR (%), thường là `provider.eps()`.
        fit_tables: Kết quả `load_fit_tables` (KM, ρ, Γ, q_cpu).
        B_true_cpu: float64[N, K], usage CPU thật của các máy sub-cluster (%); policy chỉ được
            đọc cột k − 1 (quan sát gần nhất), trừ Full Oracle.
        B_true_mem: float64[N, K], usage MEM thật (%), chỉ cho ground truth.
        container_mem_req: float64[N, K], Σ MS_container theo bin (% MEM).
        theta: Ngưỡng θ_cpu của scheduler (%).
        rng: RNG của run (Random policy).
        idx: int64[N], machine (hàng `machines.json`) của sub-cluster; None là 0..N−1.
        oracle: Tải instance thật cho Full Oracle; simulator tự gán, policy khác thấy None.
        queue_max_bins: Số bin chờ tối đa (D8); mặc định `moms.queue_max_bins`.
        bin_s: Độ dài bin (giây); mặc định từ config.
        cpu_cores: Số core mỗi máy; mặc định từ config.
    """

    provider: Provider
    eps: np.ndarray
    fit_tables: dict[str, Any]
    B_true_cpu: np.ndarray  # noqa: N815 - ký hiệu B của spec
    B_true_mem: np.ndarray  # noqa: N815 - ký hiệu B của spec
    container_mem_req: np.ndarray
    theta: float
    rng: np.random.Generator
    idx: np.ndarray | None = None
    oracle: OracleLoad | None = None
    queue_max_bins: int = field(default_factory=lambda: _cfg_int("moms", "queue_max_bins"))
    bin_s: int = field(default_factory=lambda: _cfg_int("bin_s"))
    cpu_cores: int = field(default_factory=lambda: _cfg_int("cpu_cores"))

    def machine_idx(self) -> np.ndarray:
        """int64[N], machine của sub-cluster (mặc định 0..N−1)."""
        n = self.B_true_cpu.shape[0]
        return np.arange(n, dtype=np.int64) if self.idx is None else np.asarray(self.idx)


class Policy(Protocol):
    """Giao diện policy (Spec §5.3, §5.4)."""

    def choose(
        self, j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext
    ) -> int | None:
        """Chọn máy (chỉ số cục bộ 0..N−1) cho j tại t trong bin k; None nếu không khả thi."""
        ...


def feasible(state: ClusterState, k: int, r_mem: float) -> np.ndarray:
    """Tập F: MemReq_m + r_mem,j ≤ 100 (Spec §5.3 dòng 1, §5.4), bool[N]."""
    return state.mem_req(k) + r_mem <= MEM_CAP


def _observed_cpu(ctx: SimContext, k: int) -> np.ndarray:
    """Quan sát gần nhất B_{m,k−1} (CPU, %), float64[N] (Spec §5.1).

    Raises:
        ValueError: k < 1 (chưa có quan sát nào).
    """
    if k < 1:
        raise ValueError(f"Bin k = {k}: chưa có quan sát B_(k−1)")
    return ctx.B_true_cpu[:, k - 1]


class RandomPolicy:
    """Chọn đều trong F bằng `ctx.rng` (Spec §5.4)."""

    name = "random"

    def choose(
        self, j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext
    ) -> int | None:
        """Máy ngẫu nhiên đều trong F, hoặc None nếu F rỗng."""
        fi = np.flatnonzero(feasible(state, k, j.r_mem))
        if len(fi) == 0:
            return None
        return int(fi[ctx.rng.integers(len(fi))])


class FirstFit:
    """FF: chỉ số nhỏ nhất trong F (Spec §5.4)."""

    name = "ff"

    def choose(
        self, j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext
    ) -> int | None:
        """Máy khả thi đầu tiên, hoặc None nếu F rỗng."""
        fi = np.flatnonzero(feasible(state, k, j.r_mem))
        return int(fi[0]) if len(fi) else None


class BestFit:
    """BF: headroom CPU còn lại nhỏ nhất mà vẫn ≥ 0 (Spec §5.4).

    Công thức: argmin_{m ∈ F} {θ_cpu − (B_{m,k−1} + I_{m,1}) − ρ_τj r_cpu,j} trên các máy có
    giá trị ≥ 0; không có máy nào thì như FF.
    """

    name = "bf"

    def choose(
        self, j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext
    ) -> int | None:
        """Máy vừa khít nhất, hoặc FF nếu không máy nào còn đủ headroom; None nếu F rỗng."""
        feas = feasible(state, k, j.r_mem)
        if not feas.any():
            return None
        left = ctx.theta - (_observed_cpu(ctx, k) + state.I(k)[:, 0]) - state.r_eff[j.j]
        ok = np.flatnonzero(feas & (left >= 0.0))
        if len(ok) == 0:
            return int(np.flatnonzero(feas)[0])
        return int(ok[np.argmin(left[ok])])


class LeastLoaded:
    """LL: argmin_{m ∈ F} (B_{m,k−1} + I_{m,1}) (Spec §5.4)."""

    name = "ll"

    def choose(
        self, j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext
    ) -> int | None:
        """Máy có tải quan sát + tải instance kỳ vọng nhỏ nhất, hoặc None nếu F rỗng."""
        fi = np.flatnonzero(feasible(state, k, j.r_mem))
        if len(fi) == 0:
            return None
        load = _observed_cpu(ctx, k)[fi] + state.I(k)[fi, 0]
        return int(fi[np.argmin(load)])


class MOMS:
    """Prediction-aware Multi-objective Machine Selection (Spec §5.3).

    Pseudo-code §5.3:
      base[m,h] = B̂[m,b_h] + I[m,h];  a[m,h] = base[m,h] + ρ_τj · r_cpu,j · c_{j,b_h}
      OR[m]  = (1/n) Σ_i 1[∃h: a[m,h] + ε_{i,h} > θ]       (joint; `max`, `gauss` cho ablation)
      Imb[m] = (a[m,1] − mean_{m'∈F} base[m',1]) / 100
      Frag[m] = (Γ(θ − a[m,1]) − Γ(θ − base[m,1])) / 100
      Score = w1·OR + w2·Imb + w3·Frag;  Cand = {m ∈ F : OR[m] ≤ τ_OR}
      chọn argmin_{Cand} Score (hoà: chỉ số nhỏ nhất); Cand rỗng → None (hàng đợi).

    Attributes:
        w: (w1, w2, w3).
        tau_or: Ngưỡng rủi ro τ_OR.
        or_mode: `joint` (chính), `max` hoặc `gauss` (ablation §6.5).
        last_or: OR của máy được chọn ở lần gọi gần nhất (None nếu không chọn được).
    """

    name = "moms"
    uses_oracle = False

    def __init__(
        self,
        w: tuple[float, float, float],
        tau_or: float,
        or_mode: Literal["joint", "max", "gauss"] = "joint",
    ) -> None:
        """Tạo policy.

        Raises:
            ValueError: w không có 3 phần tử, hoặc `or_mode` lạ.
        """
        if len(w) != 3:
            raise ValueError(f"w phải có 3 phần tử (w1, w2, w3), nhận {w}")
        if or_mode not in OR_MODES:
            raise ValueError(f"or_mode lạ: {or_mode!r}; chọn từ {OR_MODES}")
        self.w = tuple(float(x) for x in w)
        self.tau_or = float(tau_or)
        self.or_mode = or_mode
        self.last_or: float | None = None
        # Cache B̂ theo (state, provider, k); giữ tham chiếu object (không dùng id) để id của
        # object đã giải phóng không bị tái dùng nhầm khi policy được dùng lại giữa các run.
        self._bg_key: tuple[ClusterState, Provider, int] | None = None
        self._bg: np.ndarray | None = None

    # -- các phần mà Full Oracle thay thế ------------------------------------------------------

    def _background(self, k: int, state: ClusterState, ctx: SimContext) -> np.ndarray:
        """B̂_{m,(k−1)+h} từ provider (tạo tại cuối bin k − 1), float64[N, H].

        Cache theo bộ (state, provider, k) so bằng `is`, nên đổi ctx/provider hoặc state đều
        đọc lại B̂.
        """
        key = self._bg_key
        if key is None or key[0] is not state or key[1] is not ctx.provider or key[2] != k:
            self._bg = np.asarray(ctx.provider.background(k, state.idx), dtype=np.float64)
            self._bg_key = (state, ctx.provider, int(k))
        return self._bg

    def _instance_load(
        self, j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext
    ) -> tuple[np.ndarray, np.ndarray]:
        """(I[N, H] kỳ vọng, ρ_τj r_cpu,j c_{j,b_h} float64[H]) theo §5.2."""
        return state.I(k), state.new_load(j.j, t, k)

    def _residuals(self, ctx: SimContext) -> np.ndarray:
        """Vector residual cal float64[n, H] cho OR."""
        return ctx.eps

    # -- quyết định -----------------------------------------------------------------------------

    def _risk(self, a: np.ndarray, ctx: SimContext) -> np.ndarray:
        """OR theo `or_mode` trên các máy khả thi, float64[|F|]."""
        if self.or_mode == "joint":
            return joint_overload_risk(a, self._residuals(ctx), float(ctx.theta))
        if self.or_mode == "max":
            return max_h_overload_risk(a, self._residuals(ctx), float(ctx.theta))
        mu, sigma = ctx.provider.gauss_params()
        return gaussian_overload_risk(
            a, np.asarray(mu, np.float64), np.asarray(sigma, np.float64), float(ctx.theta)
        )

    def choose(
        self, j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext
    ) -> int | None:
        """Chọn máy theo pseudo-code §5.3; None nếu F rỗng hoặc mọi OR > τ_OR."""
        self.last_or = None
        fi = np.flatnonzero(feasible(state, k, j.r_mem))
        if len(fi) == 0:
            return None
        inst_i, contrib = self._instance_load(j, state, k, t, ctx)
        base = self._background(k, state, ctx)[fi] + inst_i[fi]  # (|F|, H)
        a = base + contrib[None, :]
        risk = self._risk(a, ctx)
        a1 = np.ascontiguousarray(a[:, 0])
        base1 = np.ascontiguousarray(base[:, 0])
        # ā₁ lấy trung bình base trên toàn bộ F (mọi hàng ở đây đều thuộc F).
        imb = imbalance(a1, base1, np.ones(len(fi), dtype=np.bool_))
        g_x = np.asarray(ctx.fit_tables["gamma_x"], dtype=np.float64)
        g_p = np.asarray(ctx.fit_tables["gamma_p"], dtype=np.float64)
        frag = frag_delta(a1, base1, float(ctx.theta), g_x, g_p)
        w1, w2, w3 = self.w
        score = w1 * risk + w2 * imb + w3 * frag
        cand = np.flatnonzero(risk <= self.tau_or)
        if len(cand) == 0:
            return None
        best = cand[np.argmin(score[cand])]  # argmin lấy vị trí đầu: chỉ số nhỏ nhất khi hoà
        self.last_or = float(risk[best])
        return int(fi[best])


class FullOracleMOMS(MOMS):
    """MOMS + Full Oracle: Perfect-B và tải instance thật (Spec §5.4).

    B̂ = B thật `B_true_cpu[m, (k−1)+h]` (kẹp về bin cuối K − 1), ε ≡ 0 nên
    OR_m = 1[∃h: a_{m,h} > θ]; ρ r c được thay bằng cpu_avg/96 · ov/300 thật, cho cả j lẫn các
    instance đang chạy (`ctx.oracle`, simulator gán).
    """

    name = "full_oracle"
    uses_oracle = True

    def __init__(self, w: tuple[float, float, float], tau_or: float) -> None:
        """Tạo policy (OR luôn là bản joint với ε ≡ 0)."""
        super().__init__(w, tau_or, "joint")
        self._zero_eps: np.ndarray | None = None

    def _background(self, k: int, state: ClusterState, ctx: SimContext) -> np.ndarray:
        n_k = ctx.B_true_cpu.shape[1]
        tgt = np.minimum((k - 1) + state.horizons, n_k - 1)
        return ctx.B_true_cpu[:, tgt]

    def _instance_load(
        self, j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext
    ) -> tuple[np.ndarray, np.ndarray]:
        if ctx.oracle is None:
            raise ValueError("Full Oracle cần ctx.oracle (simulator gán khi uses_oracle)")
        return ctx.oracle.I(k), ctx.oracle.new_load(j.j, t, k)

    def _residuals(self, ctx: SimContext) -> np.ndarray:
        n_h = ctx.eps.shape[1]
        if self._zero_eps is None or self._zero_eps.shape[1] != n_h:
            self._zero_eps = np.zeros((1, n_h))
        return self._zero_eps
