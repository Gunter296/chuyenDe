"""Survival Kaplan–Meier có censoring và overlap kỳ vọng c_{i,b} (Spec §5.2a, §5.2c).

Bản numba của `expected_overlap_ref` nằm ở `wa.sched.objectives.expected_overlap` và được test
đối chiếu với hàm tham chiếu ở đây.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from wa.config import get_config

logger = logging.getLogger(__name__)


def fit_survival_inputs(
    inst: pd.DataFrame, fit_end_s: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chuẩn bị (duration, observed, group) cho Kaplan–Meier trên đoạn fit (Spec §5.2a).

    Chỉ lấy instance có start < fit_end_s. Instance kết thúc sau fit_end_s hoặc có end_time = 0
    (F8) bị censor tại ranh giới: duration = fit_end_s − start, observed = False, vì thời điểm
    kết thúc của chúng là thông tin tương lai so với fit. end = start cho duration 0 (observed).

    Args:
        inst: Cần cột `start_time, end_time, task_type` (giây; task_type số nguyên ≥ 0).
        fit_end_s: Ranh giới fit, giây (= bin_s · fit_end).

    Returns:
        `(durations float64[n] giây, observed bool[n], groups int64[n] = task_type)`.

    Raises:
        ValueError: Có instance (start < fit_end_s) với end_time < start_time và end_time != 0.
    """
    sel = inst[inst["start_time"].to_numpy() < fit_end_s]
    start = sel["start_time"].to_numpy(np.int64)
    end = sel["end_time"].to_numpy(np.int64)
    if ((end != 0) & (end < start)).any():
        raise ValueError("Có instance end_time < start_time (end_time != 0) trong đoạn fit")
    cens = (end == 0) | (end > fit_end_s)
    dur = np.where(cens, fit_end_s - start, end - start).astype(np.float64)
    return dur, ~cens, sel["task_type"].to_numpy(np.int64)


def _km_table(durations: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bảng KM của một nhóm: mốc sự kiện t_i và Ŝ(t_i).

    Công thức: Ŝ(x) = ∏_{t_i ≤ x} (1 − d_i / n_i), với d_i = số instance kết thúc tại t_i,
    n_i = số instance có duration ≥ t_i (gồm cả censored tại t_i: censor được coi là xảy ra
    sau sự kiện cùng thời điểm, theo quy ước chuẩn). Mốc censored không làm S giảm.
    """
    times, d = np.unique(durations[observed], return_counts=True)
    srt = np.sort(durations)
    n_at_risk = len(srt) - np.searchsorted(srt, times, side="left")
    surv = np.cumprod(1.0 - d / n_at_risk)
    return times.astype(np.float64), surv


class KaplanMeier:
    """Survival S_τ(x) = P(duration > x | τ) theo task_type, có censoring (Spec §5.2a).

    Bố cục bảng (cho numba): hàng g = task_type g với g ∈ [0, G − 2]; hàng G − 1 là pooled
    (mọi type). Type có ít hơn `min_count` mẫu, hoặc không xuất hiện, có hàng là bản sao bảng
    pooled, nên tra theo task_type trực tiếp vẫn đúng luật fallback.
    """

    def __init__(self) -> None:
        """Khởi tạo rỗng; gọi `fit` trước khi dùng."""
        self._times: np.ndarray | None = None
        self._surv: np.ndarray | None = None
        self._lens: np.ndarray | None = None
        self._own: set[int] = set()

    def fit(
        self,
        durations: np.ndarray,
        observed: np.ndarray,
        groups: np.ndarray,
        min_count: int | None = None,
    ) -> KaplanMeier:
        """Ước lượng bảng KM cho từng group và pooled.

        Args:
            durations: float[n], giây, ≥ 0.
            observed: bool[n]; False là censored.
            groups: int[n], task_type (số nguyên ≥ 0).
            min_count: Số mẫu tối thiểu để group có bảng riêng; None lấy
                `moms.min_type_count` từ config (100).

        Returns:
            self.

        Raises:
            ValueError: Mảng rỗng, khác độ dài, duration âm/NaN hoặc group âm.
        """
        if min_count is None:
            min_count = int(get_config()["moms"]["min_type_count"])
        durations = np.asarray(durations, dtype=np.float64)
        observed = np.asarray(observed, dtype=bool)
        groups = np.asarray(groups, dtype=np.int64)
        if not (len(durations) == len(observed) == len(groups)) or len(durations) == 0:
            raise ValueError("durations/observed/groups phải cùng độ dài và không rỗng")
        if np.isnan(durations).any() or (durations < 0).any():
            raise ValueError("duration phải hữu hạn và ≥ 0")
        if (groups < 0).any():
            raise ValueError("group (task_type) phải ≥ 0")

        n_groups = int(groups.max()) + 2  # + hàng pooled ở cuối
        tables: list[tuple[np.ndarray, np.ndarray]] = []
        pooled = _km_table(durations, observed)
        uniq, cnt = np.unique(groups, return_counts=True)
        own = {int(g) for g, c in zip(uniq, cnt, strict=True) if c >= min_count}
        for g in range(n_groups - 1):
            m = groups == g
            tables.append(_km_table(durations[m], observed[m]) if g in own else pooled)
        tables.append(pooled)
        small = sorted(int(g) for g in uniq if int(g) not in own)
        if small:
            logger.info("KM: task_type %s có < %d mẫu, dùng bảng pooled", small, min_count)

        width = max(1, max(len(t) for t, _ in tables))
        # Pad times bằng +inf và surv bằng giá trị cuối để tra cứu vượt độ dài vẫn đúng.
        times = np.full((n_groups, width), np.inf)
        surv = np.ones((n_groups, width))
        lens = np.zeros(n_groups, dtype=np.int64)
        for g, (t, s) in enumerate(tables):
            lens[g] = len(t)
            times[g, : len(t)] = t
            surv[g, : len(s)] = s
            if len(s):
                surv[g, len(s) :] = s[-1]
        self._times, self._surv, self._lens, self._own = times, surv, lens, own
        return self

    def row(self, tau: int) -> int:
        """Chỉ số hàng của task_type `tau`: chính nó nếu có bảng riêng, ngược lại G − 1."""
        self._check()
        return int(tau) if int(tau) in self._own else self._times.shape[0] - 1

    def S(self, tau: int, x: float) -> float:  # noqa: N802 - ký hiệu S của spec
        """Ŝ_τ(x) = P(duration > x | τ), x tính bằng giây (hàm bậc thang liên tục phải)."""
        self._check()
        r = self.row(tau)
        n = self._lens[r]
        i = int(np.searchsorted(self._times[r, :n], x, side="right")) - 1
        return 1.0 if i < 0 else float(self._surv[r, i])

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trả `(times float64[G, L], surv float64[G, L], lens int64[G])` cho numba.

        Phần sau `lens[g]` của mỗi hàng được pad: times = +inf, surv = giá trị cuối.
        """
        self._check()
        return self._times, self._surv, self._lens

    def _check(self) -> None:
        if self._times is None:
            raise RuntimeError("KaplanMeier chưa được fit")


def _step_integral(times: np.ndarray, surv: np.ndarray, x0: float, x1: float) -> float:
    """∫_{x0}^{x1} S(x) dx chính xác cho hàm bậc thang S (S = 1 trước mốc đầu)."""
    if len(times) == 0:  # không có sự kiện nào: S ≡ 1
        return float(x1 - x0)
    inner = times[(times > x0) & (times < x1)]
    pts = np.concatenate(([x0], inner, [x1]))
    # Giá trị S trên [p_j, p_{j+1}) là S(p_j) (liên tục phải).
    idx = np.searchsorted(times, pts[:-1], side="right") - 1
    vals = np.where(idx >= 0, surv[np.maximum(idx, 0)], 1.0)
    return float(np.sum(vals * np.diff(pts)))


def expected_overlap_ref(
    times: np.ndarray,
    surv: np.ndarray,
    elapsed: float,
    t: float,
    b0: float,
    b1: float,
    s_floor: float | None = None,
) -> float:
    """Phần thời gian kỳ vọng c_{i,b} instance còn chạy trong bin [b0, b1) (Spec §5.2c).

    Công thức: c_{i,b} = (1/(b1 − b0)) ∫_{max(t, b0)}^{b1} S(e + u − t) / S(e) du, với e =
    `elapsed`. Đổi biến x = e + u − t thì tích phân là ∫ S(x) dx trên đoạn liên tục, tính
    chính xác bằng tổng các đoạn của hàm bậc thang. Nếu S(e) < s_floor thì tỉ số đặt bằng 1
    (đã chạy lâu hơn mọi mẫu: giả định bảo thủ là còn chạy). Bản numpy tham chiếu.

    Instance mới (e = 0, chưa quan sát gì) dùng mẫu số S(0⁻) = 1, tức
    c_{j,b} = (1/(b1 − b0)) ∫_{max(t, b0)}^{b1} S(u − t) du, không điều kiện D > 0. Lý do:
    với S liên tục phải, S(0) = P(D > 0) < 1 khi type có instance end = start, và chia cho S(0)
    làm tải kỳ vọng phình 1/(1 − P(D = 0)) lần so với E[ov]/300. Đây là quyết định người dùng
    2026-11-29, lệch spec §5.2c chữ, đúng tinh thần ov/300 §6.2. Instance đang chạy (e > 0)
    vẫn dùng S(e), vì còn chạy tại t nghĩa là D > e.

    Args:
        times: Mốc sự kiện của một hàng KM, float[L] tăng dần, giây (có thể pad +inf).
        surv: Ŝ tại các mốc, float[L].
        elapsed: e_i, số giây instance đã chạy tới t.
        t: Thời điểm hiện tại, giây.
        b0: Đầu bin đích, giây (= 300b).
        b1: Cuối bin đích, giây (= 300(b + 1)).
        s_floor: Ngưỡng S(e); None lấy `moms.s_floor` từ config (1e-6).

    Returns:
        c ∈ [0, 1], cùng đơn vị với ov/300 của ground truth (§6.2).
    """
    if s_floor is None:
        s_floor = float(get_config()["moms"]["s_floor"])
    times = np.asarray(times, dtype=np.float64)
    surv = np.asarray(surv, dtype=np.float64)
    lo = max(t, b0)
    if b1 <= lo:
        return 0.0
    if elapsed <= 0:
        # Instance mới: mẫu số S(0⁻) = 1 (xem docstring, quyết định người dùng 2026-11-29).
        s_e = 1.0
    else:
        # Instance đang chạy: điều kiện D > e, mẫu số S(e) (liên tục phải).
        i = int(np.searchsorted(times, elapsed, side="right")) - 1
        s_e = 1.0 if i < 0 else float(surv[i])
    if s_e < s_floor:
        return (b1 - lo) / (b1 - b0)
    x0 = elapsed + lo - t
    x1 = elapsed + b1 - t
    return _step_integral(times, surv, x0, x1) / s_e / (b1 - b0)
