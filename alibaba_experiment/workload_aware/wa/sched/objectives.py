"""Các mục tiêu của MOMS: OR, Imb, Frag và overlap kỳ vọng c_{i,b} (Spec §5.2c, §5.3).

Mỗi hàm numba (`@njit(cache=True)`) có một bản numpy tham chiếu `*_ref` để test đối chiếu;
riêng `expected_overlap` đối chiếu với `wa.data.survival.expected_overlap_ref`.

Quy ước đơn vị: tải `a`, `base`, residual `eps`, ngưỡng `theta` đều theo điểm % CPU (0–100);
thời gian theo giây. H là số horizon (mặc định {1, 3, 6}, Spec D2).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.special import ndtr

from wa.config import get_config

_MOMS = get_config()["moms"]
# Giá trị mặc định lấy từ config lúc import (numba cần hằng số cho tham số mặc định).
_EPS = float(_MOMS["eps"])  # sàn của σ_h cho OR Gaussian, tránh chia cho 0
_S_FLOOR = float(_MOMS["s_floor"])  # Spec §5.2c: S(e) < s_floor thì tỉ số survival = 1
_PCT = 100.0  # thang % (Imb, Frag chia cho 100 theo Spec §5.3), không phải tham số
_SQRT2 = math.sqrt(2.0)


# ------------------------------------------------------------------------------ Overload Risk


@njit(cache=True)
def joint_overload_risk(a: np.ndarray, eps: np.ndarray, theta: float) -> np.ndarray:
    """OR joint trên vector residual của cal (Spec §5.3, D10).

    Công thức: OR_m = (1/n) Σ_i 1[∃h ∈ H: a_{m,h} + ε_{i,h} > θ].

    Args:
        a: float64[M, H], tải dự kiến sau khi đặt (%).
        eps: float64[n, H], vector residual y − ŷ CPU (%), cùng origin (m', k').
        theta: Ngưỡng overload θ_cpu (%).

    Returns:
        float64[M] ∈ [0, 1].
    """
    n_m, n_h = a.shape
    n = eps.shape[0]
    out = np.zeros(n_m)
    for m in range(n_m):
        cnt = 0
        for i in range(n):
            for h in range(n_h):
                if a[m, h] + eps[i, h] > theta:
                    cnt += 1
                    break
        out[m] = cnt / n
    return out


def joint_overload_risk_ref(a: np.ndarray, eps: np.ndarray, theta: float) -> np.ndarray:
    """Bản numpy tham chiếu của `joint_overload_risk`."""
    hit = (a[:, None, :] + eps[None, :, :] > theta).any(axis=2)  # (M, n)
    return hit.mean(axis=1)


@njit(cache=True)
def max_h_overload_risk(a: np.ndarray, eps: np.ndarray, theta: float) -> np.ndarray:
    """OR theo max_h (bản cũ, chỉ dùng cho ablation §6.5; là cận dưới của OR joint).

    Công thức: OR^max_m = max_h (1/n) Σ_i 1[a_{m,h} + ε_{i,h} > θ].

    Args:
        a: float64[M, H], tải dự kiến (%).
        eps: float64[n, H], residual (%).
        theta: Ngưỡng θ_cpu (%).

    Returns:
        float64[M] ∈ [0, 1].
    """
    n_m, n_h = a.shape
    n = eps.shape[0]
    out = np.zeros(n_m)
    for m in range(n_m):
        best = 0.0
        for h in range(n_h):
            cnt = 0
            for i in range(n):
                if a[m, h] + eps[i, h] > theta:
                    cnt += 1
            best = max(best, cnt / n)
        out[m] = best
    return out


def max_h_overload_risk_ref(a: np.ndarray, eps: np.ndarray, theta: float) -> np.ndarray:
    """Bản numpy tham chiếu của `max_h_overload_risk`."""
    return (a[:, None, :] + eps[None, :, :] > theta).mean(axis=1).max(axis=1)


@njit(cache=True)
def gaussian_overload_risk(
    a: np.ndarray, mu: np.ndarray, sigma: np.ndarray, theta: float, eps: float = _EPS
) -> np.ndarray:
    """OR Gaussian (ablation, Spec §5.3).

    Công thức: OR^gauss_m = max_h Φ((a_{m,h} + μ_h − θ) / max(σ_h, eps)), với μ_h, σ_h là mean
    và std của residual trên cal; Φ(z) = erfc(−z/√2)/2.

    Args:
        a: float64[M, H], tải dự kiến (%).
        mu: float64[H], mean residual (%).
        sigma: float64[H], std residual (%); σ = 0 (Perfect-B) được nâng lên `eps`.
        theta: Ngưỡng θ_cpu (%).
        eps: Sàn của σ (mặc định `moms.eps` = 1e-8).

    Returns:
        float64[M] ∈ [0, 1].
    """
    n_m, n_h = a.shape
    out = np.zeros(n_m)
    for m in range(n_m):
        best = 0.0
        for h in range(n_h):
            z = (a[m, h] + mu[h] - theta) / max(sigma[h], eps)
            best = max(best, 0.5 * math.erfc(-z / _SQRT2))
        out[m] = best
    return out


def gaussian_overload_risk_ref(
    a: np.ndarray, mu: np.ndarray, sigma: np.ndarray, theta: float, eps: float = _EPS
) -> np.ndarray:
    """Bản numpy tham chiếu của `gaussian_overload_risk` (Φ = `scipy.special.ndtr`)."""
    z = (a + mu[None, :] - theta) / np.maximum(sigma, eps)[None, :]
    return ndtr(z).max(axis=1)


# ------------------------------------------------------------------------------ Imbalance


@njit(cache=True)
def imbalance(a1: np.ndarray, base1: np.ndarray, feasible: np.ndarray) -> np.ndarray:
    """Imbalance có dấu ở horizon h = 1 (Spec §5.3, D13).

    Công thức: Imb_m = (a_{m,1} − ā₁) / 100, ā₁ = (1/|F|) Σ_{m' ∈ F} base_{m',1}.

    Args:
        a1: float64[M], tải dự kiến sau khi đặt ở h = 1 (%).
        base1: float64[M], tải nền + tải instance ở h = 1 (%), chưa có j.
        feasible: bool[M], máy qua lọc MEM (tập F).

    Returns:
        float64[M]; giá trị của máy ngoài F vẫn được tính nhưng không có ý nghĩa.

    Raises:
        ValueError: F rỗng.
    """
    total = 0.0
    cnt = 0
    for m in range(a1.shape[0]):
        if feasible[m]:
            total += base1[m]
            cnt += 1
    if cnt == 0:
        raise ValueError("Tập Feasible rỗng, không tính được Imbalance")
    mean = total / cnt
    out = np.empty(a1.shape[0])
    for m in range(a1.shape[0]):
        out[m] = (a1[m] - mean) / _PCT
    return out


def imbalance_ref(a1: np.ndarray, base1: np.ndarray, feasible: np.ndarray) -> np.ndarray:
    """Bản numpy tham chiếu của `imbalance`.

    Raises:
        ValueError: F rỗng.
    """
    feasible = np.asarray(feasible, dtype=bool)
    if not feasible.any():
        raise ValueError("Tập Feasible rỗng, không tính được Imbalance")
    return (a1 - base1[feasible].mean()) / _PCT


# ------------------------------------------------------------------------------ Fragmentation


@njit(cache=True)
def _gamma_scalar(x: float, g_x: np.ndarray, g_p: np.ndarray) -> float:
    """Γ(x) = x · P(r_eff > x) · 1[x > 0] tra từ bảng (g_x tăng ngặt, g_p = P(r > g_x))."""
    if x <= 0.0:
        return 0.0
    i = np.searchsorted(g_x, x, side="right")
    # Trước mốc đầu thì mọi mẫu đều > x.
    p = 1.0 if i == 0 else g_p[i - 1]
    return x * p


@njit(cache=True)
def frag_delta(
    a1: np.ndarray, base1: np.ndarray, theta: float, g_x: np.ndarray, g_p: np.ndarray
) -> np.ndarray:
    """Độ tăng headroom bị kẹt khi đặt j (FGD-1D trên CPU, Spec §5.3, D14).

    Công thức: Frag_m = (Γ(θ − a_{m,1}) − Γ(θ − base_{m,1})) / 100, với
    Γ(x) = x · P(r_eff > x) · 1[x > 0] trên phân phối r_eff của fit.

    Args:
        a1: float64[M], tải dự kiến sau khi đặt ở h = 1 (%).
        base1: float64[M], tải trước khi đặt ở h = 1 (%).
        theta: Ngưỡng θ_cpu (%).
        g_x: float64[L], các giá trị r_eff phân biệt đã sort (%), từ `GammaTable.arrays()`.
        g_p: float64[L], P(r_eff > g_x).

    Returns:
        float64[M].
    """
    out = np.empty(a1.shape[0])
    for m in range(a1.shape[0]):
        out[m] = (
            _gamma_scalar(theta - a1[m], g_x, g_p) - _gamma_scalar(theta - base1[m], g_x, g_p)
        ) / _PCT
    return out


def _gamma_ref(x: np.ndarray, g_x: np.ndarray, g_p: np.ndarray) -> np.ndarray:
    """Γ(x) bản numpy (giống `GammaTable.gamma`)."""
    i = np.searchsorted(g_x, x, side="right")
    p = np.where(i > 0, g_p[np.maximum(i - 1, 0)], 1.0)
    return np.where(x > 0, x * p, 0.0)


def frag_delta_ref(
    a1: np.ndarray, base1: np.ndarray, theta: float, g_x: np.ndarray, g_p: np.ndarray
) -> np.ndarray:
    """Bản numpy tham chiếu của `frag_delta`."""
    return (_gamma_ref(theta - a1, g_x, g_p) - _gamma_ref(theta - base1, g_x, g_p)) / _PCT


# ------------------------------------------------------------------------------ Overlap kỳ vọng


@njit(cache=True)
def _step_integral(
    times: np.ndarray, surv: np.ndarray, n: int, row: int, x0: float, x1: float
) -> float:
    """∫_{x0}^{x1} S(x) dx chính xác cho hàng KM `row` (S = 1 trước mốc đầu, liên tục phải)."""
    if n == 0:  # không có sự kiện nào: S ≡ 1
        return x1 - x0
    t_row = times[row, :n]
    # Chỉ số mốc cuối ≤ x0: giá trị S trên [x0, mốc kế tiếp).
    j = np.searchsorted(t_row, x0, side="right")
    val = 1.0 if j == 0 else surv[row, j - 1]
    acc = 0.0
    cur = x0
    while j < n and t_row[j] < x1:
        acc += val * (t_row[j] - cur)
        cur = t_row[j]
        val = surv[row, j]
        j += 1
    return acc + val * (x1 - cur)


@njit(cache=True)
def expected_overlap(
    times: np.ndarray,
    surv: np.ndarray,
    lens: np.ndarray,
    tau: int,
    elapsed: float,
    t: float,
    b0: float,
    b1: float,
    s_floor: float = _S_FLOOR,
) -> float:
    """Phần thời gian kỳ vọng c_{i,b} instance còn chạy trong bin [b0, b1) (Spec §5.2c).

    Công thức: c_{i,b} = (1/(b1 − b0)) ∫_{max(t, b0)}^{b1} S(e + u − t) / S(e) du, e = `elapsed`.
    Instance mới (e = 0) dùng mẫu số S(0⁻) = 1 (quyết định người dùng 2026-11-29, xem
    `expected_overlap_ref`); instance đang chạy (e > 0) dùng S(e). Nếu S(e) < s_floor thì tỉ
    số đặt bằng 1. Bản numba, phải khớp `wa.data.survival.expected_overlap_ref`.

    Args:
        times: float64[G, L], mốc sự kiện KM (giây), pad +inf (`KaplanMeier.arrays()`).
        surv: float64[G, L], Ŝ tại các mốc, pad giá trị cuối.
        lens: int64[G], số mốc thật của mỗi hàng.
        tau: Chỉ số hàng KM (task_type, hoặc G − 1 cho pooled; xem `KaplanMeier.row`).
        elapsed: e_i, số giây instance đã chạy tới t.
        t: Thời điểm hiện tại, giây.
        b0: Đầu bin đích, giây (= 300b).
        b1: Cuối bin đích, giây (= 300(b + 1)).
        s_floor: Ngưỡng S(e) (mặc định `moms.s_floor` = 1e-6).

    Returns:
        c ∈ [0, 1], cùng đơn vị với ov/300 của ground truth (§6.2).
    """
    lo = max(t, b0)
    if b1 <= lo:
        return 0.0
    n = lens[tau]
    if elapsed <= 0.0:
        s_e = 1.0  # instance mới: mẫu số S(0⁻) = 1
    else:
        i = np.searchsorted(times[tau, :n], elapsed, side="right")
        s_e = 1.0 if i == 0 else surv[tau, i - 1]
    if s_e < s_floor:
        return (b1 - lo) / (b1 - b0)
    x0 = elapsed + lo - t
    x1 = elapsed + b1 - t
    return _step_integral(times, surv, n, tau, x0, x1) / s_e / (b1 - b0)
