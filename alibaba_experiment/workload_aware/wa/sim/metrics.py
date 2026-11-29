"""Metric scheduling, calibration OR và so sánh policy bằng CBB (Spec §6.4).

Quy ước chung:
  * `measure = (k_lo, k_hi)` là các bin được đo (half-open, bin tuyệt đối của `U`), đã loại
    warm-up (`sim.warmup_bins`, §6.1). Ngưỡng đo cố định: CPU 80/90 (`theta_metric`), MEM 95
    (`theta_mem`), kể cả khi scheduler chạy với ngưỡng khác.
  * Metric theo instance (SLA, Rejection, wait) gán instance vào **bin đến** `k_arrival`;
    chỉ instance có `k_arrival` trong `measure` được tính.
  * Instance còn trong hàng đợi khi hết run (`queued_at_end`) chưa có kết cục: spec §6.4 không
    nói rõ nên loại khỏi cả "đã đặt" lẫn "reject" và khỏi mẫu số J của Rejection
    (J = placed + rejected); số lượng được báo riêng ở `n_queued_end`.
  * `mean_wait` tính trên instance đã đặt (số bin chờ). Lưu ý: policy reject nhiều hơn có thể
    trông tốt hơn ở metric này (instance chờ lâu bị loại khỏi trung bình), nên luôn đọc cùng
    Rejection. Instance reject luôn có waited = 3
    theo luật hàng đợi nên không đưa vào để tránh trộn với Rejection.
  * `latency_*` chỉ lấy các lời gọi `choose` có bin nằm trong `measure` (loại warm-up) khi
    `SimResult.latency_k` có; nếu không có thì lấy toàn bộ lời gọi.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import partial

import numpy as np
import pandas as pd

from wa.config import get_config
from wa.data.stats_fit import GammaTable
from wa.eval.stats import (
    circular_block_bootstrap,
    paired_ratio_cbb,
)
from wa.sim.simulator import SimResult

logger = logging.getLogger(__name__)

# Spec §6.4: calibration chia OR dự báo thành các khoảng rộng 0,1 (0–0,1; 0,1–0,2; …).
_OR_BIN_WIDTH = 0.1
_N_OR_BINS = 10  # = 1 / _OR_BIN_WIDTH
_LATENCY_PCT = (50.0, 99.0)

# Metric theo instance: tên -> (khoá tử số, khoá mẫu số) trong `per_bin_series`.
RATIO_METRICS: dict[str, tuple[str, str]] = {
    "sla_time": ("sla_num", "sla_den"),
    "rejection": ("rej_num", "rej_den"),
    "mean_wait": ("wait_num", "wait_den"),
}
_RATIO_KEYS = {k for pair in RATIO_METRICS.values() for k in pair}


def _check_measure(res: SimResult, measure: tuple[int, int]) -> tuple[int, int]:
    """Kiểm tra `measure` nằm trong các bin của `U`; trả `(k_lo, k_hi)` kiểu int."""
    k_lo, k_hi = int(measure[0]), int(measure[1])
    n_k = res.U_cpu.shape[1]
    if not 0 <= k_lo < k_hi <= n_k:
        raise ValueError(f"measure {measure} không hợp lệ với K = {n_k} bin")
    return k_lo, k_hi


def _bad_time(
    bad: np.ndarray, m: np.ndarray, s: np.ndarray, e: np.ndarray, bin_s: float
) -> np.ndarray:
    """Số giây của khoảng [s, e) rơi vào các bin `bad[m, k]` = True.

    Công thức: Σ_k ov_{j,k} · 1[bad_{m,k}] = F_m(e) − F_m(s), với F_m(t) là thời gian
    "bad" tích luỹ tới t (tuyến tính trong từng bin). Vector hoá bằng tổng tích luỹ nên không
    phải lặp qua từng bin cho từng instance.

    Args:
        bad: bool[N, K].
        m: int64[J] máy của instance (đã đặt, ≥ 0).
        s: float64[J] start hiệu lực (giây).
        e: float64[J] end hiệu lực (giây).
        bin_s: Độ dài bin (giây).

    Returns:
        float64[J] số giây overload của mỗi instance.
    """
    n_k = bad.shape[1]
    cum = np.concatenate(
        [np.zeros((bad.shape[0], 1)), np.cumsum(bad * bin_s, axis=1)], axis=1
    )  # cum[m, k] = số giây bad trước bin k

    def f_cum(t: np.ndarray) -> np.ndarray:
        t = np.clip(t, 0.0, n_k * bin_s)
        k = np.minimum((t // bin_s).astype(np.int64), n_k - 1)
        return cum[m, k] + bad[m, k] * (t - k * bin_s)

    return f_cum(e) - f_cum(s)


def per_bin_series(
    res: SimResult,
    measure: tuple[int, int],
    q_cpu: float | None = None,
    gamma: GammaTable | None = None,
) -> dict[str, np.ndarray]:
    """Metric theo từng bin của đoạn đo, kèm tử/mẫu số theo bin đến (Spec §6.4).

    Khoá trả về (mỗi mảng float64[K_meas], K_meas = k_hi − k_lo):
      * `overload_80`, `overload_90`: tỉ lệ máy có U_cpu > ngưỡng (`theta_metric`).
      * `overload_mem95`: tỉ lệ máy có U_mem > `theta_mem`.
      * `util_cpu`, `util_mem`: mean_m min(U, 100) (%).
      * `imbalance`: std_m(U_cpu), ddof = 0 (điểm %).
      * `frag_rate`, `frag_amount`: chỉ khi có `q_cpu` và `gamma`; mean_m 1[0 < θ − U < q_cpu]
        và mean_m Γ(θ − U) với θ = `theta_metric[0]` (80, cố định).
      * `sla_num`, `sla_den`: theo bin đến, Σ_j (giây overload / giây chạy) và số instance
        đã đặt có duration > 0.
      * `rej_num`, `rej_den`: số reject và số instance đã có kết cục (placed + rejected).
      * `wait_num`, `wait_den`: Σ waited_bins (bin) và số instance đã đặt.

    Args:
        res: Kết quả `simulate`.
        measure: `(k_lo, k_hi)` half-open, bin tuyệt đối, đã loại warm-up.
        q_cpu: median r_cpu (%) trên fit (`wa.data.stats_fit.q_cpu`).
        gamma: Bảng Γ (§5.3).

    Returns:
        Dict các chuỗi theo bin.

    Raises:
        ValueError: `measure` ngoài phạm vi, hoặc chỉ cho một trong `q_cpu`/`gamma`.
    """
    k_lo, k_hi = _check_measure(res, measure)
    if (q_cpu is None) != (gamma is None):
        raise ValueError("q_cpu và gamma phải được cung cấp cùng nhau")
    cfg = get_config()
    bin_s = float(cfg["bin_s"])
    theta_fixed = float(cfg["theta_metric"][0])  # ngưỡng đo cố định, không phải ngưỡng scheduler
    u_cpu = res.U_cpu[:, k_lo:k_hi]
    u_mem = res.U_mem[:, k_lo:k_hi]
    n_meas = k_hi - k_lo

    out: dict[str, np.ndarray] = {}
    for th in cfg["theta_metric"]:
        out[f"overload_{int(th)}"] = (u_cpu > float(th)).mean(axis=0)
    out["overload_mem95"] = (u_mem > float(cfg["theta_mem"])).mean(axis=0)
    out["util_cpu"] = np.minimum(u_cpu, 100.0).mean(axis=0)
    out["util_mem"] = np.minimum(u_mem, 100.0).mean(axis=0)
    out["imbalance"] = u_cpu.std(axis=0, ddof=0)
    if q_cpu is not None and gamma is not None:
        head = theta_fixed - u_cpu  # headroom tới ngưỡng (điểm %)
        out["frag_rate"] = ((head > 0) & (head < q_cpu)).mean(axis=0)
        out["frag_amount"] = gamma.gamma(head).mean(axis=0)

    # Metric theo instance, gán vào bin đến.
    in_meas = (res.k_arrival >= k_lo) & (res.k_arrival < k_hi)
    placed = in_meas & (res.m >= 0)
    rejected = in_meas & res.rejected  # queued_at_end không thuộc placed lẫn rejected
    arr = res.k_arrival - k_lo

    def per_bin(mask: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(arr[mask], None if w is None else w[mask], minlength=n_meas).astype(
            np.float64
        )

    # Cắt end về hết run (K·bin_s) để tử số (_bad_time đã cắt) và mẫu số cùng khoảng thời gian.
    run_end = res.U_cpu.shape[1] * bin_s
    end_c = np.minimum(res.end_eff, run_end)
    dur = end_c - res.start_eff
    sla_mask = placed & (dur > 0)
    frac = np.zeros(len(res.m))
    if sla_mask.any():
        bad = res.U_cpu > theta_fixed
        sec = _bad_time(bad, res.m[sla_mask], res.start_eff[sla_mask], end_c[sla_mask], bin_s)
        frac[sla_mask] = sec / dur[sla_mask]
    out["sla_num"] = per_bin(sla_mask, frac)
    out["sla_den"] = per_bin(sla_mask)
    out["rej_num"] = per_bin(rejected)
    out["rej_den"] = per_bin(placed) + per_bin(rejected)
    out["wait_num"] = per_bin(placed, res.waited_bins.astype(np.float64))
    out["wait_den"] = per_bin(placed)
    return out


def _safe_ratio(num: float, den: float) -> float:
    """Tỉ số num / den, NaN khi mẫu số bằng 0 (không có instance nào để đo)."""
    return float(num / den) if den > 0 else float("nan")


def compute_metrics(
    res: SimResult, q_cpu: float, gamma: GammaTable, measure: tuple[int, int]
) -> dict[str, float]:
    """Bảng metric scheduling của một run trên đoạn đo (Spec §6.4).

    Công thức (K = số bin đo, N = số máy, J = instance đã có kết cục):
      overload_θ = (1/NK) Σ 1[U_cpu > θ];  overload_mem95 = (1/NK) Σ 1[U_mem > 95]
      sla_time   = (1/J_placed) Σ_j (Σ_k ov_jk·1[U_cpu(m_j,k) > 80]) / (Σ_k ov_jk), duration > 0
      rejection  = #reject / J;  mean_wait = trung bình số bin chờ của instance đã đặt
      util       = (1/NK) Σ min(U, 100);  imbalance = (1/K) Σ_k std_m(U_cpu), ddof = 0
      frag_rate  = (1/NK) Σ 1[0 < 80 − U < q_cpu];  frag_amount = (1/NK) Σ Γ(80 − U)
      frac_U_over_100 = (1/NK) Σ 1[U_cpu > 100]
    Đơn vị: overload/sla/rejection/frag_rate/frac_U_over_100 là tỉ lệ [0, 1]; util, imbalance,
    frag_amount là điểm %; mean_wait là bin; latency là µs/quyết định. Xem quy ước instance
    `queued_at_end` ở docstring module.

    Args:
        res: Kết quả `simulate`.
        q_cpu: median r_cpu (%) trên fit.
        gamma: Bảng Γ (§5.3).
        measure: `(k_lo, k_hi)` half-open, bin tuyệt đối đã loại warm-up.

    Returns:
        Dict gồm `overload_80`, `overload_90`, `overload_mem95`, `sla_time`, `rejection`,
        `mean_wait`, `util_cpu`, `util_mem`, `imbalance`, `frag_rate`, `frag_amount`,
        `frac_U_over_100`, `latency_p50_us`, `latency_p99_us`, cùng các số đếm `n_placed`,
        `n_rejected`, `n_queued_end`. Metric không xác định (mẫu số 0) là NaN.

    Raises:
        ValueError: `measure` ngoài phạm vi.
    """
    k_lo, k_hi = _check_measure(res, measure)
    s = per_bin_series(res, (k_lo, k_hi), q_cpu, gamma)
    out: dict[str, float] = {k: float(v.mean()) for k, v in s.items() if k not in _RATIO_KEYS}
    for name, (num, den) in RATIO_METRICS.items():
        out[name] = _safe_ratio(s[num].sum(), s[den].sum())
    out["frac_U_over_100"] = float((res.U_cpu[:, k_lo:k_hi] > 100.0).mean())
    lat = res.latency_us
    if res.latency_k is not None:  # chỉ các lần gọi trong đoạn đo, loại warm-up
        lat = lat[(res.latency_k >= k_lo) & (res.latency_k < k_hi)]
    if lat.size:
        p50, p99 = np.percentile(lat, _LATENCY_PCT)
    else:
        p50 = p99 = float("nan")
    out["latency_p50_us"] = float(p50)
    out["latency_p99_us"] = float(p99)
    in_meas = (res.k_arrival >= k_lo) & (res.k_arrival < k_hi)
    out["n_placed"] = int((in_meas & (res.m >= 0)).sum())
    out["n_rejected"] = int((in_meas & res.rejected).sum())
    out["n_queued_end"] = int((in_meas & res.queued_at_end).sum())
    return out


def or_calibration(
    res: SimResult, horizon_bins: int = 6, measure: tuple[int, int] | None = None
) -> pd.DataFrame:
    """Calibration của OR dự báo: OR trung bình so với tỉ lệ overload thực (Spec §6.4).

    Mỗi quyết định (j, k, m, OR) được xếp vào khoảng OR rộng 0,1 (OR = 1 vào khoảng cuối).
    "Overload thực" = máy m được chọn có U_cpu > `theta_metric[0]` (80, cố định) ở ít nhất một
    bin trong
    k..k+horizon_bins−1. Quyết định có cửa sổ vượt quá bin cuối của U, hoặc có OR không hữu
    hạn (policy không có OR), bị loại vì chưa quan sát đủ.

    Args:
        res: Kết quả `simulate` chạy với `record_decisions=True`.
        horizon_bins: Độ dài cửa sổ (bin); mặc định 6.
        measure: Nếu có, chỉ giữ quyết định có bin k trong `[k_lo, k_hi)`.

    Returns:
        DataFrame 10 dòng, cột `bin_lo`, `bin_hi`, `n`, `mean_or`, `overload_rate`; khoảng
        không có quyết định thì `mean_or`, `overload_rate` là NaN.
    """
    if horizon_bins < 1:
        raise ValueError(f"horizon_bins phải >= 1, nhận {horizon_bins}")
    theta = float(get_config()["theta_metric"][0])
    dec = res.decisions
    n_k = res.U_cpu.shape[1]
    k = dec["k"].to_numpy(np.int64)
    keep = np.isfinite(dec["or_"].to_numpy(np.float64)) & (k + horizon_bins <= n_k)
    if measure is not None:
        keep &= (k >= measure[0]) & (k < measure[1])
    k, m = k[keep], dec["m"].to_numpy(np.int64)[keep]
    or_ = dec["or_"].to_numpy(np.float64)[keep]

    bad = res.U_cpu > theta
    cum = np.concatenate([np.zeros((bad.shape[0], 1)), np.cumsum(bad, axis=1)], axis=1)
    hit = (cum[m, k + horizon_bins] - cum[m, k]) > 0  # có bin overload trong k..k+h−1
    idx = np.clip(np.floor(or_ / _OR_BIN_WIDTH).astype(np.int64), 0, _N_OR_BINS - 1)
    rows = []
    for b in range(_N_OR_BINS):
        sel = idx == b
        n_b = int(sel.sum())
        rows.append(
            {
                "bin_lo": b * _OR_BIN_WIDTH,
                "bin_hi": (b + 1) * _OR_BIN_WIDTH,
                "n": n_b,
                "mean_or": float(or_[sel].mean()) if n_b else float("nan"),
                "overload_rate": float(hit[sel].mean()) if n_b else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def compare_policies(
    sa: dict[str, np.ndarray],
    sb: dict[str, np.ndarray],
    block: int,
    n_boot: int,
    seed: int,
    sens_blocks: Sequence[int],
) -> dict[str, dict]:
    """So sánh hai scheduler A, B bằng circular block bootstrap (Spec §6.4, D16).

    Với metric theo bin: d_k = metric^A_k − metric^B_k, CI 95% của mean(d) bằng
    `circular_block_bootstrap`. Với metric theo instance (`RATIO_METRICS`): chênh lệch tỉ số
    Σnum_A/Σden_A − Σnum_B/Σden_B, resample cùng block cho A và B (dạng tỉ số). Sensitivity:
    lặp lại với mỗi block trong `sens_blocks` (spec: 6 và 36 bin). "A tốt hơn B" khi CI nằm
    hẳn về phía có lợi (người gọi diễn giải theo chiều của metric).

    Args:
        sa: Chuỗi theo bin của A (đầu ra `per_bin_series`, thường đã lấy trung bình qua seed
            cho metric theo bin và cộng qua seed cho tử/mẫu số), mỗi mảng shape `(K,)`.
        sb: Tương tự cho B, cùng K.
        block: Độ dài block (bin), spec 12.
        n_boot: Số lần bootstrap, spec 10000.
        seed: Seed bootstrap.
        sens_blocks: Các độ dài block cho sensitivity.

    Returns:
        Dict metric -> `{"mean_a", "mean_b", "diff", "ci": (lo, hi), "sens": {block: (lo, hi)}}`
        cho mọi metric có mặt ở cả hai phía.

    Raises:
        ValueError: Hai phía lệch độ dài chuỗi, hoặc không có metric chung.
    """
    out: dict[str, dict] = {}
    blocks = [int(b) for b in sens_blocks]

    for key in sa:
        if key in _RATIO_KEYS or key not in sb:
            continue
        a, b = np.asarray(sa[key], np.float64), np.asarray(sb[key], np.float64)
        if a.shape != b.shape:
            raise ValueError(f"Chuỗi '{key}' lệch shape: {a.shape} và {b.shape}")
        d = a - b
        out[key] = {
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "diff": float(d.mean()),
            "ci": circular_block_bootstrap(d, block, n_boot, seed),
            "sens": {bl: circular_block_bootstrap(d, bl, n_boot, seed) for bl in blocks},
        }
    for name, (num, den) in RATIO_METRICS.items():
        if not all(k in s for s in (sa, sb) for k in (num, den)):
            continue
        na, da = np.asarray(sa[num], np.float64), np.asarray(sa[den], np.float64)
        nb, db = np.asarray(sb[num], np.float64), np.asarray(sb[den], np.float64)
        if not (na.shape == da.shape == nb.shape == db.shape):
            raise ValueError(f"Chuỗi tử/mẫu số của '{name}' lệch shape")
        ra, rb = _safe_ratio(na.sum(), da.sum()), _safe_ratio(nb.sum(), db.sum())

        ci = partial(paired_ratio_cbb, na, da, nb, db, n_boot=n_boot, seed=seed)

        out[name] = {
            "mean_a": ra,
            "mean_b": rb,
            "diff": ra - rb,
            "ci": ci(block),
            "sens": {bl: ci(bl) for bl in blocks},
        }
    if not out:
        raise ValueError("Không có metric chung giữa hai bên")
    return out
