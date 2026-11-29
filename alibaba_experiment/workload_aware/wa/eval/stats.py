"""Kiểm định thống kê: Wilcoxon + HL CI, Diebold–Mariano, Holm, circular block bootstrap.

Forecasting (Spec §4.7, D17): Wilcoxon + HL-CI trên MAE từng máy, DM trên chuỗi chênh lệch loss
theo thời gian, Holm trong từng family. Scheduling (Spec §6.4, D16): circular block bootstrap
cho CI 95% của chênh lệch trung bình theo bin, và dạng tỉ số cho metric theo instance.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from scipy import stats as sps

from wa.config import get_config

logger = logging.getLogger(__name__)

# Mức ý nghĩa của mọi CI hai phía trong spec ("CI 95%"): alpha = 0.05, mỗi đuôi alpha / 2.
_ALPHA = 0.05
_CI_PCT = (100.0 * _ALPHA / 2, 100.0 * (1.0 - _ALPHA / 2))


def _as_finite_1d(x: np.ndarray, name: str) -> np.ndarray:
    """Ép về float64 1-D và kiểm tra hữu hạn.

    Args:
        x: Mảng đầu vào.
        name: Tên tham số, dùng trong thông báo lỗi.

    Returns:
        Mảng float64 shape `(n,)`.

    Raises:
        ValueError: Không phải 1-D, rỗng, hoặc có NaN/inf.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} phải là mảng 1-D không rỗng, nhận shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} có giá trị không hữu hạn (NaN/inf)")
    return arr


# ------------------------------------------------------------------ Wilcoxon + HL


def _signed_rank_cdf(n: int) -> np.ndarray:
    """CDF chính xác của thống kê signed-rank T+ dưới H0 (đối xứng quanh 0), n mẫu.

    T+ = tổng các hạng 1..n được chọn độc lập với xác suất 1/2, nên phân phối lấy bằng quy hoạch
    động: p_i[s] = (p_{i-1}[s] + p_{i-1}[s - i]) / 2. Hỗ trợ s = 0 .. n(n+1)/2.

    Args:
        n: Số cặp (không đơn vị).

    Returns:
        Mảng shape `(n(n+1)/2 + 1,)`, phần tử `s` là P(T+ <= s).
    """
    top = n * (n + 1) // 2
    pmf = np.zeros(top + 1)
    pmf[0] = 1.0
    for rank in range(1, n + 1):
        shifted = np.zeros_like(pmf)
        shifted[rank:] = pmf[:-rank]
        pmf = 0.5 * (pmf + shifted)
    return np.cumsum(pmf)


def wilcoxon_hl(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Wilcoxon signed-rank hai phía cho dữ liệu ghép cặp, kèm Hodges–Lehmann CI 95% (Spec §4.7).

    Đại lượng là median của chênh lệch `d = a - b`. p-value lấy từ `scipy.stats.wilcoxon`.
    HL-CI lấy từ các Walsh average W_ij = (d_i + d_j) / 2 với i <= j (N = n(n+1)/2 giá trị,
    sắp xếp tăng W_(1) <= ... <= W_(N)):
        k = max{k : P(T+ <= k) <= alpha/2},  CI = [W_(k+1), W_(N-k)]
    với P(T+ <= k) là CDF chính xác của signed-rank. Khi n quá nhỏ để có k hợp lệ (n <= 5), CI là
    toàn khoảng [W_(1), W_(N)] (độ phủ thực tế thấp hơn danh nghĩa, vẫn là CI bảo thủ nhất có thể).

    Args:
        a: MAE của model A theo từng máy (đơn vị %), shape `(n,)`.
        b: MAE của model B theo từng máy (đơn vị %), shape `(n,)`.

    Returns:
        `(p, hl_low, hl_high)`: p-value hai phía, cận dưới và cận trên của CI 95% của median
        `a - b` (đơn vị %). CI nằm hẳn dưới 0 nghĩa là A tốt hơn B. Mọi chênh lệch bằng 0 thì
        trả `(1.0, 0.0, 0.0)`.

    Raises:
        ValueError: Sai shape, rỗng, hoặc có giá trị không hữu hạn.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"a và b phải cùng shape, nhận {a.shape} và {b.shape}")
    d = _as_finite_1d(a - b, "a - b")
    if not d.any():
        return 1.0, 0.0, 0.0  # scipy cho p = 1 nhưng kèm cảnh báo chia 0; trả thẳng.
    p = float(sps.wilcoxon(d, alternative="two-sided").pvalue)

    n = d.size
    iu = np.triu_indices(n)  # i <= j: cả d_i + d_i (chính nó) cũng là một Walsh average
    walsh = np.sort((d[iu[0]] + d[iu[1]]) / 2.0)
    cdf = _signed_rank_cdf(n)
    k = max(int(np.searchsorted(cdf, _ALPHA / 2, side="right")) - 1, 0)
    return p, float(walsh[k]), float(walsh[walsh.size - 1 - k])


# --------------------------------------------------------------- Diebold–Mariano


def dm_test(d: np.ndarray, h: int) -> float:
    """Diebold–Mariano hai phía trên chuỗi chênh lệch loss `d_k`, HAC + hiệu chỉnh HLN (Spec §4.7).

    Công thức (n = số bin, dbar = mean(d), gamma_k = tự hiệp phương sai mẫu bậc k, chia n):
        V    = [gamma_0 + 2 * sum_{k=1}^{h-1} (1 - k/h) * gamma_k] / n   (Newey–West, Bartlett)
        DM   = dbar / sqrt(V)
        HLN  = sqrt((n + 1 - 2h + h(h-1)/n) / n)
        p    = 2 * P(t_{n-1} > |DM * HLN|)
    Với h = 1 kết quả trùng t-test một mẫu của `d`.

    Args:
        d: Chênh lệch loss trung bình cụm theo thời gian, shape `(n,)`, d_k = loss_A - loss_B.
        h: Horizon dự báo tính bằng bin (>= 1); HAC dùng lag h - 1.

    Returns:
        p-value hai phía trong [0, 1]. Phương sai bằng 0 (d hằng số, kể cả toàn 0) thì trả 1.0.

    Raises:
        ValueError: `h < 1`, d không hữu hạn/rỗng, hoặc chuỗi quá ngắn so với h (hệ số HLN
            không dương).
    """
    if h < 1:
        raise ValueError(f"h phải >= 1 (bin), nhận {h}")
    d = _as_finite_1d(d, "d")
    n = d.size
    hln_sq = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if n < 2 or hln_sq <= 0:
        raise ValueError(f"Chuỗi d quá ngắn (n = {n}) cho h = {h}: hiệu chỉnh HLN không xác định")
    if np.ptp(d) == 0.0:
        return (
            1.0  # Phương sai bằng 0: không có thông tin để kiểm định (ptp tránh sai số làm tròn).
        )

    dbar = d.mean()
    dc = d - dbar
    var_sum = float(dc @ dc) / n  # gamma_0
    for k in range(1, h):
        gamma_k = float(dc[k:] @ dc[:-k]) / n
        var_sum += 2.0 * (1.0 - k / h) * gamma_k
    var_dbar = var_sum / n
    if not np.isfinite(var_dbar) or var_dbar <= 0.0:
        return 1.0
    stat = dbar / np.sqrt(var_dbar) * np.sqrt(hln_sq)
    return float(2.0 * sps.t.sf(abs(stat), df=n - 1))


# -------------------------------------------------------------------------- Holm


def holm(pvals: Sequence[float]) -> list[float]:
    """Hiệu chỉnh Holm (step-down) cho một family p-value (Spec §4.7).

    Công thức: sắp p tăng dần p_(1) <= ... <= p_(m);
        adj_(i) = min(1, max_{j <= i} (m - j + 1) * p_(j))
    rồi trả về theo thứ tự ban đầu.

    Args:
        pvals: Các p-value gốc trong [0, 1] của một family.

    Returns:
        List p-value đã hiệu chỉnh, cùng độ dài và thứ tự với `pvals`. Rỗng thì trả rỗng.

    Raises:
        ValueError: Có p-value NaN hoặc ngoài [0, 1].
    """
    p = np.asarray(list(pvals), dtype=np.float64)
    if p.size == 0:
        return []
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("p-value phải nằm trong [0, 1] và hữu hạn")
    m = p.size
    order = np.argsort(p, kind="stable")
    scaled = (m - np.arange(m)) * p[order]
    adj_sorted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    out = np.empty(m)
    out[order] = adj_sorted
    return out.tolist()


# ------------------------------------------------------- circular block bootstrap


def _cbb_sums(x: np.ndarray, block: int, starts: np.ndarray) -> np.ndarray:
    """Tổng của chuỗi resample theo circular block bootstrap, cho từng lần bootstrap.

    Mỗi lần resample ghép `n_blocks = ceil(n / block)` block liên tiếp bắt đầu tại `starts`
    (chỉ số vòng: block vượt cuối chuỗi thì quay về đầu), rồi cắt còn đúng n phần tử, nên block
    cuối có thể ngắn hơn. Dùng tổng tích luỹ trên chuỗi nối vòng để không dựng ma trận chỉ số.

    Args:
        x: Chuỗi gốc, shape `(n,)`.
        block: Độ dài block (bin), 1 <= block <= n.
        starts: Điểm bắt đầu mỗi block, shape `(n_boot, n_blocks)`, giá trị trong `[0, n)`.

    Returns:
        Mảng shape `(n_boot,)`: tổng n phần tử của mỗi chuỗi resample.
    """
    n = x.size
    n_blocks = starts.shape[1]
    last_len = n - (n_blocks - 1) * block  # độ dài block cuối sau khi cắt, trong [1, block]
    csum = np.concatenate([[0.0], np.cumsum(np.resize(x, n + block))])  # np.resize lặp vòng
    full = csum[starts[:, :-1] + block] - csum[starts[:, :-1]]
    last = csum[starts[:, -1] + last_len] - csum[starts[:, -1]]
    return full.sum(axis=1) + last


def _cbb_starts(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """Sinh điểm bắt đầu block ngẫu nhiên đều trên `[0, n)`, shape `(n_boot, ceil(n/block))`."""
    n_blocks = -(-n // block)
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n_blocks))


def _resolve_cbb_params(n: int, block: int | None, n_boot: int | None) -> tuple[int, int]:
    """Điền mặc định từ config (`stats.block_len`, `stats.n_boot`) và kiểm tra hợp lệ."""
    cfg = get_config()["stats"]
    block = int(cfg["block_len"] if block is None else block)
    n_boot = int(cfg["n_boot"] if n_boot is None else n_boot)
    if block < 1 or block > n:
        raise ValueError(f"block phải trong [1, n = {n}] (bin), nhận {block}")
    if n_boot < 1:
        raise ValueError(f"n_boot phải >= 1, nhận {n_boot}")
    return block, n_boot


def circular_block_bootstrap(
    d: np.ndarray, block: int | None = None, n_boot: int | None = None, seed: int = 0
) -> tuple[float, float]:
    """CI 95% (percentile) của trung bình `d` bằng circular block bootstrap (Spec §6.4, D16).

    Block giữ cấu trúc tự tương quan theo thời gian; chỉ số quay vòng nên mọi bin có xác suất
    được chọn như nhau. Mỗi lần bootstrap: ghép các block, lấy trung bình; CI = phân vị 2,5 và
    97,5 của `n_boot` trung bình đó.

    Args:
        d: Chuỗi chênh lệch metric theo bin (A - B), shape `(n,)`.
        block: Độ dài block (bin); mặc định `stats.block_len` (12 bin = 1 giờ).
        n_boot: Số lần bootstrap; mặc định `stats.n_boot` (10000).
        seed: Seed của `numpy.random.default_rng`, để kết quả lặp lại được.

    Returns:
        `(lo, hi)`: cận dưới/trên CI 95% của mean (cùng đơn vị với `d`).

    Raises:
        ValueError: d không hữu hạn/rỗng, `block` ngoài `[1, n]`, hoặc `n_boot < 1`.
    """
    d = _as_finite_1d(d, "d")
    block, n_boot = _resolve_cbb_params(d.size, block, n_boot)
    sums = _cbb_sums(d, block, _cbb_starts(d.size, block, n_boot, seed))
    lo, hi = np.percentile(sums / d.size, _CI_PCT)
    return float(lo), float(hi)


def ratio_cbb(
    num: np.ndarray,
    den: np.ndarray,
    block: int | None = None,
    n_boot: int | None = None,
    seed: int = 0,
) -> tuple[float, float]:
    """CI 95% của tỉ số `sum(num) / sum(den)` bằng circular block bootstrap (Spec §6.4).

    Dùng cho metric theo instance (SLA, Rejection) đã gán vào bin đến: mỗi lần bootstrap chọn
    cùng các block cho cả tử và mẫu số, ratio = tổng tử số / tổng mẫu số trên các block được
    chọn. Lần resample có tổng mẫu số bằng 0 bị loại (tỉ số không xác định).

    Args:
        num: Tử số theo bin (ví dụ số instance vi phạm SLA), shape `(n,)`.
        den: Mẫu số theo bin (ví dụ số instance đến), shape `(n,)`, cùng bin với `num`.
        block: Độ dài block (bin); mặc định `stats.block_len`.
        n_boot: Số lần bootstrap; mặc định `stats.n_boot`.
        seed: Seed của `numpy.random.default_rng`.

    Returns:
        `(lo, hi)`: cận dưới/trên CI 95% của tỉ số.

    Raises:
        ValueError: Sai shape, không hữu hạn, tổng mẫu số bằng 0, hoặc tham số block/n_boot sai.
    """
    num = _as_finite_1d(num, "num")
    den = _as_finite_1d(den, "den")
    if num.shape != den.shape:
        raise ValueError(f"num và den phải cùng shape, nhận {num.shape} và {den.shape}")
    if den.sum() == 0.0:
        raise ValueError("Tổng mẫu số bằng 0: tỉ số không xác định")
    block, n_boot = _resolve_cbb_params(num.size, block, n_boot)
    starts = _cbb_starts(num.size, block, n_boot, seed)
    s_num = _cbb_sums(num, block, starts)
    s_den = _cbb_sums(den, block, starts)
    ok = s_den != 0.0
    if not ok.any():
        raise ValueError("Mọi lần resample đều có tổng mẫu số bằng 0: không tính được CI")
    if not ok.all():
        logger.warning("ratio_cbb: loại %d/%d lần resample có mẫu số bằng 0", (~ok).sum(), n_boot)
    lo, hi = np.percentile(s_num[ok] / s_den[ok], _CI_PCT)
    return float(lo), float(hi)


def paired_ratio_cbb(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    block: int | None = None,
    n_boot: int | None = None,
    seed: int = 0,
) -> tuple[float, float]:
    """CI 95% của chênh lệch hai tỉ số `Σnum_a/Σden_a − Σnum_b/Σden_b` bằng CBB (Spec §6.4).

    Dùng để so sánh hai scheduler trên metric theo instance (SLA, Rejection) đã gán vào bin
    đến. Mỗi lần bootstrap dùng **cùng các block** cho A và B (ghép cặp, giữ tương quan theo
    thời gian giữa hai scheduler), rồi lấy hiệu hai tỉ số. Lần resample có tổng mẫu số bằng 0
    ở A hoặc B bị loại (có cảnh báo).

    Args:
        num_a: Tử số theo bin của A, shape `(n,)`.
        den_a: Mẫu số theo bin của A, shape `(n,)`.
        num_b: Tử số theo bin của B, shape `(n,)`.
        den_b: Mẫu số theo bin của B, shape `(n,)`.
        block: Độ dài block (bin); mặc định `stats.block_len`.
        n_boot: Số lần bootstrap; mặc định `stats.n_boot`.
        seed: Seed của `numpy.random.default_rng`.

    Returns:
        `(lo, hi)`: cận dưới/trên CI 95% của hiệu hai tỉ số (A − B).

    Raises:
        ValueError: Sai shape, không hữu hạn, tổng mẫu số của A hoặc B bằng 0, hoặc tham số
            block/n_boot sai, hoặc mọi lần resample đều có mẫu số 0.
    """
    arrs = [
        _as_finite_1d(x, name)
        for x, name in ((num_a, "num_a"), (den_a, "den_a"), (num_b, "num_b"), (den_b, "den_b"))
    ]
    if len({a.shape for a in arrs}) != 1:
        raise ValueError(f"num/den của A và B phải cùng shape, nhận {[a.shape for a in arrs]}")
    if arrs[1].sum() == 0.0 or arrs[3].sum() == 0.0:
        raise ValueError("Tổng mẫu số bằng 0: tỉ số không xác định")
    block, n_boot = _resolve_cbb_params(arrs[0].size, block, n_boot)
    starts = _cbb_starts(arrs[0].size, block, n_boot, seed)
    s_na, s_da, s_nb, s_db = (_cbb_sums(a, block, starts) for a in arrs)
    ok = (s_da > 0) & (s_db > 0)
    if not ok.any():
        raise ValueError("Mọi lần resample đều có tổng mẫu số bằng 0: không tính được CI")
    if not ok.all():
        logger.warning(
            "paired_ratio_cbb: loại %d/%d lần resample có mẫu số bằng 0", (~ok).sum(), n_boot
        )
    lo, hi = np.percentile(s_na[ok] / s_da[ok] - s_nb[ok] / s_db[ok], _CI_PCT)
    return float(lo), float(hi)
