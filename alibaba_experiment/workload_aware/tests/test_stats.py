"""Test kiểm định thống kê: Wilcoxon+HL, Diebold–Mariano, Holm, circular block bootstrap."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import stats as sps

from wa.eval import stats as wst
from wa.eval.stats import (
    circular_block_bootstrap,
    dm_test,
    holm,
    ratio_cbb,
    wilcoxon_hl,
)

# --------------------------------------------------------------------------- Holm


def test_holm_known() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_matches_statsmodels() -> None:
    multipletests = pytest.importorskip("statsmodels.stats.multitest").multipletests
    rng = np.random.default_rng(1)
    for m in (1, 2, 5, 17):
        p = rng.uniform(0, 0.2, m)
        expected = multipletests(p, method="holm")[1]
        assert holm(p.tolist()) == pytest.approx(expected.tolist())


def test_holm_caps_at_one_and_keeps_order() -> None:
    out = holm([0.9, 0.5, 0.2])
    assert out == pytest.approx([1.0, 1.0, 0.6])
    assert holm([]) == []


def test_holm_rejects_invalid() -> None:
    with pytest.raises(ValueError, match="p-value"):
        holm([0.1, float("nan")])
    with pytest.raises(ValueError, match="p-value"):
        holm([1.5])


# ------------------------------------------------------------------ Diebold–Mariano


def test_dm_zero_variance() -> None:
    assert dm_test(np.zeros(50), h=3) == 1.0
    assert dm_test(np.full(50, 0.7), h=1) == 1.0  # phương sai 0 -> 1.0 theo brief


def test_dm_shift() -> None:
    rng = np.random.default_rng(0)
    d = rng.normal(1.0, 1.0, 400)
    assert dm_test(d, h=1) < 0.01
    assert dm_test(d, h=6) < 0.01


def test_dm_h1_equals_one_sample_t_test() -> None:
    """h = 1: HAC = phương sai mẫu (ddof 0), HLN đổi thành ddof 1 -> đúng t-test một mẫu."""
    rng = np.random.default_rng(2)
    d = rng.normal(0.1, 1.0, 60)
    assert dm_test(d, h=1) == pytest.approx(sps.ttest_1samp(d, 0.0).pvalue, rel=1e-10)


def test_dm_matches_statsmodels_hac() -> None:
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(3)
    n = 120
    e = rng.normal(size=n)
    d = 0.2 + e + 0.6 * np.r_[0.0, e[:-1]]  # tự tương quan để HAC có tác dụng
    for h in (1, 3, 6):
        fit = sm.OLS(d, np.ones(n)).fit(
            cov_type="HAC", cov_kwds={"maxlags": h - 1, "use_correction": False}
        )
        dm = float(fit.params[0] / fit.bse[0])
        hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        expected = 2 * sps.t.sf(abs(dm * hln), df=n - 1)
        assert dm_test(d, h=h) == pytest.approx(expected, rel=1e-8)


def test_dm_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="h"):
        dm_test(np.arange(10.0), h=0)
    with pytest.raises(ValueError, match="không hữu hạn"):
        dm_test(np.array([1.0, np.nan, 2.0, 3.0]), h=1)
    with pytest.raises(ValueError, match="quá ngắn"):
        dm_test(np.array([1.0, 2.0, 3.0]), h=3)


# ---------------------------------------------------------------- Wilcoxon + HL


def _hl_ci_bruteforce(d: np.ndarray) -> tuple[float, float]:
    """Tham chiếu: đếm trực tiếp 2^n tổ hợp dấu cho phân phối T+ (n nhỏ), alpha 0.05."""
    n = len(d)
    walsh = np.sort([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
    sums = np.array(
        [
            sum(r for r, s in zip(range(1, n + 1), bits, strict=True) if s)
            for bits in itertools.product([0, 1], repeat=n)
        ]
    )
    k = 0
    for cand in range(n * (n + 1) // 2 + 1):
        if (sums <= cand).mean() <= 0.025:
            k = cand
        else:
            break
    return float(walsh[k]), float(walsh[len(walsh) - 1 - k])


def test_hl_ci_matches_bruteforce_small_n() -> None:
    rng = np.random.default_rng(4)
    d = rng.normal(2.0, 1.0, 9)
    _, lo, hi = wilcoxon_hl(d, np.zeros(9))
    exp_lo, exp_hi = _hl_ci_bruteforce(d)
    assert (lo, hi) == pytest.approx((exp_lo, exp_hi))


def test_hl_ci_contains_shift() -> None:
    rng = np.random.default_rng(5)
    shift = 0.7
    a = rng.normal(0, 1, 200) + shift
    b = rng.normal(0, 1, 200)
    p, lo, hi = wilcoxon_hl(a, b)
    assert lo < shift < hi
    assert lo > 0  # CI nằm hẳn trên 0
    assert p < 0.001


def test_wilcoxon_p_matches_scipy() -> None:
    rng = np.random.default_rng(6)
    a, b = rng.normal(0.3, 1, 80), rng.normal(0, 1, 80)
    p, _, _ = wilcoxon_hl(a, b)
    assert p == pytest.approx(sps.wilcoxon(a - b).pvalue)


def test_hl_ci_coverage_close_to_nominal() -> None:
    rng = np.random.default_rng(7)
    hit = 0
    reps = 400
    for _ in range(reps):
        d = rng.normal(0.5, 1.0, 20)
        _, lo, hi = wilcoxon_hl(d, np.zeros(20))
        hit += lo <= 0.5 <= hi
    assert 0.92 <= hit / reps <= 0.98


def test_hl_ci_normal_approx_close_for_large_n() -> None:
    """n lớn: chỉ số cắt k xấp xỉ n(n+1)/4 - 1.96 sqrt(n(n+1)(2n+1)/24)."""
    rng = np.random.default_rng(8)
    n = 200
    d = rng.normal(0.4, 1.0, n)
    _, lo, hi = wilcoxon_hl(d, np.zeros(n))
    walsh = np.sort((d[:, None] + d[None, :])[np.triu_indices(n)] / 2)
    k = n * (n + 1) / 4 - 1.96 * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    assert lo == pytest.approx(walsh[int(round(k))], abs=0.02)
    assert hi == pytest.approx(walsh[len(walsh) - 1 - int(round(k))], abs=0.02)


def test_wilcoxon_hl_degenerate_and_errors() -> None:
    assert wilcoxon_hl(np.ones(10), np.ones(10)) == (1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="shape"):
        wilcoxon_hl(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="không hữu hạn"):
        wilcoxon_hl(np.array([1.0, np.nan]), np.array([0.0, 0.0]))


# ---------------------------------------------------------- circular block bootstrap


def _ar1(n: int, phi: float, mean: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x + mean


def test_cbb_covers_mean() -> None:
    d = _ar1(600, 0.5, 0.5, seed=11)
    lo, hi = circular_block_bootstrap(d, block=12, n_boot=2000, seed=0)
    assert lo < 0.5 < hi
    assert lo < d.mean() < hi


def test_cbb_wraps() -> None:
    """Block bắt đầu gần cuối chuỗi thì quay về đầu: start 4, block 3, n 5 -> idx 4, 0, 1."""
    d = np.arange(5.0)
    starts = np.array([[4, 0]])  # 2 block, block cuối cắt còn 2 phần tử: 4,0,1 | 0,1
    sums = wst._cbb_sums(d, block=3, starts=starts)
    assert sums.shape == (1,)
    assert sums[0] == pytest.approx(4 + 0 + 1 + 0 + 1)


def test_cbb_matches_naive_reference() -> None:
    rng = np.random.default_rng(12)
    d = rng.normal(size=37)  # n không chia hết cho block
    block, n_boot, seed = 6, 300, 5
    n = len(d)
    n_blocks = -(-n // block)
    starts = np.random.default_rng(seed).integers(0, n, size=(n_boot, n_blocks))
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts[b]])[:n]
        means[b] = d[idx].mean()
    exp = np.percentile(means, [2.5, 97.5])
    got = circular_block_bootstrap(d, block=block, n_boot=n_boot, seed=seed)
    assert got == pytest.approx(tuple(exp))


def test_cbb_reproducible_and_seed_sensitive() -> None:
    d = _ar1(100, 0.3, 0.0, seed=13)
    a = circular_block_bootstrap(d, 12, 500, 1)
    assert a == circular_block_bootstrap(d, 12, 500, 1)
    assert a != circular_block_bootstrap(d, 12, 500, 2)


def test_cbb_defaults_from_config() -> None:
    d = _ar1(80, 0.3, 0.0, seed=14)
    lo, hi = circular_block_bootstrap(d, seed=0)  # block 12, n_boot 10000 từ config
    assert lo < hi


def test_cbb_validation() -> None:
    d = np.arange(10.0)
    with pytest.raises(ValueError, match="block"):
        circular_block_bootstrap(d, block=0, n_boot=10, seed=0)
    with pytest.raises(ValueError, match="block"):
        circular_block_bootstrap(d, block=11, n_boot=10, seed=0)
    with pytest.raises(ValueError, match="không hữu hạn"):
        circular_block_bootstrap(np.array([1.0, np.nan, 2.0]), block=2, n_boot=10, seed=0)


def test_ratio_cbb_constant_ratio() -> None:
    rng = np.random.default_rng(15)
    den = rng.uniform(1, 5, 120)
    lo, hi = ratio_cbb(2.0 * den, den, block=12, n_boot=300, seed=0)
    assert lo == pytest.approx(2.0) and hi == pytest.approx(2.0)


def test_ratio_cbb_matches_naive_and_covers() -> None:
    rng = np.random.default_rng(16)
    n = 100
    den = rng.integers(1, 10, n).astype(float)
    num = rng.binomial(den.astype(int), 0.3).astype(float)
    block, n_boot, seed = 12, 400, 3
    n_blocks = -(-n // block)
    starts = np.random.default_rng(seed).integers(0, n, size=(n_boot, n_blocks))
    ratios = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts[b]])[:n]
        ratios[b] = num[idx].sum() / den[idx].sum()
    got = ratio_cbb(num, den, block=block, n_boot=n_boot, seed=seed)
    assert got == pytest.approx(tuple(np.percentile(ratios, [2.5, 97.5])))
    assert got[0] < num.sum() / den.sum() < got[1]


def test_ratio_cbb_rejects_zero_denominator() -> None:
    with pytest.raises(ValueError, match="mẫu số"):
        ratio_cbb(np.ones(20), np.zeros(20), block=4, n_boot=10, seed=0)
    with pytest.raises(ValueError, match="shape"):
        ratio_cbb(np.ones(20), np.ones(19), block=4, n_boot=10, seed=0)


def test_paired_ratio_cbb_constant_and_validation() -> None:
    from wa.eval.stats import paired_ratio_cbb

    n = 60
    lo, hi = paired_ratio_cbb(
        np.full(n, 1.0), np.full(n, 2.0), np.full(n, 0.5), np.full(n, 2.0), 12, 100, 0
    )
    assert lo == pytest.approx(0.25) and hi == pytest.approx(0.25)
    with pytest.raises(ValueError):
        paired_ratio_cbb(np.ones(n), np.ones(n), np.ones(n), np.ones(n - 1), 12, 100, 0)
    with pytest.raises(ValueError):
        paired_ratio_cbb(np.ones(n), np.zeros(n), np.ones(n), np.ones(n), 12, 100, 0)


def test_paired_ratio_cbb_equals_unpaired_when_b_constant() -> None:
    from wa.eval.stats import paired_ratio_cbb

    rng = np.random.default_rng(1)
    na, da = rng.random(80), rng.random(80) + 1.0
    nb, db = np.full(80, 3.0), np.full(80, 1.0)  # tỉ số B luôn bằng 3
    lo, hi = paired_ratio_cbb(na, da, nb, db, 12, 500, 0)
    r_lo, r_hi = ratio_cbb(na, da, 12, 500, 0)
    assert lo == pytest.approx(r_lo - 3.0) and hi == pytest.approx(r_hi - 3.0)
