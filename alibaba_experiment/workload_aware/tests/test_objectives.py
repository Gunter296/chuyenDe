from __future__ import annotations

import numpy as np
import pytest

from wa.config import get_config
from wa.data.stats_fit import GammaTable
from wa.data.survival import KaplanMeier, expected_overlap_ref
from wa.sched.objectives import (
    expected_overlap,
    frag_delta,
    frag_delta_ref,
    gaussian_overload_risk,
    gaussian_overload_risk_ref,
    imbalance,
    imbalance_ref,
    joint_overload_risk,
    joint_overload_risk_ref,
    max_h_overload_risk,
    max_h_overload_risk_ref,
)

CFG = get_config()
THETA = float(CFG["theta_cpu"])
EPS = float(CFG["moms"]["eps"])
S_FLOOR = float(CFG["moms"]["s_floor"])


def test_or_joint_vs_max() -> None:
    a = np.array([[78.0, 70.0, 70.0]])
    eps = np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 11.0], [0.0, 0.0, 0.0]])
    for f in (joint_overload_risk, joint_overload_risk_ref):
        assert f(a, eps, THETA)[0] == pytest.approx(2 / 3)
    for f in (max_h_overload_risk, max_h_overload_risk_ref):
        assert f(a, eps, THETA)[0] == pytest.approx(1 / 3)


def test_or_perfect() -> None:
    a = np.array([[79.0, 80.0, 70.0], [70.0, 70.0, 80.5], [80.0, 80.0, 80.0]])
    eps = np.zeros((4, 3))
    expect = (a > THETA).any(axis=1).astype(np.float64)
    np.testing.assert_array_equal(joint_overload_risk(a, eps, THETA), expect)
    np.testing.assert_array_equal(joint_overload_risk_ref(a, eps, THETA), expect)


def test_gaussian_sign() -> None:
    sigma = np.array([2.0, 3.0, 4.0])
    zero = np.zeros(3)
    a_hi = np.array([[81.0, 81.0, 81.0]])
    a_lo = np.array([[70.0, 70.0, 70.0]])
    for f in (gaussian_overload_risk, gaussian_overload_risk_ref):
        assert f(a_hi, zero, sigma, THETA, EPS)[0] > 0.5
        base = f(a_lo, zero, sigma, THETA, EPS)[0]
        up = f(a_lo, np.array([1.0, 2.0, 3.0]), sigma, THETA, EPS)[0]
        assert up > base
    # sigma = 0 (Perfect-B): suy biến về 1[∃h: a > θ], không chia cho 0.
    r = gaussian_overload_risk(a_hi, zero, zero, THETA, EPS)
    assert r[0] == pytest.approx(1.0)
    assert np.isfinite(gaussian_overload_risk(a_lo, zero, zero, THETA, EPS)).all()


def test_imbalance_signed() -> None:
    base1 = np.array([50.0, 60.0, 70.0])
    a1 = np.array([55.0, 60.0, 70.0])
    feas = np.ones(3, dtype=np.bool_)
    expect = np.array([-0.05, 0.0, 0.10])
    np.testing.assert_allclose(imbalance(a1, base1, feas), expect, atol=1e-12)
    np.testing.assert_allclose(imbalance_ref(a1, base1, feas), expect, atol=1e-12)
    # Trung bình chỉ lấy trên Feasible: bỏ máy 2 -> ā₁ = 55.
    feas2 = np.array([True, True, False])
    np.testing.assert_allclose(imbalance(a1, base1, feas2), (a1 - 55.0) / 100, atol=1e-12)
    with pytest.raises(ValueError):
        imbalance_ref(a1, base1, np.zeros(3, dtype=np.bool_))


def test_frag_delta() -> None:
    g_x, g_p = GammaTable.from_requests(np.array([1.0, 2.0, 3.0])).arrays()
    base1 = np.array([77.5])
    a1 = np.array([78.5])
    expect = (1.5 * 2 / 3 - 2.5 * 1 / 3) / 100
    assert frag_delta(a1, base1, THETA, g_x, g_p)[0] == pytest.approx(expect, abs=1e-15)
    assert frag_delta_ref(a1, base1, THETA, g_x, g_p)[0] == pytest.approx(expect, abs=1e-15)


def _random_km(rng: np.random.Generator) -> KaplanMeier:
    n = int(rng.integers(5, 60))
    dur = np.round(rng.exponential(400.0, n)) * rng.integers(0, 2, n)  # có atom 0
    obs = rng.random(n) < 0.8
    grp = rng.integers(0, 3, n)
    return KaplanMeier().fit(dur, obs, grp, min_count=int(rng.integers(1, 20)))


def test_numba_matches_ref() -> None:
    rng = np.random.default_rng(123)
    for _ in range(100):
        m, n, h = int(rng.integers(1, 30)), int(rng.integers(1, 40)), 3
        a = rng.uniform(50, 100, (m, h))
        eps = rng.normal(0, 8, (n, h))
        theta = float(rng.uniform(70, 90))
        np.testing.assert_allclose(
            joint_overload_risk(a, eps, theta), joint_overload_risk_ref(a, eps, theta), atol=1e-12
        )
        np.testing.assert_allclose(
            max_h_overload_risk(a, eps, theta), max_h_overload_risk_ref(a, eps, theta), atol=1e-12
        )
        mu, sigma = rng.normal(0, 2, h), rng.uniform(0, 5, h)
        np.testing.assert_allclose(
            gaussian_overload_risk(a, mu, sigma, theta, EPS),
            gaussian_overload_risk_ref(a, mu, sigma, theta, EPS),
            atol=1e-12,
        )
        base1 = rng.uniform(0, 90, m)
        a1 = base1 + rng.uniform(0, 5, m)
        feas = rng.random(m) < 0.7
        feas[0] = True
        np.testing.assert_allclose(
            imbalance(a1, base1, feas), imbalance_ref(a1, base1, feas), atol=1e-12
        )
        g_x, g_p = GammaTable.from_requests(rng.uniform(0, 10, int(rng.integers(1, 50)))).arrays()
        np.testing.assert_allclose(
            frag_delta(a1, base1, theta, g_x, g_p),
            frag_delta_ref(a1, base1, theta, g_x, g_p),
            atol=1e-12,
        )
        km = _random_km(rng)
        times, surv, lens = km.arrays()
        tau = int(rng.integers(0, times.shape[0]))
        t = float(rng.uniform(0, 3000))
        elapsed = 0.0 if rng.random() < 0.3 else float(rng.uniform(0, 1500))
        b = int(t // 300) + int(rng.integers(0, 4))
        b0, b1 = 300.0 * b, 300.0 * (b + 1)
        got = expected_overlap(times, surv, lens, tau, elapsed, t, b0, b1)
        ref = expected_overlap_ref(times[tau], surv[tau], elapsed, t, b0, b1, S_FLOOR)
        assert abs(got - ref) < 1e-12


def test_expected_overlap_zero_atom_new_arrival() -> None:
    # Quyết định người dùng 2026-11-29: instance mới (e = 0) dùng mẫu số S(0⁻) = 1.
    km = KaplanMeier().fit(np.array([0.0, 0.0, 10.0, 10.0]), np.ones(4, bool), np.zeros(4, int), 1)
    times, surv, lens = km.arrays()
    tau = km.row(0)
    c = expected_overlap(times, surv, lens, tau, 0.0, 0.0, 0.0, 300.0)
    assert c == pytest.approx(5 / 300)
    ref = expected_overlap_ref(times[tau], surv[tau], 0.0, 0.0, 0.0, 300.0)
    assert abs(c - ref) < 1e-12
    # Đang chạy 5 s: điều kiện theo S(5) -> còn 5 s.
    c_run = expected_overlap(times, surv, lens, tau, 5.0, 0.0, 0.0, 300.0)
    assert c_run == pytest.approx(5 / 300)


def test_expected_overlap_s_floor_and_past_bin() -> None:
    km = KaplanMeier().fit(np.array([10.0, 20.0]), np.ones(2, bool), np.zeros(2, int), 1)
    times, surv, lens = km.arrays()
    tau = km.row(0)
    # Đã chạy lâu hơn mọi mẫu: S(e) = 0 < s_floor -> tỉ số = 1, còn chạy hết phần bin.
    assert expected_overlap(times, surv, lens, tau, 100.0, 150.0, 0.0, 300.0) == pytest.approx(0.5)
    # Bin đã qua: 0.
    assert expected_overlap(times, surv, lens, tau, 5.0, 400.0, 0.0, 300.0) == 0.0
