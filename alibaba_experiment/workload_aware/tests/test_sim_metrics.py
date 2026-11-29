"""Test metric scheduling và calibration OR (Spec §6.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wa.config import get_config
from wa.data.stats_fit import GammaTable
from wa.sim.metrics import compare_policies, compute_metrics, or_calibration, per_bin_series
from wa.sim.simulator import DECISION_COLS, SimResult

CFG = get_config()
BIN_S = float(CFG["bin_s"])
GAMMA = GammaTable.from_requests(np.array([5.0, 10.0, 20.0]))


def make_res(
    u_cpu: np.ndarray,
    u_mem: np.ndarray | None = None,
    *,
    m: list[int] | None = None,
    start: list[float] | None = None,
    end: list[float] | None = None,
    k_arrival: list[int] | None = None,
    rejected: list[bool] | None = None,
    queued: list[bool] | None = None,
    waited: list[int] | None = None,
    decisions: pd.DataFrame | None = None,
    latency: list[float] | None = None,
) -> SimResult:
    n, n_k = u_cpu.shape
    n_j = len(m) if m is not None else (len(rejected) if rejected is not None else 0)
    m_a = np.array(m if m is not None else [-1] * n_j, dtype=np.int64)
    s = np.array(start if start is not None else [np.nan] * n_j, dtype=np.float64)
    e = np.array(end if end is not None else [np.nan] * n_j, dtype=np.float64)
    return SimResult(
        U_cpu=u_cpu,
        U_mem=np.zeros((n, n_k)) if u_mem is None else u_mem,
        m=m_a,
        start_eff=s,
        end_eff=e,
        waited_bins=np.array(waited if waited is not None else [0] * n_j, dtype=np.int64),
        rejected=np.array(rejected if rejected is not None else [False] * n_j, dtype=bool),
        k_arrival=np.array(k_arrival if k_arrival is not None else [0] * n_j, dtype=np.int64),
        queued_at_end=np.array(queued if queued is not None else [False] * n_j, dtype=bool),
        decisions=decisions
        if decisions is not None
        else pd.DataFrame({c: [] for c in DECISION_COLS}),
        latency_us=np.array(latency if latency is not None else [], dtype=np.float64),
        k_range=(0, n_k),
    )


def test_overload_known() -> None:
    u = np.full((2, 3), 10.0)
    u[1, 2] = 85.0  # đúng 1 ô > 80
    res = make_res(u)
    out = compute_metrics(res, 5.0, GAMMA, (0, 3))
    assert out["overload_80"] == pytest.approx(1 / 6)
    assert out["overload_90"] == 0.0
    # Warm-up bị loại: chỉ đo bin 0..1 thì không còn ô overload.
    assert compute_metrics(res, 5.0, GAMMA, (0, 2))["overload_80"] == 0.0


def test_sla_time_fraction() -> None:
    u = np.full((1, 2), 10.0)
    u[0, 1] = 90.0  # bin 1 overload
    # chạy 300 s: 150 s cuối bin 0 + 150 s đầu bin 1
    res = make_res(u, m=[0], start=[150.0], end=[450.0], k_arrival=[0])
    out = compute_metrics(res, 5.0, GAMMA, (0, 2))
    assert out["sla_time"] == pytest.approx(0.5)


def test_rejection_separate() -> None:
    u = np.full((1, 2), 90.0)  # mọi bin overload
    res = make_res(
        u,
        m=[0, -1, -1],
        start=[0.0, np.nan, np.nan],
        end=[300.0, np.nan, np.nan],
        rejected=[False, True, False],
        queued=[False, False, True],
        waited=[0, 3, 1],
    )
    out = compute_metrics(res, 5.0, GAMMA, (0, 2))
    assert out["sla_time"] == pytest.approx(1.0)  # chỉ instance đã đặt
    # queued_at_end không vào placed/rejected/mẫu số: 1 reject / (1 placed + 1 rejected)
    assert out["rejection"] == pytest.approx(0.5)
    assert out["mean_wait"] == 0.0  # trung bình trên instance được đặt
    assert out["n_queued_end"] == 1


def test_sla_skips_zero_duration() -> None:
    u = np.full((1, 2), 90.0)
    res = make_res(u, m=[0, 0], start=[10.0, 10.0], end=[10.0, 110.0], k_arrival=[0, 0])
    series = per_bin_series(res, (0, 2))
    assert series["sla_den"][0] == 1.0 and series["sla_num"][0] == pytest.approx(1.0)


def test_util_clip() -> None:
    u = np.array([[120.0, 40.0]])
    u_mem = np.array([[150.0, 50.0]])
    out = compute_metrics(make_res(u, u_mem), 5.0, GAMMA, (0, 2))
    assert out["util_cpu"] == pytest.approx(70.0)
    assert out["util_mem"] == pytest.approx(75.0)
    assert out["frac_U_over_100"] == pytest.approx(0.5)


def test_imbalance_ddof0_and_frag() -> None:
    u = np.array([[10.0, 78.0], [30.0, 70.0]])
    out = compute_metrics(make_res(u), 5.0, GAMMA, (0, 2))
    assert out["imbalance"] == pytest.approx((10.0 + 4.0) / 2)  # std ddof=0
    # headroom 80-U = 70, 50, 2, 10 ; q = 5 -> chỉ ô headroom 2 thuộc (0, 5)
    assert out["frag_rate"] == pytest.approx(1 / 4)
    exp = GAMMA.gamma(np.array([70.0, 50.0, 2.0, 10.0])).mean()
    assert out["frag_amount"] == pytest.approx(exp)


def test_latency_percentiles() -> None:
    res = make_res(np.zeros((1, 2)), latency=list(np.arange(1.0, 101.0)))
    out = compute_metrics(res, 5.0, GAMMA, (0, 2))
    assert out["latency_p50_us"] == pytest.approx(50.5)
    assert out["latency_p99_us"] == pytest.approx(np.percentile(np.arange(1.0, 101.0), 99))


def test_calibration_bins() -> None:
    u = np.full((2, 10), 10.0)
    u[0, 4] = 90.0  # máy 0 overload ở bin 4
    dec = pd.DataFrame(
        {
            "j": [0, 1, 2, 3],
            "k": [0, 0, 0, 0],
            "m": [0, 0, 1, 1],
            "or_": [0.05, 0.95, 0.07, 1.0],
        }
    )
    res = make_res(u, decisions=dec)
    df = or_calibration(res, horizon_bins=6)
    assert len(df) == 10
    first = df.iloc[0]
    assert first["n"] == 2 and first["mean_or"] == pytest.approx(0.06)
    assert first["overload_rate"] == pytest.approx(0.5)  # chỉ quyết định máy 0 (cửa sổ 0..5)
    last = df.iloc[9]
    assert last["n"] == 2 and last["overload_rate"] == pytest.approx(
        0.5
    )  # or_ = 1.0 vào khoảng cuối
    assert np.isnan(df.iloc[4]["mean_or"]) and df.iloc[4]["n"] == 0


def test_calibration_window_beyond_end_dropped() -> None:
    u = np.full((1, 4), 10.0)
    dec = pd.DataFrame({"j": [0], "k": [2], "m": [0], "or_": [0.5]})
    df = or_calibration(make_res(u, decisions=dec), horizon_bins=6)
    assert df["n"].sum() == 0


def test_compare_policies_ci_side() -> None:
    n = 120
    rng = np.random.default_rng(0)
    a = {"overload_80": 0.3 + 0.01 * rng.standard_normal(n)}
    b = {"overload_80": 0.1 + 0.01 * rng.standard_normal(n)}
    for s in (a, b):
        s["sla_num"] = np.full(n, 1.0)
        s["sla_den"] = np.full(n, 2.0)
    b["sla_num"] = np.full(n, 0.5)
    out = compare_policies(a, b, 12, 200, 0, [6, 36])
    ov = out["overload_80"]
    assert ov["diff"] == pytest.approx(0.2, abs=0.01)
    assert ov["ci"][0] > 0
    assert set(ov["sens"]) == {6, 36}
    sla = out["sla_time"]
    assert sla["diff"] == pytest.approx(0.5 - 0.25)
    assert sla["ci"][0] == pytest.approx(0.25) and sla["ci"][1] == pytest.approx(0.25)


def test_bad_measure_raises() -> None:
    with pytest.raises(ValueError):
        compute_metrics(make_res(np.zeros((1, 3))), 5.0, GAMMA, (2, 5))


def test_sla_duration_clipped_to_run_end() -> None:
    # Instance chạy [450, 3000) nhưng run chỉ có 2 bin (600 s): chỉ phần trong run được tính.
    u = np.full((1, 2), 10.0)
    u[0, 1] = 90.0
    res = make_res(u, m=[0], start=[450.0], end=[3000.0], k_arrival=[1])
    out = compute_metrics(res, 5.0, GAMMA, (0, 2))
    assert out["sla_time"] == pytest.approx(1.0)  # [450, 600) toàn bộ ở bin overload


def test_sla_threshold_fixed_not_policy_theta(monkeypatch: pytest.MonkeyPatch) -> None:
    from wa.config import get_config as gc

    cfg = dict(gc())
    cfg["theta_cpu"] = 95.0  # ngưỡng của scheduler thay đổi (robustness)
    monkeypatch.setattr("wa.sim.metrics.get_config", lambda: cfg)
    u = np.full((1, 2), 85.0)
    res = make_res(u, m=[0], start=[0.0], end=[600.0], k_arrival=[0])
    assert compute_metrics(res, 5.0, GAMMA, (0, 2))["sla_time"] == pytest.approx(1.0)


def test_latency_excludes_warmup() -> None:
    # M1 (review Task 12): chỉ các lần gọi trong đoạn đo (bin 1) được tính; bin 0 là warm-up.
    res = make_res(np.zeros((1, 2)), latency=[1000.0, 1000.0, 10.0, 20.0])
    res.latency_k = np.array([0, 0, 1, 1])
    out = compute_metrics(res, 1.0, GammaTable.from_requests(np.array([1.0])), (1, 2))
    assert out["latency_p50_us"] == pytest.approx(15.0)
