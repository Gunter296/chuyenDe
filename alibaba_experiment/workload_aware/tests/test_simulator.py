from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_policies import HS, TAU, W, make_ctx, make_fit_tables

from wa.config import get_config, load_config, split_bounds
from wa.data.workload import overlap_seconds
from wa.sched.policies import (
    MOMS,
    BestFit,
    FirstFit,
    FullOracleMOMS,
    LeastLoaded,
    RandomPolicy,
)
from wa.sim.simulator import accumulate_overlap, accumulate_overlap_ref, simulate
from wa.sim.stream import STREAM_COLS, load_stream

CFG = get_config()
BIN_S = int(CFG["bin_s"])
Q_MAX = int(CFG["moms"]["queue_max_bins"])
CORES = float(CFG["cpu_cores"])


def make_stream(rows: list[dict]) -> pd.DataFrame:
    base = {
        "censored": False,
        "task_type": 1,
        "r_cpu": 1.0,
        "r_mem": 1.0,
        "cpu_avg": CORES,
        "mem_avg": 1.0,
    }
    df = pd.DataFrame([{**base, **r} for r in rows])
    return df[STREAM_COLS].sort_values("start", kind="stable").reset_index(drop=True)


def all_policies() -> list:
    return [
        RandomPolicy(),
        FirstFit(),
        BestFit(),
        LeastLoaded(),
        MOMS(W, TAU),
        MOMS(W, TAU, "max"),
        MOMS(W, TAU, "gauss"),
        FullOracleMOMS(W, TAU),
    ]


def test_overlap_ground_truth(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    ctx = make_ctx(ft, np.zeros((2, len(HS))), np.zeros((2, 5)))
    stream = make_stream([{"start": 250, "end": 610}])
    res = simulate(FirstFit(), stream, ctx, (0, 5), record_decisions=False)
    assert res.m[0] == 0 and not res.rejected[0] and res.waited_bins[0] == 0
    np.testing.assert_allclose(res.U_cpu[0, :3], [50 / 300, 1.0, 10 / 300])
    np.testing.assert_allclose(res.U_cpu[0, 3:], 0.0)
    np.testing.assert_allclose(res.U_cpu[1], 0.0)
    np.testing.assert_allclose(res.U_mem[0, :3], [50 / 300, 1.0, 10 / 300])
    assert res.start_eff[0] == 250 and res.end_eff[0] == 610


def test_delay_shifts_load(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k_n = 8
    rows = [{"start": BIN_S * 2, "end": BIN_S * 2 + 450}]
    base = make_ctx(ft, np.zeros((1, len(HS))), np.full((1, k_n), 5.0))
    r0 = simulate(FirstFit(), make_stream(rows), base, (1, k_n), record_decisions=False)
    mem = np.zeros((1, k_n))
    mem[0, 2] = 100.0  # bin đến đầy MEM → chờ đúng 1 bin
    ctx = make_ctx(ft, np.zeros((1, len(HS))), np.full((1, k_n), 5.0), mem)
    r1 = simulate(FirstFit(), make_stream(rows), ctx, (1, k_n), record_decisions=False)
    assert r1.waited_bins[0] == 1 and r1.start_eff[0] == BIN_S * 3
    assert r1.end_eff[0] - r1.start_eff[0] == 450  # giữ nguyên duration thật
    np.testing.assert_allclose(r1.U_cpu[0, 1:], r0.U_cpu[0, :-1])
    # Đến giữa bin: d = t_đặt − s (giây chờ thật trong hàng đợi, Spec §6.2).
    r2 = simulate(
        FirstFit(), make_stream([{"start": BIN_S * 2 + 50, "end": BIN_S * 2 + 100}]), ctx,
        (1, k_n), record_decisions=False,
    )  # fmt: skip
    assert r2.start_eff[0] == BIN_S * 3 and r2.end_eff[0] == BIN_S * 3 + 50


def test_zero_duration_no_load(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k_n = 6
    mem = np.full((1, k_n), 40.0)
    b = np.full((1, k_n), 10.0)
    trace_end = int(CFG["trace_end_s"])
    rows = [
        # A: end = start, chiếm 50% MEM; B đến cùng t → completion của A xử lý trước.
        {"start": 400, "end": 400, "r_mem": 50.0},
        {"start": 400, "end": 400, "r_mem": 50.0},
        # Censored: end = trace_end_s (load_stream đã thay), chạy tới hết cửa sổ.
        {"start": 1000, "end": trace_end, "censored": True, "r_mem": 1.0},
    ]
    for pol in all_policies():
        ctx = make_ctx(ft, np.zeros((1, len(HS))), b.copy(), mem)
        res = simulate(pol, make_stream(rows), ctx, (1, k_n), record_decisions=True)
        assert (res.m == 0).all() and not res.rejected.any(), type(pol).__name__
        assert np.isfinite(res.U_cpu).all() and (res.U_cpu >= b).all()
        np.testing.assert_allclose(res.U_cpu[0, :3], b[0, :3])  # zero-duration: không tải
        np.testing.assert_allclose(res.U_cpu[0, 3], 10.0 + 200 / 300)
        np.testing.assert_allclose(res.U_cpu[0, 4:], 11.0)


def test_queue_then_reject(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k_n = 12
    k_a = 2
    mem = np.full((2, k_n), 100.0)
    stream = make_stream([{"start": BIN_S * k_a + 10, "end": BIN_S * k_a + 100}])
    for pol in all_policies():
        ctx = make_ctx(ft, np.zeros((2, len(HS))), np.zeros((2, k_n)), mem)
        # Cửa sổ dừng ở k_a + 4 (chưa tới lần thử k_a + 4): vẫn trong hàng đợi.
        r = simulate(pol, stream, ctx, (1, k_a + Q_MAX + 1), record_decisions=False)
        assert not r.rejected[0] and r.queued_at_end[0] and r.m[0] == -1
        ctx = make_ctx(ft, np.zeros((2, len(HS))), np.zeros((2, k_n)), mem)
        r = simulate(pol, stream, ctx, (1, k_n), record_decisions=False)
        assert r.rejected[0] and not r.queued_at_end[0] and r.m[0] == -1
        assert r.waited_bins[0] == Q_MAX
        # Thử lúc đến + Q_MAX lần thử lại; ở k_a + 4 reject trước khi thử.
        assert len(r.latency_us) == 1 + Q_MAX
        assert np.isnan(r.start_eff[0])
        np.testing.assert_allclose(r.U_cpu, 0.0)


def _two_in_one_bin(k: int) -> pd.DataFrame:
    """A: 30 % CPU trên [300k, 300k + 150); B: 30 % CPU trên [300k + 200, 300k + 290)."""
    t0 = BIN_S * k
    return make_stream(
        [
            {"start": t0, "end": t0 + 150, "r_cpu": 30.0, "cpu_avg": 30.0 * CORES},
            {"start": t0 + 200, "end": t0 + 290, "r_cpu": 30.0, "cpu_avg": 30.0 * CORES},
        ]
    )


def test_full_oracle_counts_completed_true_load(tmp_path: Path) -> None:
    # Repro của reviewer: B = 60, τ = 0, w = (1, 0, 0). U_k thật nếu đặt B = 60 + 15 + 9 = 84.
    ft = make_fit_tables(tmp_path)
    k, k_n = 2, 8
    ctx = make_ctx(ft, np.zeros((1, len(HS))), np.full((1, k_n), 60.0))
    r = simulate(FullOracleMOMS((1.0, 0.0, 0.0), 0.0), _two_in_one_bin(k), ctx, (1, k_n), True)
    assert r.m[0] == 0 and r.start_eff[0] == BIN_S * k
    # Oracle phải thấy 84 > 80 nên không đặt B trong bin k; bin sau 60 + 9 ≤ 80 → đặt.
    assert r.waited_bins[1] == 1 and r.start_eff[1] == BIN_S * (k + 1)
    assert (r.U_cpu[0, k] <= 80.0) and (r.decisions["k"].to_numpy() == [k, k + 1]).all()


def test_completion_keeps_realized_expected_load(tmp_path: Path) -> None:
    # MOMS (mọi duration fit = 150 s nên S(x) = 1[x < 150], ρ = 1). Đặt A tại 300k:
    # a_1 = 60 + 30·150/300 = 75 ≤ 80. A kết thúc ở 300k + 150: I_{m,1} giữ phần đã chạy 15,
    # nên B (đến 300k + 200) có a_1 = 60 + 15 + 30·100/300 = 85 > 80 → chờ; bản cũ (trừ hết)
    # cho 70 và đặt B ngay. Bin k + 1: base = 60, a_1 = 75 → đặt.
    ft = make_fit_tables(tmp_path, durations=np.full(10, 150.0))
    k, k_n = 2, 8
    ctx = make_ctx(ft, np.full((1, len(HS)), 60.0), np.full((1, k_n), 60.0))
    r = simulate(MOMS((1.0, 0.0, 0.0), 0.0), _two_in_one_bin(k), ctx, (1, k_n), True)
    assert r.m[0] == 0 and r.waited_bins[0] == 0
    assert r.waited_bins[1] == 1 and r.start_eff[1] == BIN_S * (k + 1)


def test_moms_or_infeasible_queues(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k_n = 10
    stream = make_stream([{"start": BIN_S * 2, "end": BIN_S * 2 + 10}])
    ctx = make_ctx(ft, np.full((2, len(HS)), 95.0), np.zeros((2, k_n)))
    r = simulate(MOMS(W, TAU), stream, ctx, (1, k_n), record_decisions=True)
    assert r.rejected[0] and r.waited_bins[0] == Q_MAX
    assert len(r.decisions) == 0
    ctx = make_ctx(ft, np.zeros((2, len(HS))), np.full((2, k_n), 95.0))
    r = simulate(FullOracleMOMS(W, TAU), stream, ctx, (1, k_n), record_decisions=True)
    assert r.rejected[0] and r.waited_bins[0] == Q_MAX


def test_same_rules_all_policies(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k_n = 14
    mem = np.zeros((3, k_n))
    mem[:, :5] = 100.0  # MEM đầy ở bin 0..4
    rows = [
        {"start": BIN_S * 1 + 5, "end": BIN_S * 1 + 50},  # reject tại bin 5
        {"start": BIN_S * 2 + 5, "end": BIN_S * 2 + 50},  # đặt tại bin 5, chờ 3
        {"start": BIN_S * 3 + 5, "end": BIN_S * 3 + 50},  # đặt tại bin 5, chờ 2
        {"start": BIN_S * 6 + 5, "end": BIN_S * 6 + 50},  # đặt ngay
    ]
    outs = {}
    for pol in all_policies():
        ctx = make_ctx(ft, np.full((3, len(HS)), 20.0), np.full((3, k_n), 20.0), mem)
        r = simulate(pol, make_stream(rows), ctx, (1, k_n), record_decisions=True)
        outs[type(pol).__name__ + getattr(pol, "or_mode", "")] = r
        np.testing.assert_array_equal(r.rejected, [True, False, False, False])
        np.testing.assert_array_equal(r.waited_bins, [Q_MAX, Q_MAX, 2, 0])
        np.testing.assert_array_equal(r.start_eff[1:], [BIN_S * 5, BIN_S * 5, BIN_S * 6 + 5])
    assert len(outs) == 8


def _leak_setup(tmp_path: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    n, k_n = 4, 16
    ft = make_fit_tables(tmp_path, durations=rng.uniform(0, 2000, 300))
    rows = []
    for _ in range(60):
        s = int(rng.integers(BIN_S, BIN_S * (k_n - 2)))
        d = int(rng.integers(0, 1500))
        rows.append(
            {
                "start": s,
                "end": s + d,
                "r_cpu": float(rng.uniform(0.5, 6)),
                "r_mem": float(rng.uniform(1, 20)),
                "cpu_avg": float(rng.uniform(10, 500)),
                "mem_avg": float(rng.uniform(1, 10)),
            }
        )
    stream = make_stream(rows)
    b_true = rng.uniform(30, 75, (n, k_n))
    bhat = rng.uniform(30, 75, (n, len(HS)))
    mem = rng.uniform(20, 60, (n, k_n))
    return ft, stream, b_true, bhat, mem


def _decisions(pol, ft, stream, b_true, bhat, mem) -> pd.DataFrame:
    ctx = make_ctx(ft, bhat, b_true, mem, seed=3)
    r = simulate(pol, stream, ctx, (1, b_true.shape[1]), record_decisions=True)
    return r.decisions


def test_no_future_leak(tmp_path: Path) -> None:
    ft, stream, b_true, bhat, mem = _leak_setup(tmp_path)
    kk = 7
    b_alt = b_true.copy()
    b_alt[:, kk:] = np.random.default_rng(9).uniform(0, 100, b_alt[:, kk:].shape)
    for pol_f in (
        RandomPolicy, FirstFit, BestFit, LeastLoaded, lambda: MOMS(W, TAU),
        lambda: MOMS(W, TAU, "gauss"), lambda: MOMS(W, TAU, "max"),
    ):  # fmt: skip
        d0 = _decisions(pol_f(), ft, stream, b_true, bhat, mem)
        d1 = _decisions(pol_f(), ft, stream, b_alt, bhat, mem)
        assert len(d0) > 0
        pd.testing.assert_frame_equal(
            d0[d0["k"] <= kk].reset_index(drop=True), d1[d1["k"] <= kk].reset_index(drop=True)
        )
    # Đối chứng: Full Oracle nhìn B thật tương lai nên quyết định đổi.
    b_alt2 = b_true.copy()
    b_alt2[:, kk:] = b_true[::-1, kk:]
    d0 = _decisions(FullOracleMOMS(W, TAU), ft, stream, b_true, bhat, mem)
    d1 = _decisions(FullOracleMOMS(W, TAU), ft, stream, b_alt2, bhat, mem)
    assert (
        not d0[d0["k"] <= kk]
        .reset_index(drop=True)
        .equals(d1[d1["k"] <= kk].reset_index(drop=True))
    )


def test_no_instance_truth_leak(tmp_path: Path) -> None:
    ft, stream, b_true, bhat, mem = _leak_setup(tmp_path, seed=1)
    alt = stream.copy()
    rng = np.random.default_rng(5)
    alt["cpu_avg"] = rng.uniform(0, 5000, len(alt))
    alt["mem_avg"] = rng.uniform(0, 50, len(alt))
    for pol_f in (
        RandomPolicy, FirstFit, BestFit, LeastLoaded, lambda: MOMS(W, TAU),
        lambda: MOMS(W, TAU, "gauss"),
    ):  # fmt: skip
        d0 = _decisions(pol_f(), ft, stream, b_true, bhat, mem)
        d1 = _decisions(pol_f(), ft, alt, b_true, bhat, mem)
        pd.testing.assert_frame_equal(d0, d1)


def test_decisions_and_latency(tmp_path: Path) -> None:
    ft, stream, b_true, bhat, mem = _leak_setup(tmp_path, seed=2)
    ctx = make_ctx(ft, bhat, b_true, mem)
    r = simulate(MOMS(W, TAU), stream, ctx, (1, b_true.shape[1]), record_decisions=True)
    placed = r.m >= 0
    assert list(r.decisions.columns) == ["j", "k", "m", "or_"]
    assert len(r.decisions) == placed.sum()
    assert (r.decisions["or_"] <= TAU).all()
    np.testing.assert_array_equal(r.m[r.decisions["j"].to_numpy()], r.decisions["m"])
    assert len(r.latency_us) >= placed.sum() and (r.latency_us > 0).all()
    assert r.U_cpu.shape == b_true.shape and (r.U_cpu >= b_true - 1e-12).all()
    # Tổng tải thêm = Σ cpu_avg/96 · duration/300 của instance đã đặt (cắt ở cuối K bin).
    t_max = BIN_S * b_true.shape[1]
    dur = (np.minimum(r.end_eff, t_max) - np.minimum(r.start_eff, t_max))[placed]
    expect = (stream["cpu_avg"].to_numpy()[placed] / CORES * dur / BIN_S).sum()
    assert (r.U_cpu - b_true).sum() == pytest.approx(expect)


def test_accumulate_overlap_matches_ref() -> None:
    rng = np.random.default_rng(0)
    n = 200
    m = rng.integers(-1, 5, n).astype(np.int64)
    s = rng.uniform(0, 3000, n)
    e = s + np.where(rng.random(n) < 0.2, 0.0, rng.uniform(0, 2000, n))
    val = rng.uniform(0, 3, n)
    got = accumulate_overlap(m, s, e, val, 5, 12, float(BIN_S))
    ref = accumulate_overlap_ref(m, s, e, val, 5, 12, float(BIN_S))
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    # Khớp định nghĩa ov của Task 3.
    k = 4
    ov = overlap_seconds(s, e, k, BIN_S) * val / BIN_S
    np.testing.assert_allclose(got[:, k], np.bincount(m[m >= 0], ov[m >= 0], minlength=5))


def test_load_stream(tmp_path: Path) -> None:
    cfg = load_config()
    cfg["cache_dir"] = tmp_path
    k0, k1 = split_bounds(int(cfg["n_bins"]))["cal"]
    wb = int(cfg["sim"]["warmup_bins"])
    starts = [
        BIN_S * (k0 - wb) - 1,  # trước warm-up: bỏ
        BIN_S * (k0 - wb),  # đầu warm-up: giữ
        BIN_S * k0 + 7,
        BIN_S * k0 + 3,
        BIN_S * k1 - 1,
        BIN_S * k1,  # sau đoạn: bỏ
    ]
    n = len(starts)
    inst = pd.DataFrame(
        {
            "machine_id": ["m"] * n,
            "job_name": ["j"] * n,
            "task_name": ["t"] * n,
            "task_type": np.arange(n),
            "start_time": starts,
            "end_time": [s + 5 for s in starts],
            "censored": [False] * n,
            "r_cpu": np.ones(n),
            "r_mem": np.ones(n),
            "cpu_avg": np.ones(n),
            "mem_avg": [1.0, 1.0, np.nan, 1.0, 1.0, 1.0],
            "instance_num": np.ones(n, dtype=np.int64),
        }
    )
    inst.loc[3, "end_time"] = 0
    inst.loc[3, "censored"] = True
    inst.to_parquet(tmp_path / "instances_all.parquet")
    out = load_stream(cfg, "cal")
    assert list(out.columns) == STREAM_COLS
    np.testing.assert_array_equal(out["task_type"], [1, 3, 2, 4])
    assert out["start"].is_monotonic_increasing
    assert out.loc[1, "censored"] and out.loc[1, "end"] == int(cfg["trace_end_s"])
    assert np.isfinite(out[["cpu_avg", "mem_avg"]].to_numpy()).all()
    half = load_stream(cfg, "cal", sample_p=0.5, seed=0)
    assert len(half) == 2 and set(half["task_type"]) <= {1, 2, 3, 4}
    pd.testing.assert_frame_equal(half, load_stream(cfg, "cal", sample_p=0.5, seed=0))
    with pytest.raises(ValueError):
        load_stream(cfg, "cal", sample_p=0.0)
    with pytest.raises(ValueError):
        load_stream(cfg, "bogus")


def test_latency_bin_recorded(tmp_path: Path) -> None:
    ft, stream, b_true, bhat, mem = _leak_setup(tmp_path, seed=2)
    ctx = make_ctx(ft, bhat, b_true, mem)
    r = simulate(FirstFit(), stream, ctx, (1, b_true.shape[1]), record_decisions=False)
    assert r.latency_k is not None and len(r.latency_k) == len(r.latency_us)
    assert r.latency_k.min() >= 1 and r.latency_k.max() < b_true.shape[1]
