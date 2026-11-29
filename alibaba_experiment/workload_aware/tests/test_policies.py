from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wa.config import get_config
from wa.data.stats_fit import GammaTable, load_fit_tables, save_fit_tables
from wa.data.survival import KaplanMeier
from wa.sched.policies import (
    MOMS,
    BestFit,
    FirstFit,
    FullOracleMOMS,
    InstanceView,
    LeastLoaded,
    RandomPolicy,
    SimContext,
)
from wa.sched.state import (
    ClusterState,
    OracleLoad,
    container_mem_req_matrix,
    instance_load,
    instance_load_ref,
)

CFG = get_config()
BIN_S = int(CFG["bin_s"])
HS = np.asarray(CFG["horizons"], dtype=np.int64)
THETA = float(CFG["theta_cpu"])
TAU = float(CFG["moms"]["tau_or"][1])
W = (1 / 3, 1 / 3, 1 / 3)


class StubProvider:
    """B̂ cố định theo machine (không phụ thuộc k), residual 0."""

    source = "stub"

    def __init__(self, bhat: np.ndarray, n_bins: int, eps: np.ndarray | None = None) -> None:
        self.horizons = HS
        self.n_bins = n_bins
        self.n_machines = bhat.shape[0]
        self._b = np.asarray(bhat, dtype=np.float64)
        self._eps = np.zeros((4, len(HS))) if eps is None else eps

    def background(self, k: int, idx: np.ndarray) -> np.ndarray:
        return self._b[np.asarray(idx)]

    def eps(self) -> np.ndarray:
        return self._eps

    def gauss_params(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(len(HS)), np.zeros(len(HS))


def make_fit_tables(tmp_path: Path, durations: np.ndarray | None = None) -> dict:
    """fit_tables qua save/load thật; mặc định S ≡ 1 trên mọi khoảng thời gian liên quan."""
    if durations is None:
        durations = np.full(10, 1e9)
    km = KaplanMeier().fit(
        durations, np.ones(len(durations), bool), np.ones(len(durations), np.int64), min_count=1
    )
    gamma = GammaTable.from_requests(np.array([0.5, 1.0, 2.0, 4.0]))
    path = tmp_path / "fit_tables.npz"
    save_fit_tables(path, km, {-1: 1.0, 1: 1.0}, gamma, 1.0, 0)
    return load_fit_tables(path)


def make_ctx(
    fit_tables: dict,
    bhat: np.ndarray,
    b_true: np.ndarray,
    mem: np.ndarray | None = None,
    seed: int = 0,
) -> SimContext:
    n, k = b_true.shape
    prov = StubProvider(bhat, k)
    return SimContext(
        provider=prov,
        eps=prov.eps(),
        fit_tables=fit_tables,
        B_true_cpu=b_true,
        B_true_mem=np.zeros((n, k)),
        container_mem_req=np.zeros((n, k)) if mem is None else mem,
        theta=THETA,
        rng=np.random.default_rng(seed),
    )


def make_state(ctx: SimContext, task_type, r_cpu, r_mem) -> ClusterState:
    n = ctx.B_true_cpu.shape[0]
    return ClusterState(
        np.arange(n),
        ctx.container_mem_req,
        ctx.fit_tables,
        task_type=np.asarray(task_type),
        r_cpu=np.asarray(r_cpu, dtype=np.float64),
        r_mem=np.asarray(r_mem, dtype=np.float64),
    )


def test_moms_avoids_predicted_overload(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k = 5
    bhat = np.repeat(np.array([[78.0], [55.0], [50.0]]), len(HS), axis=1)
    b_true = np.zeros((3, 10))
    b_true[:, k - 1] = [40.0, 55.0, 60.0]  # B_obs = B_{m,k−1}
    ctx = make_ctx(ft, bhat, b_true)
    state = make_state(ctx, [1], [10.0], [1.0])
    j = InstanceView(j=0, t=float(BIN_S * k), task_type=1, r_cpu=10.0, r_mem=1.0)
    moms = MOMS(W, TAU)
    m = moms.choose(j, state, k, j.t, ctx)
    assert m is not None and m != 0
    # a_{M1,1} = 78 + 10 > 80 → OR = 1 > τ; máy được chọn có OR = 0.
    assert moms.last_or == 0.0
    assert LeastLoaded().choose(j, state, k, j.t, ctx) == 0


def test_baselines_rules(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k = 3
    b_true = np.zeros((4, 6))
    b_true[:, k - 1] = [70.0, 75.0, 60.0, 50.0]
    mem = np.zeros((4, 6))
    mem[0, :] = 99.5  # M0 không khả thi về MEM
    ctx = make_ctx(ft, np.zeros((4, len(HS))), b_true, mem)
    state = make_state(ctx, [1], [4.0], [1.0])
    j = InstanceView(j=0, t=float(BIN_S * k), task_type=1, r_cpu=4.0, r_mem=1.0)
    assert FirstFit().choose(j, state, k, j.t, ctx) == 1
    # BF: θ − B − ρr = 80 − 75 − 4 = 1 ≥ 0 là nhỏ nhất (M0 bị lọc MEM).
    assert BestFit().choose(j, state, k, j.t, ctx) == 1
    assert LeastLoaded().choose(j, state, k, j.t, ctx) == 3
    for _ in range(20):
        assert RandomPolicy().choose(j, state, k, j.t, ctx) in (1, 2, 3)
    # BF không có máy nào ≥ 0 → như FF.
    b_true[:, k - 1] = 79.0
    assert BestFit().choose(j, state, k, j.t, ctx) == 1
    # Hoà → chỉ số nhỏ nhất.
    b_true[:, k - 1] = 10.0
    assert LeastLoaded().choose(j, state, k, j.t, ctx) == 1
    # MEM đầy ở mọi máy → None với mọi policy.
    mem[:, :] = 100.0
    pols = [RandomPolicy(), FirstFit(), BestFit(), LeastLoaded(), MOMS(W, TAU)]
    for p in pols:
        assert p.choose(j, state, k, j.t, ctx) is None


def test_moms_or_modes_and_oracle(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k = 4
    bhat = np.repeat(np.array([[85.0], [40.0]]), len(HS), axis=1)
    ctx = make_ctx(ft, bhat, np.full((2, 12), 30.0))
    state = make_state(ctx, [1], [2.0], [1.0])
    j = InstanceView(j=0, t=float(BIN_S * k), task_type=1, r_cpu=2.0, r_mem=1.0)
    for mode in ("joint", "max", "gauss"):
        assert MOMS(W, TAU, mode).choose(j, state, k, j.t, ctx) == 1
    with pytest.raises(ValueError):
        MOMS(W, TAU, "bogus")
    # Mọi OR > τ → None (vào hàng đợi).
    ctx.provider._b[:] = 95.0
    assert MOMS(W, TAU).choose(j, state, k, j.t, ctx) is None
    # Full Oracle dùng B thật (30) + tải thật, không dùng provider.
    ctx.oracle = OracleLoad(2, np.array([96.0]), np.array([300.0]))
    assert FullOracleMOMS(W, TAU).choose(j, state, k, j.t, ctx) is not None
    ctx.B_true_cpu[0, :] = 90.0
    assert FullOracleMOMS(W, TAU).choose(j, state, k, j.t, ctx) == 1


def test_I_update_rules(tmp_path: Path) -> None:  # noqa: N802 - ký hiệu I của spec
    rng = np.random.default_rng(0)
    ft = make_fit_tables(tmp_path, durations=rng.uniform(0, 3000, 400))
    ctx = make_ctx(ft, np.zeros((2, len(HS))), np.zeros((2, 20)))
    tt = [1, 1, 1]
    state = make_state(ctx, tt, [3.0, 5.0, 2.0], [1.0, 2.0, 4.0])
    k = 4
    state.begin_bin(k)
    c0 = state.new_load(0, BIN_S * k, k)
    state.place(0, 1, BIN_S * k, c0)
    i0 = state.I(k).copy()
    np.testing.assert_allclose(i0[1], c0)
    # Đặt j giữa bin: cộng contrib tính tại t.
    t = BIN_S * k + 120.0
    c1 = state.new_load(1, t, k)
    assert (c1 >= 0).all() and c1[0] > 0
    state.place(1, 1, t, c1)
    np.testing.assert_allclose(state.I(k)[1], i0[1] + c1)
    np.testing.assert_allclose(state.mem_req(k), [0.0, 3.0])
    # Kết thúc tại t_c trong bin k: phần đã lưu được thay bằng phần đã chạy thật
    # (h = 1: ρ r (t_c − max(300k, t_đặt)) / 300; h ≥ 2: 0), quyết định người dùng 2026-11-29.
    t_c = t + 80.0
    state.complete(1, t_c)
    realized = np.zeros(len(HS))
    realized[0] = 5.0 * 80.0 / BIN_S  # ρ = 1, r_cpu = 5
    np.testing.assert_allclose(state.I(k)[1], i0[1] + realized)
    np.testing.assert_allclose(state.I(k)[0], 0.0)
    np.testing.assert_allclose(state.mem_req(k), [0.0, 1.0])
    # Đầu bin k + 1: tính lại toàn bộ với t = 300(k + 1), e = t − start.
    state.begin_bin(k + 1)
    times, surv, lens = ft["km_times"], ft["km_surv"], ft["km_lens"]
    t1 = float(BIN_S * (k + 1))
    b0s = (k + HS).astype(np.float64) * BIN_S
    expect = instance_load_ref(
        times, surv, lens, np.array([1]), np.array([t1 - BIN_S * k]), np.array([3.0]), t1, b0s,
        float(BIN_S),
    )[0]  # fmt: skip
    np.testing.assert_allclose(state.I(k + 1)[1], expect)
    np.testing.assert_allclose(state.I(k + 1)[0], 0.0)
    # j0 (đặt từ bin k, r_cpu 3) kết thúc ở 300(k + 1) + 30: giữ 30 s đã chạy trong bin k + 1.
    state.complete(0, t1 + 30.0)
    np.testing.assert_allclose(state.I(k + 1)[1], [3.0 * 30.0 / BIN_S, 0.0, 0.0])
    np.testing.assert_allclose(state.mem_req(k + 1), 0.0, atol=1e-12)
    # Bin sau: không còn instance nào chạy → I = 0.
    state.begin_bin(k + 2)
    np.testing.assert_allclose(state.I(k + 2), 0.0)
    with pytest.raises(ValueError):
        state.complete(0, t1 + 40.0)


def test_oracle_complete_keeps_true_load() -> None:
    k = 3
    t0 = float(BIN_S * k)
    # j0: 30 % CPU (cpu_avg = 30·96) chạy [300k, 300k + 150).
    oracle = OracleLoad(1, np.array([30.0 * 96]), np.array([150.0]), cpu_cores=96)
    oracle.begin_bin(k)
    c = oracle.new_load(0, t0, k)
    np.testing.assert_allclose(c, [15.0, 0.0, 0.0])
    oracle.place(0, 0, t0, c)
    before = oracle.I(k).copy()
    # Oracle đã biết end thật: completion không làm mất phần ov/300 thật của bin k (§5.4).
    oracle.complete(0, t0 + 150.0)
    np.testing.assert_allclose(oracle.I(k), before)
    assert oracle.n_running == 0
    oracle.begin_bin(k + 1)
    np.testing.assert_allclose(oracle.I(k + 1), 0.0)


def test_moms_cache_tracks_provider(tmp_path: Path) -> None:
    ft = make_fit_tables(tmp_path)
    k = 4
    low = make_ctx(ft, np.zeros((2, len(HS))), np.zeros((2, 10)))
    high = make_ctx(ft, np.full((2, len(HS)), 90.0), np.zeros((2, 10)))
    state = make_state(low, [1], [1.0], [1.0])
    j = InstanceView(j=0, t=float(BIN_S * k), task_type=1, r_cpu=1.0, r_mem=1.0)
    moms = MOMS(W, TAU)
    assert moms.choose(j, state, k, j.t, low) == 0
    # Cùng state, cùng k nhưng provider khác: không được dùng B̂ cũ trong cache.
    assert moms.choose(j, state, k, j.t, high) is None


def test_instance_load_numba_matches_ref(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    ft = make_fit_tables(tmp_path, durations=rng.exponential(700.0, 500))
    times, surv, lens = ft["km_times"], ft["km_surv"], ft["km_lens"]
    n = 50
    rows = rng.integers(0, times.shape[0], n).astype(np.int64)
    elapsed = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0, 4000, n))
    rho_r = rng.uniform(0.1, 5, n)
    t = 3000.0 + 37.0
    b0s = (10 - 1 + HS).astype(np.float64) * BIN_S
    got = instance_load(times, surv, lens, rows, elapsed, rho_r, t, b0s, float(BIN_S))
    ref = instance_load_ref(times, surv, lens, rows, elapsed, rho_r, t, b0s, float(BIN_S))
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    assert ((got >= 0) & (got <= rho_r[:, None] + 1e-12)).all()


def test_container_mem_req_matrix() -> None:
    assign = pd.DataFrame(
        {
            "container_id": ["c1", "c2", "c3", "c4"],
            "machine_id": ["mA", "mA", "mB", "mZ"],
            "k_from": [0, 2, 1, 0],
            "k_to": [5, 4, 3, 5],
            "mem_size": [10.0, 5.0, 7.0, 99.0],
        }
    )
    out = container_mem_req_matrix(assign, ["mB", "mA"], 5)
    np.testing.assert_allclose(out[0], [0, 7, 7, 0, 0])
    np.testing.assert_allclose(out[1], [10, 10, 15, 15, 10])
