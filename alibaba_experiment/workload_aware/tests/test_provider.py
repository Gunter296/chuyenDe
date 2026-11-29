from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wa.config import load_config, split_bounds
from wa.sched.provider import ForecastProvider, NoisyProvider, Provider

N_BINS = 200
N_M = 5


@pytest.fixture()
def env(tmp_path: Path) -> dict:
    """Dự báo giả: y_hat[i, m, j, c] = origins[i] + 1000·m + j (dễ đọc ngược origin)."""
    cfg = load_config()
    cfg["n_bins"] = N_BINS
    cfg["results_dir"] = tmp_path
    hs = np.asarray(cfg["horizons"], dtype=np.int64)
    rng = np.random.default_rng(0)
    y_raw = rng.uniform(0, 100, (N_M, N_BINS, 2))
    mask = np.ones((N_M, N_BINS), dtype=np.int8)
    fit_end = split_bounds(N_BINS)["fit"][1]
    origins = np.arange(fit_end - 1, N_BINS - 1, dtype=np.int32)
    y_hat = (
        origins[:, None, None, None]
        + 1000.0 * np.arange(N_M)[None, :, None, None]
        + np.arange(len(hs))[None, None, :, None]
        + np.zeros((1, 1, 1, 2))
    )
    for name in ("naive", "gnn_gru"):
        d = tmp_path / "forecast" / name / "seed0"
        d.mkdir(parents=True)
        np.savez(
            d / "predictions.npz",
            y_hat=y_hat.astype(np.float32),
            origins=origins,
            machines=np.array([f"m_{i}" for i in range(N_M)]),
            horizons=hs.astype(np.int32),
        )
    return {"cfg": cfg, "y_raw": y_raw, "mask": mask, "hs": hs, "origins": origins}


def _prov(env: dict, source: str) -> ForecastProvider:
    return ForecastProvider(source, env["cfg"], 0, y_raw=env["y_raw"], mask=env["mask"])


def test_provider_uses_k_minus_1(env: dict) -> None:
    p = _prov(env, "gnn_gru")
    k = int(env["origins"][10]) + 1
    idx = np.array([3, 1])
    b = p.background(k, idx)
    assert b.shape == (2, len(env["hs"])) and b.dtype == np.float64
    expect = (k - 1) + 1000.0 * idx[:, None] + np.arange(len(env["hs"]))[None, :]
    np.testing.assert_array_equal(b, expect)
    # Origin k − 1 không có dự báo (trước fit_end − 1) -> lỗi rõ, không lấy origin khác.
    with pytest.raises(ValueError):
        p.background(int(env["origins"][0]), idx)


def test_perfect_b(env: dict) -> None:
    p = _prov(env, "perfect_b")
    k = 160
    idx = np.array([0, 4, 2])
    b = p.background(k, idx)
    np.testing.assert_array_equal(b, env["y_raw"][idx][:, k - 1 + env["hs"], 0])
    n_res = int(env["cfg"]["moms"]["n_residual"])
    assert p.eps().shape == (n_res, len(env["hs"]))
    assert not p.eps().any()
    mu, sigma = p.gauss_params()
    assert not mu.any() and not sigma.any()


def test_eps_from_cal_only(env: dict) -> None:
    p = _prov(env, "naive")
    e = p.eps()
    n_res = int(env["cfg"]["moms"]["n_residual"])
    assert e.shape == (n_res, len(env["hs"])) and e.dtype == np.float64
    # Mọi residual phải là y_{m,k+h} − ŷ của origin k thuộc cal với k + hmax < cal_end.
    cal0, cal1 = split_bounds(N_BINS)["cal"]
    hs = env["hs"]
    cand = []
    for k in range(cal0, cal1 - int(hs.max())):
        for m in range(N_M):
            cand.append(env["y_raw"][m, k + hs, 0] - (k + 1000.0 * m + np.arange(len(hs))))
    cand = np.round(np.asarray(cand), 3)
    rows = {tuple(r) for r in cand}
    # y_hat lưu float32 nên làm tròn khi so.
    assert all(tuple(r) in rows for r in np.round(e, 3))
    # Mẫu con cố định: tạo lại provider cho cùng kết quả.
    np.testing.assert_array_equal(e, _prov(env, "naive").eps())
    mu, sigma = p.gauss_params()
    assert mu.shape == sigma.shape == (len(hs),)
    np.testing.assert_allclose(mu, cand.mean(axis=0), atol=1e-2)
    np.testing.assert_allclose(sigma, cand.std(axis=0), atol=1e-2)


def test_unknown_source(env: dict) -> None:
    with pytest.raises(ValueError):
        _prov(env, "lstm_unknown")


def test_missing_predictions(env: dict) -> None:
    with pytest.raises(FileNotFoundError):
        _prov(env, "rnn_paper")


def test_noisy_provider_ar1(env: dict) -> None:
    base = _prov(env, "perfect_b")
    rmse = np.array([1.0, 2.0, 3.0])
    noisy = NoisyProvider(base, kappa=2.0, ar1=0.6, rmse_h=rmse, seed=7)
    idx = np.arange(N_M)
    k = 170
    b1 = noisy.background(k, idx)
    # Gọi lại cùng bin (nhiều arrival trong một bin) cho cùng nhiễu; seed giống -> giống.
    np.testing.assert_array_equal(b1, noisy.background(k, idx))
    np.testing.assert_array_equal(b1[[2]], noisy.background(k, np.array([2])))
    again = NoisyProvider(base, kappa=2.0, ar1=0.6, rmse_h=rmse, seed=7)
    np.testing.assert_array_equal(b1, again.background(k, idx))
    # Thống kê của η: độ lệch chuẩn κ·RMSE_h và tự tương quan lag-1 ≈ ar1.
    eta = noisy.noise  # (K, M, H)
    assert eta.shape == (N_BINS, N_M, len(env["hs"]))
    big = NoisyProvider(base, kappa=2.0, ar1=0.6, rmse_h=rmse, seed=1, n_bins=20000)
    e = big.noise
    np.testing.assert_allclose(e.std(axis=(0, 1)), 2.0 * rmse, rtol=0.05)
    x = e[:, :, 0]
    r1 = np.mean(x[1:] * x[:-1]) / np.mean(x * x)
    assert r1 == pytest.approx(0.6, abs=0.03)
    np.testing.assert_array_equal(noisy.eps(), base.eps())
    np.testing.assert_allclose(b1 - base.background(k, idx), eta[k - 1][idx])


def test_both_satisfy_provider_protocol(env: dict) -> None:
    base = _prov(env, "gnn_gru")
    noisy = NoisyProvider(base, kappa=1.0, ar1=0.5, rmse_h=np.ones(3), seed=0)
    for p in (base, noisy):
        assert isinstance(p, Provider)
        for name in ("source", "horizons", "n_bins", "n_machines"):
            assert hasattr(p, name)
        for meth in ("background", "eps", "gauss_params"):
            assert callable(getattr(p, meth))
    assert noisy.source == base.source
    assert noisy.n_bins == base.n_bins and noisy.n_machines == base.n_machines
    np.testing.assert_array_equal(noisy.horizons, base.horizons)


def test_noisy_bound_check(env: dict) -> None:
    base = _prov(env, "perfect_b")
    noisy = NoisyProvider(base, kappa=1.0, ar1=0.5, rmse_h=np.ones(3), seed=0)
    idx = np.arange(N_M)
    for k in (0, N_BINS + 1, -3):
        with pytest.raises(ValueError):
            noisy.background(k, idx)
