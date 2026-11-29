"""Test metric forecasting: MAE/RMSE pooled, MASE, overload scores (Spec §4.7)."""

from __future__ import annotations

import numpy as np
import pytest

from wa.eval.forecast_metrics import mase, overload_scores, per_machine_mae, pooled_errors


def _toy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K=2 origin, M=2 máy, H=2 horizon, 2 kênh; sai số hằng số theo (h, c)."""
    y = np.zeros((2, 2, 2, 2))
    err = np.array([[1.0, 2.0], [3.0, 4.0]])  # err[h, c]
    y_hat = y + err[None, None, :, :]
    valid = np.ones_like(y, dtype=bool)
    return y, y_hat, valid


def test_mae_rmse_known_values() -> None:
    y, y_hat, valid = _toy()
    df = pooled_errors(y, y_hat, valid)
    assert list(df.columns) == ["h", "c", "mae", "rmse", "n"]
    assert len(df) == 4
    row = df[(df.h == 1) & (df.c == 0)].iloc[0]
    assert row.mae == pytest.approx(3.0)
    assert row.rmse == pytest.approx(3.0)
    assert row.n == 4  # 2 origin x 2 máy


def test_mae_rmse_differ_for_unequal_errors() -> None:
    # sai số {0, 4}: MAE = 2, RMSE = sqrt((0 + 16) / 2) = sqrt(8)
    y = np.zeros((2, 1, 1, 2))
    y_hat = np.zeros_like(y)
    y_hat[1, 0, 0, :] = 4.0
    df = pooled_errors(y, y_hat, np.ones_like(y, dtype=bool))
    assert df.mae.tolist() == pytest.approx([2.0, 2.0])
    assert df.rmse.tolist() == pytest.approx([np.sqrt(8.0)] * 2)


def test_metrics_ignore_masked_points_even_if_nan() -> None:
    """Điểm mask = 0 (kể cả y_hat NaN hoặc y NaN) bị bỏ; không sinh NaN (Review Focus #1)."""
    y, y_hat, valid = _toy()
    y_hat[0, 0, :, :] = np.nan
    y[1, 1, :, :] = np.nan
    valid[0, 0, :, :] = False
    valid[1, 1, :, :] = False
    df = pooled_errors(y, y_hat, valid)
    assert not df[["mae", "rmse"]].isna().any().any()
    assert (df.n == 2).all()
    assert df[(df.h == 0) & (df.c == 1)].iloc[0].mae == pytest.approx(2.0)
    pm = per_machine_mae(y, y_hat, valid)
    assert not np.isnan(pm).any()


def test_valid_nan_prediction_raises() -> None:
    y, y_hat, valid = _toy()
    y_hat[0, 0, 0, 0] = np.nan  # điểm hợp lệ mà y_hat NaN: lỗi dữ liệu, không nuốt
    with pytest.raises(ValueError, match="không hữu hạn"):
        pooled_errors(y, y_hat, valid)


def test_valid_broadcast_over_channels() -> None:
    y, y_hat, _ = _toy()
    valid3 = np.ones(y.shape[:3], dtype=bool)
    valid3[0] = False
    df = pooled_errors(y, y_hat, valid3)
    assert (df.n == 2).all()


def test_shape_mismatch_raises() -> None:
    y, y_hat, valid = _toy()
    with pytest.raises(ValueError, match="shape"):
        pooled_errors(y, y_hat[:1], valid)


def test_empty_cell_raises() -> None:
    y, y_hat, valid = _toy()
    valid[:, :, 1, :] = False
    with pytest.raises(ValueError, match="không có điểm hợp lệ"):
        pooled_errors(y, y_hat, valid)


def test_per_machine_mae_values() -> None:
    y = np.zeros((3, 2, 1, 2))
    y_hat = np.zeros_like(y)
    y_hat[:, 0, :, :] = 1.0  # máy 0: sai số 1
    y_hat[:, 1, :, :] = 5.0  # máy 1: sai số 5
    valid = np.ones_like(y, dtype=bool)
    valid[0, 1, :, :] = False  # bỏ một điểm của máy 1: MAE vẫn là 5
    pm = per_machine_mae(y, y_hat, valid)
    assert pm.shape == (2, 1, 2)
    assert pm[0, 0, 0] == pytest.approx(1.0)
    assert pm[1, 0, 1] == pytest.approx(5.0)


def test_per_machine_mae_fully_masked_machine_is_nan_only_there() -> None:
    y = np.zeros((3, 2, 1, 2))
    y_hat = np.ones_like(y)
    valid = np.ones_like(y, dtype=bool)
    valid[:, 1] = False
    pm = per_machine_mae(y, y_hat, valid)
    assert np.isnan(pm[1]).all()
    assert pm[0].tolist() == [[1.0, 1.0]]


def test_mase_ratio_and_guard() -> None:
    out = mase(np.array([[1.0, 3.0]]), np.array([[2.0, 3.0]]))
    assert out.tolist() == [[0.5, 1.0]]
    with pytest.raises(ValueError, match="mae_naive"):
        mase(np.array([1.0]), np.array([0.0]))


def test_ap_perfect() -> None:
    y = np.array([90.0, 50.0, 85.0, 10.0, 99.0])
    s = overload_scores(y, y, theta=80)
    assert s["average_precision"] == pytest.approx(1.0)
    assert s["precision"] == pytest.approx(1.0)
    assert s["recall"] == pytest.approx(1.0)
    assert s["f1"] == pytest.approx(1.0)
    assert s["n_pos"] == 3
    assert s["prevalence"] == pytest.approx(3 / 5)


def test_overload_scores_known_values() -> None:
    # nhãn [1, 0, 1, 0]; điểm [95, 85, 75, 60]; ngưỡng 80 -> dự đoán dương = 2 điểm đầu
    y = np.array([90.0, 10.0, 90.0, 10.0])
    yhat = np.array([95.0, 85.0, 75.0, 60.0])
    s = overload_scores(y, yhat, theta=80)
    assert s["precision"] == pytest.approx(1 / 2)  # TP = 1, FP = 1
    assert s["recall"] == pytest.approx(1 / 2)  # TP = 1, FN = 1
    assert s["f1"] == pytest.approx(1 / 2)
    # AP step-wise: P@1 = 1 (R 0 -> 0.5), P@3 = 2/3 (R 0.5 -> 1): 0.5 * 1 + 0.5 * 2/3
    assert s["average_precision"] == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_ap_ties_use_single_threshold() -> None:
    """Điểm bằng nhau cùng một ngưỡng: AP của điểm hằng = prevalence."""
    y = np.array([90.0, 10.0, 90.0, 10.0, 10.0])
    s = overload_scores(y, np.full(5, 70.0), theta=80)
    assert s["average_precision"] == pytest.approx(2 / 5)


def _ap_bruteforce(label: np.ndarray, score: np.ndarray) -> float:
    """Tham chiếu: duyệt từng ngưỡng điểm (các giá trị khác nhau), cộng (R_n - R_{n-1}) P_n."""
    thr = np.sort(np.unique(score))[::-1]
    n_pos = label.sum()
    prev_r, ap = 0.0, 0.0
    for t in thr:
        pred = score >= t
        p = (pred & label).sum() / pred.sum()
        r = (pred & label).sum() / n_pos
        ap += (r - prev_r) * p
        prev_r = r
    return float(ap)


def test_ap_matches_bruteforce_random() -> None:
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 100, 500)
    yhat = np.clip(y + rng.normal(0, 15, 500), 0, 100)
    s = overload_scores(y, yhat, theta=80)
    assert s["average_precision"] == pytest.approx(_ap_bruteforce(y > 80, yhat))
    assert 0.0 < s["average_precision"] <= 1.0


def test_overload_scores_mask_and_no_positive() -> None:
    y = np.array([90.0, 10.0, np.nan, 10.0])
    yhat = np.array([95.0, 20.0, np.nan, np.nan])
    valid = np.array([True, True, False, False])
    s = overload_scores(y, yhat, theta=80, valid=valid)
    assert s["n_pos"] == 1
    assert s["average_precision"] == pytest.approx(1.0)
    none = overload_scores(np.array([1.0, 2.0]), np.array([90.0, 3.0]), theta=80)
    assert none["n_pos"] == 0
    assert none["recall"] == 0.0 and none["average_precision"] == 0.0
    assert not any(np.isnan(v) for v in none.values())


def test_overload_scores_default_theta_from_config() -> None:
    y = np.array([81.0, 79.0])
    s = overload_scores(y, y)  # theta mặc định 80 (theta_metric[0])
    assert s["n_pos"] == 1
