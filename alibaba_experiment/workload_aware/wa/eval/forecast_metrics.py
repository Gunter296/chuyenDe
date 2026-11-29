"""Metric forecasting: MAE/RMSE pooled, MAE từng máy, MASE, overload detection (Spec §4.7).

Quy ước shape theo `predictions.npz`: `y`, `y_hat` có shape `(K, M, H, 2)` với K = số origin,
M = số máy, H = số horizon, trục cuối là kênh (0 = CPU, 1 = MEM). Đơn vị là % thang gốc; việc
clip `y_hat` vào [0, 100] đã làm ở bước dự báo (Spec §4.3), không làm lại ở đây.

Mọi hàm bỏ các điểm có `valid = 0` (mask của bin đích): điểm đó không đóng góp vào tổng, kể cả
khi `y` hoặc `y_hat` là NaN ở đó. Nhờ vậy máy thiếu nhiều bin liên tiếp không sinh sai số giả
hay NaN (Review Focus #1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wa.config import get_config


def _prepare(
    y: np.ndarray, y_hat: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kiểm tra shape, broadcast `valid` và trả sai số tuyệt đối đã loại điểm không hợp lệ.

    Args:
        y: Giá trị thật, shape `(K, M, H, 2)`, đơn vị %.
        y_hat: Dự báo, cùng shape với `y`, đơn vị %.
        valid: Mask bin đích, shape `(K, M, H, 2)` hoặc `(K, M, H)` (dùng chung hai kênh).

    Returns:
        Bộ `(err, abs_err, valid)`: `err = y_hat - y` (0 ở điểm không hợp lệ), `abs_err = |err|`,
        `valid` dạng bool đã broadcast về shape của `y`.

    Raises:
        ValueError: Sai shape, hoặc điểm hợp lệ mà `y`/`y_hat` không hữu hạn.
    """
    y = np.asarray(y, dtype=np.float64)
    y_hat = np.asarray(y_hat, dtype=np.float64)
    valid = np.asarray(valid).astype(bool)
    if y.ndim != 4 or y.shape[3] != 2:
        raise ValueError(f"y phải có shape (K, M, H, 2), nhận {y.shape}")
    if y_hat.shape != y.shape:
        raise ValueError(f"shape y_hat {y_hat.shape} khác shape y {y.shape}")
    if valid.shape == y.shape[:3]:
        valid = np.broadcast_to(valid[..., None], y.shape)
    elif valid.shape != y.shape:
        raise ValueError(f"valid phải có shape {y.shape} hoặc {y.shape[:3]}, nhận {valid.shape}")
    err = np.zeros_like(y)
    np.subtract(y_hat, y, out=err, where=valid)
    if not np.isfinite(err[valid]).all():
        raise ValueError("Có điểm hợp lệ (valid = 1) mà y hoặc y_hat không hữu hạn (NaN/inf)")
    return err, np.abs(err), valid


def pooled_errors(y: np.ndarray, y_hat: np.ndarray, valid: np.ndarray) -> pd.DataFrame:
    """MAE và RMSE pooled trên mọi điểm hợp lệ `(origin, máy)`, theo từng horizon và kênh.

    Công thức (Spec §4.7), tính trên n điểm có valid = 1:
        MAE  = (1/n) * sum |y - y_hat|
        RMSE = sqrt((1/n) * sum (y - y_hat)^2)

    Args:
        y: Giá trị thật, shape `(K, M, H, 2)`, đơn vị %.
        y_hat: Dự báo, shape `(K, M, H, 2)`, đơn vị %.
        valid: Mask bin đích, shape `(K, M, H, 2)` hoặc `(K, M, H)`.

    Returns:
        DataFrame `H * 2` dòng, cột `h` (chỉ số horizon, 0-based theo trục H), `c` (0 = CPU,
        1 = MEM), `mae` và `rmse` (đơn vị %), `n` (số điểm hợp lệ, số nguyên).

    Raises:
        ValueError: Sai shape, điểm hợp lệ không hữu hạn, hoặc một ô `(h, c)` không có điểm
            hợp lệ nào (không có gì để báo cáo, không trả NaN ngầm).
    """
    err, abs_err, valid = _prepare(y, y_hat, valid)
    n = valid.sum(axis=(0, 1))  # (H, 2)
    if (n == 0).any():
        h, c = np.argwhere(n == 0)[0]
        raise ValueError(f"Ô (h={h}, c={c}) không có điểm hợp lệ nào để tính metric")
    mae = abs_err.sum(axis=(0, 1)) / n
    rmse = np.sqrt((err**2).sum(axis=(0, 1)) / n)
    hh, cc = np.meshgrid(np.arange(n.shape[0]), np.arange(2), indexing="ij")
    return pd.DataFrame(
        {
            "h": hh.ravel(),
            "c": cc.ravel(),
            "mae": mae.ravel(),
            "rmse": rmse.ravel(),
            "n": n.ravel().astype(np.int64),
        }
    )


def per_machine_mae(y: np.ndarray, y_hat: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """MAE của từng máy (gộp qua origin), theo horizon và kênh (Spec §4.7, đầu vào Wilcoxon).

    Công thức: MAE_m[h, c] = (1/n_m) * sum_k |y - y_hat|, chỉ trên các điểm có valid = 1.

    Args:
        y: Giá trị thật, shape `(K, M, H, 2)`, đơn vị %.
        y_hat: Dự báo, shape `(K, M, H, 2)`, đơn vị %.
        valid: Mask bin đích, shape `(K, M, H, 2)` hoặc `(K, M, H)`.

    Returns:
        Mảng shape `(M, H, 2)`, đơn vị %. Máy không có điểm hợp lệ nào ở ô `(h, c)` thì giá trị
        là NaN (không thể bịa MAE); người gọi phải loại các máy đó khỏi phép so sánh ghép cặp.

    Raises:
        ValueError: Sai shape hoặc điểm hợp lệ không hữu hạn.
    """
    _, abs_err, valid = _prepare(y, y_hat, valid)
    n = valid.sum(axis=0)  # (M, H, 2)
    total = abs_err.sum(axis=0)
    out = np.full(total.shape, np.nan)
    np.divide(total, n, out=out, where=n > 0)
    return out


def mase(mae_model: np.ndarray, mae_naive: np.ndarray) -> np.ndarray:
    """MASE = MAE_model / MAE_naive (Spec §4.7); < 1 nghĩa là tốt hơn Naive.

    Args:
        mae_model: MAE của model, đơn vị %, shape tuỳ ý.
        mae_naive: MAE của Naive trên cùng điểm, broadcast được với `mae_model`.

    Returns:
        Mảng tỉ số (không đơn vị) theo broadcast của hai đầu vào.

    Raises:
        ValueError: `mae_naive` không dương hoặc không hữu hạn (tỉ số vô nghĩa).
    """
    mae_model = np.asarray(mae_model, dtype=np.float64)
    mae_naive = np.asarray(mae_naive, dtype=np.float64)
    if not (np.isfinite(mae_naive).all() and (mae_naive > 0).all()):
        raise ValueError("mae_naive phải hữu hạn và > 0 ở mọi phần tử để tính MASE")
    return mae_model / mae_naive


def _average_precision(label: np.ndarray, score: np.ndarray) -> float:
    """Average Precision dạng step-wise: AP = sum_n (R_n - R_{n-1}) * P_n.

    Mỗi giá trị điểm khác nhau là một ngưỡng (các điểm bằng nhau cùng một ngưỡng, đúng định
    nghĩa PR-curve). Trả 0.0 khi không có mẫu dương (AP không xác định; đọc kèm `n_pos`).

    Args:
        label: Nhãn nhị phân, shape `(n,)`, bool.
        score: Điểm dự báo, shape `(n,)`; điểm cao nghĩa là nhiều khả năng dương.

    Returns:
        AP trong [0, 1].
    """
    n_pos = int(label.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-score, kind="stable")
    s = score[order]
    lab = label[order]
    tp = np.cumsum(lab)
    fp = np.cumsum(~lab)
    # Chỉ lấy vị trí cuối của mỗi nhóm điểm bằng nhau: đó là ngưỡng thực sự.
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    precision = tp[last] / (tp[last] + fp[last])
    recall = tp[last] / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def overload_scores(
    y_cpu: np.ndarray,
    yhat_cpu: np.ndarray,
    theta: float | None = None,
    valid: np.ndarray | None = None,
) -> dict[str, float]:
    """Điểm phát hiện overload: nhãn `y_cpu > theta`, điểm dự báo `yhat_cpu` (Spec §4.7).

    Precision/recall/F1 dùng quyết định cứng `yhat_cpu > theta`; Average Precision (PR-AUC) dùng
    trực tiếp `yhat_cpu` làm điểm xếp hạng, tính step-wise: AP = sum_n (R_n - R_{n-1}) * P_n.
    Công thức: precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R); mẫu số bằng 0 thì
    giá trị đặt 0.0 để không sinh NaN (đọc kèm `n_pos`).

    Args:
        y_cpu: CPU thật, thang %, shape tuỳ ý.
        yhat_cpu: CPU dự báo, thang %, cùng shape với `y_cpu`.
        theta: Ngưỡng overload (%); mặc định `theta_metric[0]` trong config (80).
        valid: Mask điểm hợp lệ (cùng shape); điểm valid = 0 bị bỏ hẳn. None = mọi điểm hợp lệ.

    Returns:
        dict gồm `precision`, `recall`, `f1`, `average_precision`, `prevalence` (tỉ lệ dương
        trong các điểm hợp lệ, trong [0, 1]) và `n_pos` (số mẫu dương).

    Raises:
        ValueError: Sai shape, không còn điểm hợp lệ, hoặc điểm hợp lệ không hữu hạn.
    """
    if theta is None:
        theta = float(get_config()["theta_metric"][0])
    y = np.asarray(y_cpu, dtype=np.float64)
    yhat = np.asarray(yhat_cpu, dtype=np.float64)
    if y.shape != yhat.shape:
        raise ValueError(f"shape y_cpu {y.shape} khác shape yhat_cpu {yhat.shape}")
    keep = np.ones(y.shape, dtype=bool) if valid is None else np.asarray(valid).astype(bool)
    if keep.shape != y.shape:
        raise ValueError(f"shape valid {keep.shape} khác shape y_cpu {y.shape}")
    y, yhat = y[keep], yhat[keep]
    if y.size == 0:
        raise ValueError("Không còn điểm hợp lệ nào để tính overload scores")
    if not (np.isfinite(y).all() and np.isfinite(yhat).all()):
        raise ValueError("Có điểm hợp lệ mà y_cpu hoặc yhat_cpu không hữu hạn (NaN/inf)")

    label = y > theta
    pred = yhat > theta
    n_pos = int(label.sum())
    tp = int((label & pred).sum())
    n_pred = int(pred.sum())
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_pos if n_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_precision": _average_precision(label, yhat),
        "prevalence": n_pos / y.size,
        "n_pos": n_pos,
    }
