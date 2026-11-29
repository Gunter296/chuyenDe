"""Các model baseline: Naive, RNN/LSTM của bài gốc, GRU-multi (Spec §4.6)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import nn


def naive_predict(y_raw: np.ndarray, origins: np.ndarray, n_h: int) -> np.ndarray:
    """Dự báo Naive: y_hat[m, k+h] = y[m, k] với mọi horizon h (Spec §4.6).

    Args:
        y_raw: Chuỗi CPU/MEM thang % gốc, shape `(M, K, 2)`.
        origins: Các bin origin k, shape `(n,)`, số nguyên.
        n_h: Số horizon (|H|).

    Returns:
        Mảng shape `(n, M, n_h, 2)`, đơn vị %. Chưa clip (clip [0, 100] ở bước đánh giá chung).

    Raises:
        ValueError: Sai shape `y_raw`, hoặc origin nằm ngoài `[0, K)`.
    """
    y_raw = np.asarray(y_raw)
    origins = np.asarray(origins, dtype=np.int64)
    if y_raw.ndim != 3 or y_raw.shape[2] != 2:
        raise ValueError(f"y_raw phải có shape (M, K, 2), nhận {y_raw.shape}")
    if len(origins) and (origins.min() < 0 or origins.max() >= y_raw.shape[1]):
        raise ValueError("origins nằm ngoài khoảng [0, K)")
    cur = y_raw[:, origins, :].transpose(1, 0, 2)  # (n, M, 2)
    return np.repeat(cur[:, :, None, :], n_h, axis=2)


class PaperRNN(nn.Module):
    """RNN/LSTM univariate của bài gốc (Spec §4.6).

    Cấu trúc: `nn.RNN(1, hidden, tanh)` hoặc `nn.LSTM(1, hidden)`, rồi `Linear(hidden, n_out)`.
    Target là Level đã Min-Max; một model cho mỗi resource, train chung mọi machine.
    Công thức RNN: h_t = tanh(W_h h_{t-1} + W_x x_t + b); y_hat = W_y h_T + b_y.
    """

    def __init__(self, cell: Literal["rnn", "lstm"], hidden: int = 64, n_out: int = 3) -> None:
        """Khởi tạo model.

        Args:
            cell: `"rnn"` hoặc `"lstm"`.
            hidden: Số chiều hidden state.
            n_out: Số đầu ra (= số horizon).

        Raises:
            ValueError: `cell` không hợp lệ.
        """
        super().__init__()
        if cell == "rnn":
            self.rnn: nn.Module = nn.RNN(1, hidden, nonlinearity="tanh", batch_first=True)
        elif cell == "lstm":
            self.rnn = nn.LSTM(1, hidden, batch_first=True)
        else:
            raise ValueError(f"cell phải là 'rnn' hoặc 'lstm', nhận {cell!r}")
        self.out = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dự báo Level từ chuỗi T bước.

        Args:
            x: Chuỗi đã Min-Max, shape `(B, T)`.

        Returns:
            Tensor `(B, n_out)`, thang Min-Max.
        """
        seq, _ = self.rnn(x.unsqueeze(-1))
        return self.out(seq[:, -1, :])


class GRUMulti(nn.Module):
    """GRU trên feature hàng machine, không dùng graph; target Delta (Spec §4.6).

    Đầu ra: Linear(hidden, n_h * 2) lấy từ hidden state cuối, reshape thành `(B, n_h, 2)`.
    """

    def __init__(self, in_dim: int, hidden: int = 64, n_h: int = 3) -> None:
        """Khởi tạo model.

        Args:
            in_dim: Số feature mỗi bước (F).
            hidden: Số chiều hidden state.
            n_h: Số horizon.
        """
        super().__init__()
        self.n_h = n_h
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_h * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dự báo Delta đã z-score.

        Args:
            x: Feature `(B, T, F)`.

        Returns:
            Tensor `(B, n_h, 2)`, không thứ nguyên (Delta chuẩn hoá, CPU/MEM).
        """
        seq, _ = self.gru(x)
        return self.out(seq[:, -1, :]).view(-1, self.n_h, 2)
