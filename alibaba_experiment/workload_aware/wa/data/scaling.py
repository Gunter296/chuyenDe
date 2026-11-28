"""Scaler Min-Max cho feature và scaler z-score cho Delta (Spec §3.3, §4.3)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wa.config import load_config


def _eps() -> float:
    """Lấy ε từ cấu hình (Spec §3.3: ε = 1e-8)."""
    return float(load_config()["moms"]["eps"])


class FeatureScaler:
    """Min-Max toàn cục (một scaler chung cho mọi machine), fit trên đoạn fit (Spec §3.3).

    Công thức: x~ = (x - min_fit) / (max_fit - min_fit + eps), eps = 1e-8.
    Cột trong `log1p_cols` được biến đổi log(1 + x) trước khi lấy min/max.
    Không clip ở val/test (giá trị có thể < 0 hoặc > 1). Cột không có trong `cols`
    (one-hot, mask) được giữ nguyên.
    """

    def __init__(self) -> None:
        """Tạo scaler rỗng; gọi `fit` hoặc `from_json` trước khi dùng."""
        self.cols: list[str] = []
        self.log1p_cols: set[str] = set()
        self.min: dict[str, float] = {}
        self.max: dict[str, float] = {}
        self.eps: float = _eps()
        self._fitted = False

    def _prep(self, col: str, x: np.ndarray) -> np.ndarray:
        """Áp log1p nếu cột thuộc `log1p_cols`."""
        x = np.asarray(x, dtype=np.float64)
        if col in self.log1p_cols:
            if np.nanmin(x, initial=0.0) <= -1.0:
                raise ValueError(f"Cột {col!r} có giá trị <= -1, không thể log1p")
            return np.log1p(x)
        return x

    def fit(
        self, df: pd.DataFrame, cols: list[str], log1p_cols: list[str], rows: np.ndarray
    ) -> FeatureScaler:
        """Tính min/max chỉ trên các dòng fit (chống leakage, Spec §3.3).

        Args:
            df: Bảng feature, shape `(n, ...)`, thang gốc.
            cols: Các cột cần scale.
            log1p_cols: Tập con của `cols` cần log(1+x) trước Min-Max.
            rows: Mask bool `(n,)` hoặc mảng chỉ số các dòng thuộc đoạn fit (bin < fit_end).

        Returns:
            Chính scaler (để gọi nối tiếp).

        Raises:
            ValueError: Cột không có trong `df`, `log1p_cols` không thuộc `cols`, hoặc
                không có dòng fit hợp lệ.
        """
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Cột không có trong df: {missing}")
        extra = [c for c in log1p_cols if c not in cols]
        if extra:
            raise ValueError(f"log1p_cols phải thuộc cols: {extra}")
        rows = np.asarray(rows)
        idx = np.flatnonzero(rows) if rows.dtype == bool else rows
        sub = df.iloc[idx]
        if len(sub) == 0:
            raise ValueError("Không có dòng nào để fit scaler")
        self.cols = list(cols)
        self.log1p_cols = set(log1p_cols)
        self.min, self.max = {}, {}
        for c in cols:
            x = self._prep(c, sub[c].to_numpy())
            if np.isnan(x).all():
                raise ValueError(f"Cột {c!r} toàn NaN trên các dòng fit")
            self.min[c] = float(np.nanmin(x))
            self.max[c] = float(np.nanmax(x))
        self._fitted = True
        return self

    def _check(self) -> None:
        if not self._fitted:
            raise ValueError("Scaler chưa fit")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Chuẩn hoá các cột đã fit; cột khác giữ nguyên.

        Args:
            df: Bảng thang gốc.

        Returns:
            Bản sao của `df` với các cột đã fit ở thang chuẩn hoá (không clip).

        Raises:
            ValueError: Scaler chưa fit.
        """
        self._check()
        out = df.copy()
        for c in self.cols:
            # x~ = (x - min) / (max - min + eps)
            x = self._prep(c, df[c].to_numpy())
            out[c] = (x - self.min[c]) / (self.max[c] - self.min[c] + self.eps)
        return out

    def inverse(self, col: str, x: np.ndarray) -> np.ndarray:
        """Đưa giá trị đã chuẩn hoá của một cột về thang gốc.

        Args:
            col: Tên cột đã fit.
            x: Giá trị chuẩn hoá, shape bất kỳ.

        Returns:
            Mảng cùng shape, thang gốc (% hoặc đơn vị gốc của cột).

        Raises:
            ValueError: Scaler chưa fit hoặc cột lạ.
        """
        self._check()
        if col not in self.min:
            raise ValueError(f"Cột chưa fit: {col!r}")
        # x = x~ * (max - min + eps) + min, rồi expm1 nếu cột dùng log1p
        y = np.asarray(x, dtype=np.float64) * (self.max[col] - self.min[col] + self.eps)
        y = y + self.min[col]
        return np.expm1(y) if col in self.log1p_cols else y

    def to_json(self) -> str:
        """Xuất tham số ra chuỗi JSON (để ghi `scalers.json`)."""
        self._check()
        return json.dumps(
            {
                "cols": self.cols,
                "log1p_cols": sorted(self.log1p_cols),
                "min": self.min,
                "max": self.max,
                "eps": self.eps,
            },
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, s: str) -> FeatureScaler:
        """Khôi phục scaler từ chuỗi JSON do `to_json` tạo ra."""
        d = json.loads(s)
        sc = cls()
        sc.cols = list(d["cols"])
        sc.log1p_cols = set(d["log1p_cols"])
        sc.min = {k: float(v) for k, v in d["min"].items()}
        sc.max = {k: float(v) for k, v in d["max"].items()}
        sc.eps = float(d["eps"])
        sc._fitted = True
        return sc


class DeltaScaler:
    """Z-score cho Delta theo (horizon, resource) (Spec §4.3).

    Công thức: D~ = (D - mu[h,c]) / (sigma[h,c] + eps); mu, sigma chỉ tính trên mẫu fit hợp lệ
    (k + 6 < fit_end và M_{m,k,h} = 1). `inverse` là nghịch đảo chính xác của `transform`:
    D = D~ * (sigma + eps) + mu (khác spec đúng một lượng eps, cỡ 1e-8).
    """

    def __init__(self) -> None:
        """Tạo scaler rỗng."""
        self.mu: np.ndarray | None = None  # [H, 2], đơn vị % (CPU, MEM)
        self.sigma: np.ndarray | None = None  # [H, 2], đơn vị %
        self.eps: float = _eps()

    def fit(self, delta: np.ndarray, valid: np.ndarray) -> DeltaScaler:
        """Tính mu, sigma theo từng (h, c) chỉ trên mẫu hợp lệ.

        Args:
            delta: Delta thang % gốc, shape `(n, H, 2)`.
            valid: Mask bool `(n, H)`, True nếu M_{m,k,h} = 1 và mẫu thuộc fit.

        Returns:
            Chính scaler.

        Raises:
            ValueError: Sai shape hoặc có horizon không có mẫu hợp lệ.
        """
        delta = np.asarray(delta, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        if delta.ndim != 3 or delta.shape[2] != 2 or valid.shape != delta.shape[:2]:
            raise ValueError(f"Shape không hợp lệ: delta {delta.shape}, valid {valid.shape}")
        n_h = delta.shape[1]
        mu = np.zeros((n_h, 2))
        sigma = np.zeros((n_h, 2))
        for h in range(n_h):
            d = delta[valid[:, h], h, :]
            if len(d) == 0:
                raise ValueError(f"Horizon index {h} không có mẫu hợp lệ để fit")
            mu[h] = d.mean(axis=0)
            sigma[h] = d.std(axis=0)  # ddof = 0 (độ lệch chuẩn tổng thể trên mẫu fit)
        self.mu, self.sigma = mu, sigma
        return self

    def _check(self) -> tuple[np.ndarray, np.ndarray]:
        if self.mu is None or self.sigma is None:
            raise ValueError("DeltaScaler chưa fit")
        return self.mu, self.sigma

    def transform(self, delta: np.ndarray) -> np.ndarray:
        """Chuẩn hoá Delta: (D - mu) / (sigma + eps).

        Args:
            delta: shape `(..., H, 2)`, thang %.

        Returns:
            Mảng cùng shape, không thứ nguyên.
        """
        mu, sigma = self._check()
        return (np.asarray(delta) - mu) / (sigma + self.eps)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        """Đưa Delta chuẩn hoá về thang %: x * (sigma + eps) + mu.

        Args:
            x: shape `(..., H, 2)`, không thứ nguyên.

        Returns:
            Mảng cùng shape, đơn vị %.
        """
        mu, sigma = self._check()
        return np.asarray(x) * (sigma + self.eps) + mu

    def to_json(self) -> str:
        """Xuất mu, sigma, eps ra chuỗi JSON."""
        mu, sigma = self._check()
        return json.dumps({"mu": mu.tolist(), "sigma": sigma.tolist(), "eps": self.eps})

    @classmethod
    def from_json(cls, s: str) -> DeltaScaler:
        """Khôi phục scaler từ chuỗi JSON do `to_json` tạo ra."""
        d = json.loads(s)
        sc = cls()
        sc.mu = np.asarray(d["mu"], dtype=np.float64)
        sc.sigma = np.asarray(d["sigma"], dtype=np.float64)
        sc.eps = float(d["eps"])
        return sc
