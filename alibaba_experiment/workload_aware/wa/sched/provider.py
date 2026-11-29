"""Nguồn dự báo tải nền B̂ và residual cho MOMS (Spec §5.1, §5.3, §5.4, §6.5).

Chống look-ahead (Spec §5.1): khi instance đến trong bin k, scheduler chỉ được thấy dự báo tạo
tại cuối bin k − 1 (từ G_{k−1}), tức B̂_{m,(k−1)+h}, h ∈ H; h = 1 là bin hiện tại k.
Residual cho OR chỉ lấy từ đoạn cal (`wa.train.predict.residual_vectors`).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from wa.config import split_bounds
from wa.train.predict import get_store, residual_vectors, seeds_for

logger = logging.getLogger(__name__)

PERFECT_B = "perfect_b"
SOURCES = ("naive", "rnn_paper", "gru_multi", "gnn_gru", PERFECT_B)
_CPU = 0  # kênh CPU trong y_raw / y_hat


@runtime_checkable
class Provider(Protocol):
    """Giao diện chung mà policy/simulator dùng cho mọi nguồn B̂ (Spec §5.1, §5.4, §6.5).

    `ForecastProvider` và `NoisyProvider` đều thoả giao diện này, nên có thể thay nhau.

    Attributes:
        source: Tên nguồn dự báo.
        horizons: int64[H], horizon (bin).
        n_bins: Số bin K của dữ liệu.
        n_machines: Số machine M.
    """

    source: str
    horizons: np.ndarray
    n_bins: int
    n_machines: int

    def background(self, k: int, idx: np.ndarray) -> np.ndarray:
        """B̂_{m,(k−1)+h} (CPU, %), float64[N, H], tạo tại cuối bin k − 1."""
        ...

    def eps(self) -> np.ndarray:
        """Vector residual cal float64[n_residual, H] (%)."""
        ...

    def gauss_params(self) -> tuple[np.ndarray, np.ndarray]:
        """(μ_h, σ_h) float64[H] của residual cal (%)."""
        ...


class ForecastProvider:
    """Cung cấp B̂ (CPU, %), residual ε và tham số Gaussian cho một nguồn dự báo (Spec §5.4).

    Nguồn model đọc `results/forecast/{source}/seed{seed}/predictions.npz` (Task 8). Nguồn
    `perfect_b` dùng B thật `y_raw[m, k − 1 + h, CPU]` và ε ≡ 0 (Spec §5.4).

    Attributes:
        source: Tên nguồn.
        horizons: int64[H], horizon (bin).
        n_bins: Số bin K của dữ liệu.
        n_machines: Số machine M (thứ tự như `machines.json`).
    """

    def __init__(
        self,
        source: str,
        cfg: dict[str, Any],
        seed: int,
        *,
        y_raw: np.ndarray | None = None,
        mask: np.ndarray | None = None,
    ) -> None:
        """Nạp dự báo và chuẩn bị residual của cal.

        Args:
            source: Một trong `naive, rnn_paper, gru_multi, gnn_gru, perfect_b`.
            cfg: Cấu hình đầy đủ (`results_dir`, `cache_dir`, `n_bins`, `horizons`, `moms`).
            seed: Seed của run forecasting cần đọc. Naive là tất định và chỉ có một run
                (`seeds_for`), nên luôn đọc seed đầu tiên của nó. Bỏ qua với `perfect_b`.
            y_raw: `(M, K, 2)` thang %; None thì nạp từ cache (`get_store(cfg["cache_dir"])`).
            mask: `(M, K)` 0/1; None thì nạp từ cache.

        Raises:
            ValueError: `source` lạ, hoặc dự báo không khớp shape/horizon của dữ liệu.
            FileNotFoundError: Không thấy `predictions.npz` của run.
        """
        if source not in SOURCES:
            raise ValueError(f"Nguồn dự báo lạ: {source!r}; chọn từ {SOURCES}")
        if y_raw is None or mask is None:
            store = get_store(Path(cfg["cache_dir"]))
            y_raw = store.y_raw if y_raw is None else y_raw
            mask = store.mask if mask is None else mask
        self.source = source
        self.horizons = np.asarray(cfg["horizons"], dtype=np.int64)
        self.n_bins = int(cfg["n_bins"])
        self.n_machines = int(y_raw.shape[0])
        if y_raw.shape[1] != self.n_bins:
            raise ValueError(f"y_raw có {y_raw.shape[1]} bin, cấu hình kỳ vọng {self.n_bins}")
        moms = cfg["moms"]
        self._n_res = int(moms["n_residual"])
        self._res_seed = int(moms["residual_seed"])
        n_h = len(self.horizons)

        if source == PERFECT_B:
            # Perfect-B: B̂ = B thật, residual ≡ 0 nên OR = 1[∃h: a > θ] (Spec §5.4).
            self._y_cpu = np.ascontiguousarray(y_raw[:, :, _CPU], dtype=np.float64)
            self._eps = np.zeros((self._n_res, n_h))
            self._mu, self._sigma = np.zeros(n_h), np.zeros(n_h)
            return

        run_seed = seeds_for(source, cfg)[0] if source == "naive" else int(seed)
        pred_path = Path(cfg["results_dir"]) / "forecast" / source / f"seed{run_seed}"
        pred_path = pred_path / "predictions.npz"
        if not pred_path.is_file():
            raise FileNotFoundError(f"Không thấy dự báo {pred_path} (chạy script 03 trước)")
        with np.load(pred_path) as z:
            y_hat = z["y_hat"]
            origins = z["origins"].astype(np.int64)
            hs_file = z["horizons"].astype(np.int64) if "horizons" in z.files else None
        if hs_file is not None and not np.array_equal(hs_file, self.horizons):
            raise ValueError(f"Horizon của dự báo {hs_file} khác cấu hình {self.horizons}")
        if y_hat.shape[1] != self.n_machines or y_hat.shape[2] != n_h:
            raise ValueError(
                f"Shape dự báo {y_hat.shape} không khớp (M={self.n_machines}, H={n_h})"
            )
        # Chỉ giữ kênh CPU (MOMS chỉ dùng B̂ CPU, Spec §5.3) dạng float64 (N, H) mỗi origin.
        self._b_hat = np.ascontiguousarray(y_hat[..., _CPU], dtype=np.float64)  # (K_o, M, H)
        self._row = np.full(self.n_bins, -1, dtype=np.int64)
        self._row[origins] = np.arange(len(origins))

        # Residual chỉ từ cal (chống leakage); mean/std dùng toàn bộ vector của cal (§5.3).
        cal = split_bounds(self.n_bins)["cal"]
        res = residual_vectors(pred_path, y_raw, mask, cal, list(self.horizons))
        if len(res) == 0:
            raise ValueError(f"{pred_path}: không có vector residual hợp lệ nào trong cal {cal}")
        self._mu = res.mean(axis=0)
        self._sigma = res.std(axis=0)
        self._eps = self._subsample(res)

    def _subsample(self, res: np.ndarray) -> np.ndarray:
        """Mẫu con cố định n_residual vector (seed `moms.residual_seed`, Spec §5.3).

        Lấy không hoàn lại; nếu cal có ít vector hơn n_residual thì lấy có hoàn lại (để shape
        luôn là (n_residual, H)) và ghi cảnh báo.
        """
        rng = np.random.default_rng(self._res_seed)
        replace = len(res) < self._n_res
        if replace:
            logger.warning(
                "%s: cal chỉ có %d vector residual < %d, lấy mẫu có hoàn lại",
                self.source,
                len(res),
                self._n_res,
            )
        sel = rng.choice(len(res), size=self._n_res, replace=replace)
        return np.ascontiguousarray(res[sel], dtype=np.float64)

    def background(self, k: int, idx: np.ndarray) -> np.ndarray:
        """B̂_{m,(k−1)+h} (CPU, %) cho các machine `idx`, tạo tại cuối bin k − 1 (Spec §5.1).

        Args:
            k: Bin hiện tại của arrival (300k ≤ t < 300(k + 1)).
            idx: int[N], chỉ số machine (hàng của `machines.json`).

        Returns:
            float64[N, H]; cột j là bin đích (k − 1) + horizons[j]. Với `perfect_b`, bin đích
            vượt cuối trace được kẹp về bin cuối K − 1 (không có B thật sau trace).

        Raises:
            ValueError: Không có dự báo tạo tại origin k − 1.
        """
        idx = np.asarray(idx, dtype=np.int64)
        origin = int(k) - 1
        if self.source == PERFECT_B:
            if not 0 <= origin < self.n_bins:
                raise ValueError(f"Origin k − 1 = {origin} ngoài [0, {self.n_bins})")
            tgt = np.minimum(origin + self.horizons, self.n_bins - 1)
            return self._y_cpu[idx[:, None], tgt[None, :]]
        row = self._row[origin] if 0 <= origin < self.n_bins else -1
        if row < 0:
            raise ValueError(f"{self.source}: không có dự báo tại origin k − 1 = {origin}")
        return self._b_hat[row, idx, :]

    def eps(self) -> np.ndarray:
        """Vector residual cal float64[n_residual, H] (%); `perfect_b` trả mảng 0 (§5.3)."""
        return self._eps

    def gauss_params(self) -> tuple[np.ndarray, np.ndarray]:
        """(μ_h, σ_h) float64[H] của residual cal (%), cho OR Gaussian (ablation §5.3).

        σ dùng ddof = 0. Với `perfect_b` cả hai bằng 0.
        """
        return self._mu, self._sigma


class NoisyProvider:
    """B̂ cộng nhiễu AR(1) cho robustness (Spec §6.5).

    Công thức: η_{k,m,h} = φ · η_{k−1,m,h} + σ_h √(1 − φ²) · z_{k,m,h}, z ~ N(0, 1),
    η_{0,m,h} ~ N(0, σ_h²), với φ = `ar1` (lag-1 autocorrelation residual cal) và
    σ_h = κ · RMSE_{h,cal}; nên η dừng, std σ_h. Nhiễu độc lập giữa machine và horizon; B̂ + η
    không clip (giữ nhiễu trung bình 0). Nhiễu sinh sẵn cho mọi (bin origin, machine), nên
    gọi lại cùng bin cho cùng giá trị. ε và (μ, σ) giữ nguyên của nguồn gốc: scheduler không
    biết về nhiễu.

    Attributes:
        noise: float64[K, M, H], η theo origin k − 1 (hàng `k − 1` dùng cho arrival ở bin k).
        source, horizons, n_bins, n_machines: Chuyển tiếp từ `base` (giao diện `Provider`).
    """

    def __init__(
        self,
        base: ForecastProvider,
        kappa: float,
        ar1: float,
        rmse_h: np.ndarray,
        seed: int,
        n_bins: int | None = None,
    ) -> None:
        """Sinh trước toàn bộ chuỗi nhiễu.

        Args:
            base: Nguồn dự báo gốc.
            kappa: Hệ số κ của độ lệch chuẩn (Spec §6.5: {0.5, 1, 2}).
            ar1: Hệ số tự tương quan φ, |φ| < 1.
            rmse_h: float[H], RMSE CPU của cal theo từng horizon (%).
            seed: Seed của RNG nhiễu.
            n_bins: Độ dài chuỗi nhiễu; None lấy `base.n_bins`.

        Raises:
            ValueError: |ar1| ≥ 1, kappa < 0, hoặc rmse_h sai shape/âm.
        """
        rmse_h = np.asarray(rmse_h, dtype=np.float64)
        n_h = len(base.horizons)
        if not -1.0 < ar1 < 1.0:
            raise ValueError(f"ar1 phải thuộc (−1, 1), nhận {ar1}")
        if kappa < 0 or rmse_h.shape != (n_h,) or (rmse_h < 0).any():
            raise ValueError(f"kappa ≥ 0 và rmse_h float[{n_h}] ≥ 0 là bắt buộc")
        self.base = base
        n_k = base.n_bins if n_bins is None else int(n_bins)
        sigma = kappa * rmse_h
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n_k, base.n_machines, n_h))
        eta = np.empty_like(z)
        eta[0] = sigma * z[0]  # khởi tạo theo phân phối dừng
        innov = sigma * np.sqrt(1.0 - ar1 * ar1)
        for k in range(1, n_k):
            eta[k] = ar1 * eta[k - 1] + innov * z[k]
        self.noise = eta

    @property
    def source(self) -> str:
        """Tên nguồn gốc."""
        return self.base.source

    @property
    def horizons(self) -> np.ndarray:
        """int64[H], horizon (bin) của nguồn gốc."""
        return self.base.horizons

    @property
    def n_bins(self) -> int:
        """Số bin K của nguồn gốc."""
        return self.base.n_bins

    @property
    def n_machines(self) -> int:
        """Số machine M của nguồn gốc."""
        return self.base.n_machines

    def background(self, k: int, idx: np.ndarray) -> np.ndarray:
        """B̂_{m,(k−1)+h} + η_{k−1,m,h} (CPU, %), float64[N, H]; xem `ForecastProvider`.

        Raises:
            ValueError: Origin k − 1 nằm ngoài chuỗi nhiễu [0, K) (không để chỉ số âm quấn
                vòng sang cuối mảng).
        """
        idx = np.asarray(idx, dtype=np.int64)
        origin = int(k) - 1
        if not 0 <= origin < self.noise.shape[0]:
            raise ValueError(f"Origin k − 1 = {origin} ngoài [0, {self.noise.shape[0]})")
        return self.base.background(k, idx) + self.noise[origin, idx, :]

    def eps(self) -> np.ndarray:
        """Residual cal của nguồn gốc (không đổi), float64[n_residual, H]."""
        return self.base.eps()

    def gauss_params(self) -> tuple[np.ndarray, np.ndarray]:
        """(μ_h, σ_h) của nguồn gốc (không đổi)."""
        return self.base.gauss_params()
