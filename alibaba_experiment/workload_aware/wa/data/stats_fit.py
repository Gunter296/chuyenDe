"""Các bảng fit cho scheduler: ρ_τ, Γ, q_cpu và file fit_tables.npz (Spec §5.2b, §5.3).

Mọi bảng chỉ được fit trên instance của đoạn fit (bin < fit_end), xem `select_fit`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wa.config import get_config
from wa.data.survival import KaplanMeier

logger = logging.getLogger(__name__)

POOLED = -1  # key của median pooled trong dict ρ


def select_fit(inst: pd.DataFrame, fit_end_s: int, completed: bool) -> pd.DataFrame:
    """Lọc instance dùng để fit, không đọc thông tin sau ranh giới fit (chống leakage).

    Args:
        inst: Cần `start_time, end_time` (giây) và `censored` (bool).
        fit_end_s: Ranh giới fit, giây.
        completed: False: mọi instance có start < fit_end_s (đủ cho đại lượng biết lúc đến như
            r_cpu). True: chỉ instance đã kết thúc trong fit (không censored, end ≤ fit_end_s),
            vì cpu_avg chỉ biết được khi instance xong.

    Returns:
        DataFrame con (giữ index gốc).
    """
    m = inst["start_time"].to_numpy() < fit_end_s
    if completed:
        m &= ~inst["censored"].to_numpy(bool) & (inst["end_time"].to_numpy() <= fit_end_s)
    return inst[m]


def fit_rho(
    inst_fit: pd.DataFrame, min_count: int | None = None, cpu_cores: int | None = None
) -> dict[int, float]:
    """Hệ số request → usage theo task_type (Spec §5.2b, D11).

    Công thức: ρ_τ = median_{j ∈ fit, τ_j = τ} cpu_avg_j / plan_cpu_j, với
    plan_cpu = r_cpu · cpu_cores (cả hai theo 1/100 core, F5). Bỏ mẫu có plan ≤ 0 hoặc tỉ số
    không hữu hạn.

    Args:
        inst_fit: Instance fit đã xong (xem `select_fit(completed=True)`), cần `task_type,
            r_cpu` (%), `cpu_avg` (1/100 core).
        min_count: Type có ít mẫu hơn dùng median pooled; None lấy `moms.min_type_count`.
        cpu_cores: Số core; None lấy `cpu_cores` từ config.

    Returns:
        dict task_type → ρ (không thứ nguyên); key `-1` là median pooled. Type thiếu mẫu vẫn có
        key, mang giá trị pooled.

    Raises:
        ValueError: Không có mẫu hợp lệ nào.
    """
    cfg = get_config()
    if min_count is None:
        min_count = int(cfg["moms"]["min_type_count"])
    if cpu_cores is None:
        cpu_cores = int(cfg["cpu_cores"])
    plan = inst_fit["r_cpu"].to_numpy(np.float64) * cpu_cores
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = inst_fit["cpu_avg"].to_numpy(np.float64) / plan
    ok = (plan > 0) & np.isfinite(ratio)
    if not ok.any():
        raise ValueError("Không có mẫu cpu_avg/plan_cpu hợp lệ để fit ρ")
    df = pd.DataFrame({"tau": inst_fit["task_type"].to_numpy()[ok], "ratio": ratio[ok]})
    pooled = float(df["ratio"].median())
    rho: dict[int, float] = {POOLED: pooled}
    for tau, grp in df.groupby("tau"):
        rho[int(tau)] = float(grp["ratio"].median()) if len(grp) >= min_count else pooled
    logger.info("ρ pooled = %.3f; %d task_type", pooled, len(rho) - 1)
    return rho


class GammaTable:
    """Phân phối thực nghiệm r_eff trên fit để tính Γ (Spec §5.3, D14).

    Công thức: Γ(x) = E_{r ~ R_fit}[x · 1[r_eff > x]] · 1[x > 0] = x · P(r_eff > x) · 1[x > 0],
    với r_eff = ρ_τ · r_cpu (% CPU). Lưu dạng (g_x = các giá trị r_eff phân biệt đã sắp xếp,
    g_p = P(r_eff > g_x)).
    """

    def __init__(self, g_x: np.ndarray, g_p: np.ndarray) -> None:
        """Tạo từ bảng đã tính sẵn: g_x float64[L] tăng ngặt, g_p float64[L] = P(r > g_x)."""
        self.g_x = np.asarray(g_x, dtype=np.float64)
        self.g_p = np.asarray(g_p, dtype=np.float64)

    @classmethod
    def from_requests(cls, r_eff: np.ndarray) -> GammaTable:
        """Dựng bảng từ mẫu r_eff (float[n], %); bỏ giá trị không hữu hạn.

        Raises:
            ValueError: Không còn mẫu hữu hạn nào.
        """
        r = np.asarray(r_eff, dtype=np.float64)
        r = np.sort(r[np.isfinite(r)])
        if len(r) == 0:
            raise ValueError("r_eff rỗng")
        g_x = np.unique(r)
        g_p = (len(r) - np.searchsorted(r, g_x, side="right")) / len(r)
        return cls(g_x, g_p)

    def gamma(self, x: np.ndarray) -> np.ndarray:
        """Γ(x) cho mảng headroom x (điểm %), shape giữ nguyên."""
        x = np.asarray(x, dtype=np.float64)
        i = np.searchsorted(self.g_x, x, side="right")
        # P(r > x): trước mốc đầu thì mọi mẫu đều > x.
        p = np.where(i > 0, self.g_p[np.maximum(i - 1, 0)], 1.0)
        return np.where(x > 0, x * p, 0.0)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Trả `(g_x float64[L], g_p float64[L])` cho numba."""
        return self.g_x, self.g_p


def q_cpu(inst_fit: pd.DataFrame) -> float:
    """q_cpu = median r_cpu (%) trên fit, instance điển hình cho metric Fragmentation (§5.3)."""
    return float(np.median(inst_fit["r_cpu"].to_numpy(np.float64)))


def save_fit_tables(
    path: Path,
    km: KaplanMeier,
    rho: dict[int, float],
    gamma: GammaTable,
    q: float,
    fit_end_s: int,
) -> None:
    """Ghi `fit_tables.npz`.

    Khoá: `km_times[G, L], km_surv[G, L], km_lens[G]`, `rho_keys[int64], rho_values`,
    `gamma_x, gamma_p`, `q_cpu`, `fit_end_s` (giây).
    """
    times, surv, lens = km.arrays()
    keys = np.array(sorted(rho), dtype=np.int64)
    np.savez(
        Path(path),
        km_times=times,
        km_surv=surv,
        km_lens=lens,
        rho_keys=keys,
        rho_values=np.array([rho[int(k)] for k in keys], dtype=np.float64),
        gamma_x=gamma.g_x,
        gamma_p=gamma.g_p,
        q_cpu=np.float64(q),
        fit_end_s=np.int64(fit_end_s),
    )


def load_fit_tables(path: Path) -> dict[str, Any]:
    """Đọc `fit_tables.npz`; `rho` trả về dạng dict task_type → ρ (key -1 là pooled).

    Raises:
        FileNotFoundError: Không thấy file.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy fit tables: {path}")
    with np.load(path) as z:
        out: dict[str, Any] = {k: z[k] for k in z.files}
    out["rho"] = {
        int(k): float(v) for k, v in zip(out.pop("rho_keys"), out.pop("rho_values"), strict=True)
    }
    out["q_cpu"] = float(out["q_cpu"])
    out["fit_end_s"] = int(out["fit_end_s"])
    return out
