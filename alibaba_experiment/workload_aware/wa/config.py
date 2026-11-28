"""Đọc cấu hình `configs/default.yaml`, đường dẫn dữ liệu và mốc chia split (Spec §12, §4)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

WA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = WA_ROOT / "configs" / "default.yaml"
DEFAULT_DATA_DIR = "../data"  # tính từ WA_ROOT


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Đọc YAML và thêm các đường dẫn tuyệt đối.

    Args:
        path: File YAML; mặc định `configs/default.yaml`.

    Returns:
        dict cấu hình, thêm `data_dir` (từ biến môi trường `WA_DATA_DIR`, mặc định `../data`
        tính từ WA), `cache_dir`, `results_dir` (đều là Path tuyệt đối).

    Raises:
        FileNotFoundError: Nếu file cấu hình không tồn tại.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy file cấu hình: {path}")
    cfg: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    data_dir = Path(os.environ.get("WA_DATA_DIR", DEFAULT_DATA_DIR))
    if not data_dir.is_absolute():
        data_dir = (WA_ROOT / data_dir).resolve()
    cfg["data_dir"] = data_dir
    cfg["cache_dir"] = WA_ROOT / "cache"
    cfg["results_dir"] = WA_ROOT / "results"
    return cfg


def split_bounds(n_bins: int = 2304) -> dict[str, tuple[int, int]]:
    """Tính khoảng bin half-open của fit/val/cal/test (Spec §4).

    Mốc: fit_end = n*70//100, val_end = n*75//100, cal_end = n*80//100.

    Args:
        n_bins: Tổng số bin (mỗi bin 300 giây).

    Returns:
        dict `fit/val/cal/test` -> (start, end) theo bin, half-open.
    """
    pct = load_config()["split_pct"]
    fit_end = n_bins * pct["fit_end"] // 100
    val_end = n_bins * pct["val_end"] // 100
    cal_end = n_bins * pct["cal_end"] // 100
    return {
        "fit": (0, fit_end),
        "val": (fit_end, val_end),
        "cal": (val_end, cal_end),
        "test": (cal_end, n_bins),
    }
