"""Đọc cấu hình `configs/default.yaml`, đường dẫn dữ liệu và mốc chia split (Spec §12, §4)."""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

WA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = WA_ROOT / "configs" / "default.yaml"
DEFAULT_DATA_DIR = "../data"  # tính từ WA_ROOT


@lru_cache(maxsize=8)
def _load_cached(path: Path, data_dir_env: str | None) -> dict[str, Any]:
    """Đọc YAML một lần cho mỗi cặp (file, WA_DATA_DIR).

    Khoá cache gồm cả biến môi trường, nên test monkeypatch `WA_DATA_DIR` vẫn thấy giá trị mới.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy file cấu hình: {path}")
    cfg: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    data_dir = Path(data_dir_env if data_dir_env is not None else DEFAULT_DATA_DIR)
    if not data_dir.is_absolute():
        data_dir = (WA_ROOT / data_dir).resolve()
    cfg["data_dir"] = data_dir
    cfg["cache_dir"] = WA_ROOT / "cache"
    cfg["results_dir"] = WA_ROOT / "results"
    return cfg


def get_config(path: Path | None = None) -> dict[str, Any]:
    """Cấu hình dùng chung đã cache (chỉ đọc), cho giá trị mặc định ở hot path.

    Chi phí khoảng micro giây mỗi lần gọi (không đọc lại YAML). **Không được sửa** dict trả
    về; cần bản sửa được thì dùng `load_config`. Hot path (simulator, Task 9–10) vẫn nên
    truyền tham số tường minh.

    Args:
        path: File YAML; mặc định `configs/default.yaml`.

    Returns:
        dict cấu hình như `load_config` nhưng là cùng một object giữa các lần gọi.

    Raises:
        FileNotFoundError: Nếu file cấu hình không tồn tại.
    """
    path = Path(path).resolve() if path is not None else DEFAULT_CONFIG
    return _load_cached(path, os.environ.get("WA_DATA_DIR"))


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Đọc YAML và thêm các đường dẫn tuyệt đối (bản sao sửa được của `get_config`).

    Args:
        path: File YAML; mặc định `configs/default.yaml`.

    Returns:
        dict cấu hình, thêm `data_dir` (từ biến môi trường `WA_DATA_DIR`, mặc định `../data`
        tính từ WA), `cache_dir`, `results_dir` (đều là Path tuyệt đối). Mỗi lần gọi trả một
        bản sao sâu, nên người gọi sửa thoải mái mà không ảnh hưởng cache.

    Raises:
        FileNotFoundError: Nếu file cấu hình không tồn tại.
    """
    return copy.deepcopy(get_config(path))


def scope_results_to_budget(cfg: dict[str, Any], budget: str) -> Path:
    """Đưa `cfg["results_dir"]` vào thư mục riêng của budget (tại chỗ, tránh trộn kết quả).

    Budget `B` (mặc định của plan) giữ nguyên `results/`. Budget `A` cũng giữ nguyên vì stage
    forecasting không đổi (A chỉ khác ở tune MOMS, Spec §12.1). Mọi budget khác (ví dụ `smoke`)
    ghi vào `results/{budget}/`, nên `DONE` của smoke không làm run thật bị bỏ qua.

    Args:
        cfg: Cấu hình sửa được (từ `load_config`); khoá `results_dir` được cập nhật.
        budget: Tên budget (`B`, `A`, `smoke`).

    Returns:
        `results_dir` mới (Path tuyệt đối).
    """
    if budget not in ("A", "B"):
        cfg["results_dir"] = Path(cfg["results_dir"]) / budget
    return Path(cfg["results_dir"])


def split_bounds(n_bins: int = 2304) -> dict[str, tuple[int, int]]:
    """Tính khoảng bin half-open của fit/val/cal/test (Spec §4).

    Mốc: fit_end = n*70//100, val_end = n*75//100, cal_end = n*80//100.

    Args:
        n_bins: Tổng số bin (mỗi bin 300 giây).

    Returns:
        dict `fit/val/cal/test` -> (start, end) theo bin, half-open.
    """
    pct = get_config()["split_pct"]
    fit_end = n_bins * pct["fit_end"] // 100
    val_end = n_bins * pct["val_end"] // 100
    cal_end = n_bins * pct["cal_end"] // 100
    return {
        "fit": (0, fit_end),
        "val": (fit_end, val_end),
        "cal": (val_end, cal_end),
        "test": (cal_end, n_bins),
    }
