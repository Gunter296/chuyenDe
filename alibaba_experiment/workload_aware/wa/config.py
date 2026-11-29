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
DEFAULT_DATA_DIR = "../../data"  # tính từ WA_ROOT = ROOT/alibaba_experiment/workload_aware
_DAY_S = 86400  # giây trong một ngày
CACHE_STAGES = ("01", "02")  # stage dựng cache: marker nằm trong cache_dir


@lru_cache(maxsize=8)
def _load_cached(
    path: Path, data_dir_env: str | None, cache_env: str | None, results_env: str | None
) -> dict[str, Any]:
    """Đọc YAML một lần cho mỗi bộ (file, WA_DATA_DIR, WA_CACHE_DIR, WA_RESULTS_DIR).

    Khoá cache gồm cả biến môi trường, nên test monkeypatch các biến này vẫn thấy giá trị mới.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy file cấu hình: {path}")
    cfg: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    data_dir = Path(data_dir_env if data_dir_env is not None else DEFAULT_DATA_DIR)
    if not data_dir.is_absolute():
        data_dir = (WA_ROOT / data_dir).resolve()
    cfg["data_dir"] = data_dir
    cfg["cache_dir"] = Path(cache_env).resolve() if cache_env else WA_ROOT / "cache"
    cfg["results_dir"] = Path(results_env).resolve() if results_env else WA_ROOT / "results"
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
    env = os.environ
    return _load_cached(
        path, env.get("WA_DATA_DIR"), env.get("WA_CACHE_DIR"), env.get("WA_RESULTS_DIR")
    )


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Đọc YAML và thêm các đường dẫn tuyệt đối (bản sao sửa được của `get_config`).

    Args:
        path: File YAML; mặc định `configs/default.yaml`.

    Returns:
        dict cấu hình, thêm `data_dir` (từ biến môi trường `WA_DATA_DIR`, mặc định `../../data`
        tính từ WA), `cache_dir` (`WA_CACHE_DIR`, mặc định `WA/cache`), `results_dir`
        (`WA_RESULTS_DIR`, mặc định `WA/results`), đều là Path tuyệt đối. Mỗi lần gọi trả một
        bản sao sâu, nên người gọi sửa thoải mái mà không ảnh hưởng cache.

    Raises:
        FileNotFoundError: Nếu file cấu hình không tồn tại.
    """
    return copy.deepcopy(get_config(path))


def scope_results_to_budget(cfg: dict[str, Any], budget: str) -> Path:
    """Đưa `cfg["results_dir"]` vào thư mục riêng của budget (tại chỗ, tránh trộn kết quả).

    Mọi budget (`A`, `B`, `smoke`) ghi vào `results/{budget}/` (row #13 của
    `docs/plan-spec-conflicts.md`): marker `DONE` của stage, `progress.log`, `forecast/`, `tune/`,
    `sched/`, `report/` và `benchmark.json` của một budget không bao giờ bị budget khác đọc lại hay
    bỏ qua. `WA_RESULTS_DIR` (nếu có) là gốc thay cho `results/`. Cache thì khác, xem
    `scope_cache_to_budget`.

    Args:
        cfg: Cấu hình sửa được (từ `load_config`); khoá `results_dir` được cập nhật.
        budget: Tên budget (`B`, `A`, `smoke`).

    Returns:
        `results_dir` mới (Path tuyệt đối).
    """
    cfg["results_dir"] = Path(cfg["results_dir"]) / budget
    return Path(cfg["results_dir"])


def scope_cache_to_budget(cfg: dict[str, Any], budget: str) -> Path:
    """Đưa `cfg["cache_dir"]` vào thư mục riêng của budget (tại chỗ, tránh trộn cache).

    Khác `scope_results_to_budget`: cache phụ thuộc số machine (smoke 10 machine,
    full trace), nên chỉ `A` và `B` chia sẻ `cache/`; smoke ghi vào `cache/smoke/` để không ghi đè
    hay tái dùng cache 200 machine thật (các stage bỏ qua khi file đã tồn tại).

    Args:
        cfg: Cấu hình sửa được (từ `load_config`); khoá `cache_dir` được cập nhật.
        budget: Tên budget (`B`, `A`, `smoke`).

    Returns:
        `cache_dir` mới (Path tuyệt đối).
    """
    if budget not in ("A", "B"):
        cfg["cache_dir"] = Path(cfg["cache_dir"]) / budget
    return Path(cfg["cache_dir"])


def apply_budget_scope(cfg: dict[str, Any], budget: str) -> None:
    """Áp budget lên cấu hình (tại chỗ): đường dẫn, và kích thước dữ liệu cho smoke (Spec §12.3).

    Mọi budget: scope `results_dir` và `cache_dir`. Riêng `smoke` ghi đè `n_machines`,
    `n_bins = days * 86400 // bin_s` (full trace 8 ngày = 2304 bin, split 70/5/5/20 như B qua
    `split_bounds(n_bins)`), `trace_end_s = days * 86400` và `sim.N_robust` từ `budget.smoke`.
    Biến môi trường `WA_SMOKE_DAYS` ghi đè `days` (chỉ để test với dữ liệu tổng hợp nhỏ).
    Seed, epoch và lưới tune do `03_forecast.apply_budget` và `wa.sim.experiments` xử lý.

    Args:
        cfg: Cấu hình sửa được (từ `load_config`).
        budget: `B`, `A` hoặc `smoke`.

    Raises:
        ValueError: Budget không có trong `cfg["budget"]`.
    """
    if budget not in cfg["budget"]:
        raise ValueError(f"Budget không hợp lệ: {budget!r}; chọn từ {sorted(cfg['budget'])}")
    scope_results_to_budget(cfg, budget)
    scope_cache_to_budget(cfg, budget)
    if budget == "smoke":
        sm = cfg["budget"]["smoke"]
        day_s = int(os.environ.get("WA_SMOKE_DAYS", sm["days"])) * _DAY_S
        cfg["n_machines"] = int(sm["n_machines"])
        cfg["n_bins"] = day_s // int(cfg["bin_s"])
        cfg["trace_end_s"] = day_s
        cfg["sim"] = {**cfg["sim"], "N_robust": [int(n) for n in sm["N_robust"]]}


def stage_dir(cfg: dict[str, Any], stage: str) -> Path:
    """Thư mục marker `DONE` của một stage của `run_all` (Spec §12.3).

    Stage 01-02 dựng cache nên marker nằm cạnh cache (`cache_dir/stages/NN`); các stage còn lại
    nằm trong kết quả (`results_dir/stages/NN`). Cả hai đều đã scope theo budget.

    Args:
        cfg: Cấu hình đã qua `apply_budget_scope`.
        stage: Mã stage hai chữ số (`00`..`06`).

    Returns:
        Đường dẫn thư mục marker.
    """
    base = cfg["cache_dir"] if stage in CACHE_STAGES else cfg["results_dir"]
    return Path(base) / "stages" / stage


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
