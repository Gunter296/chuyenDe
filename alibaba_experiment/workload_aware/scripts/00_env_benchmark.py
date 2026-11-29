"""Stage 00: kiểm tra môi trường và benchmark ước lượng thời gian chạy (Spec §12.3).

Chạy: `python scripts/00_env_benchmark.py [--budget B|A|smoke]`.
In `env_report()`, cảnh báo khi RAM trống < 8 GB hoặc không nhận GPU (kèm hướng dẫn driver NVIDIA
>= 522 và `nvidia-smi`). Nếu cache của budget đã có thì đo 1 epoch GNN+GRU và 1 run simulator
(N mặc định, `benchmark.sim_bins` bin), ngoại suy tổng thời gian stage 03-05 và ghi
`results/benchmark.json` (đã scope theo budget). Ước lượng vượt `benchmark.max_hours` giờ thì khuyến
nghị `--budget A`. Chưa có cache thì chỉ kiểm tra môi trường (chạy lại sau stage 02).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.benchmark import estimate_total  # noqa: E402
from wa.config import apply_budget_scope, load_config  # noqa: E402
from wa.env import env_report  # noqa: E402
from wa.runner import setup_logging  # noqa: E402
from wa.sim.experiments import benchmark_sim_run  # noqa: E402
from wa.train.predict import benchmark_gnn_epoch  # noqa: E402

logger = logging.getLogger("env_benchmark")
_CACHE_FILES = ("machines.json", "machine_bins.parquet", "fit_tables.npz", "scalers.json")
_FMT_H = "{:.1f} giờ"


def env_warnings(report: dict, cfg: dict) -> list[str]:
    """Danh sách cảnh báo môi trường (Spec §12.3).

    Args:
        report: Kết quả `env_report()`.
        cfg: Cấu hình (khối `benchmark`: `min_free_ram_gb`, `min_nvidia_driver`).

    Returns:
        Các dòng cảnh báo; rỗng nếu môi trường ổn.
    """
    bench = cfg["benchmark"]
    out = []
    if report["ram_free_gb"] < float(bench["min_free_ram_gb"]):
        out.append(
            f"RAM trống {report['ram_free_gb']} GB < {bench['min_free_ram_gb']} GB: "
            "đóng bớt ứng dụng trước khi chạy stage 01 và 05, nếu không dễ hết bộ nhớ."
        )
    if not report["cuda_available"]:
        out.append(
            "Không nhận GPU CUDA: pipeline vẫn chạy trên CPU nhưng chậm hơn nhiều. Cập nhật driver "
            f"NVIDIA >= {bench['min_nvidia_driver']} (cho CUDA 11.8+/12.x), kiểm tra bằng "
            "`nvidia-smi`, và cài torch bản CUDA (xem README)."
        )
    return out


def cache_ready(cache: Path) -> bool:
    """True nếu cache và snapshot `full` của budget đã dựng xong (sau stage 01-02)."""
    snaps = cache / "snapshots" / "full"
    return all((cache / f).is_file() for f in _CACHE_FILES) and snaps.is_dir()


def main() -> None:
    """In báo cáo môi trường, chạy benchmark nếu có cache, ghi `benchmark.json`."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    args = ap.parse_args()
    cfg = load_config()
    apply_budget_scope(cfg, args.budget)
    res = Path(cfg["results_dir"])
    setup_logging(res / "env_benchmark.log")

    report = env_report()
    logger.info("Môi trường: %s", json.dumps(report, ensure_ascii=False))
    for w in env_warnings(report, cfg):
        logger.warning(w)
    out = {"budget": args.budget, "env": report, "bench": None, "estimate": None}

    if not cache_ready(cfg["cache_dir"]):
        logger.warning(
            "Chưa có cache %s: bỏ qua benchmark. Chạy stage 01-02 rồi chạy lại stage 00.",
            cfg["cache_dir"],
        )
    else:
        n = (
            int(cfg["budget"]["smoke"]["N"])
            if args.budget == "smoke"
            else int(cfg["sim"]["N_default"])
        )
        gnn = benchmark_gnn_epoch(cfg)
        sim_s = benchmark_sim_run(cfg, n)
        est = estimate_total(args.budget, cfg, gnn["epoch_s"], sim_s, n)
        out["bench"] = {
            **gnn,
            "sim_run_s": sim_s,
            "sim_N": n,
            "sim_bins": cfg["benchmark"]["sim_bins"],
        }
        out["estimate"] = est
        logger.info("1 epoch GNN+GRU: %.1f s (%d block)", gnn["epoch_s"], gnn["n_blocks"])
        logger.info(
            "1 run simulator N=%d trên %d bin: %.1f s", n, cfg["benchmark"]["sim_bins"], sim_s
        )
        logger.info(
            "Ước lượng stage 03-05 (budget %s, chưa gồm stage 01-02): %s thường gặp, %s xấu nhất",
            args.budget,
            _FMT_H.format(est["hours"]),
            _FMT_H.format(est["hours_worst"]),
        )
        if est["hours"] > float(cfg["benchmark"]["max_hours"]):
            logger.warning(
                "Ước lượng %s vượt %s giờ: khuyến nghị chạy với `--budget A` (chỉ tune MOMS cho "
                "GNN+GRU).",
                _FMT_H.format(est["hours"]),
                cfg["benchmark"]["max_hours"],
            )
    res.mkdir(parents=True, exist_ok=True)
    (res / "benchmark.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    logger.info("Đã ghi %s", res / "benchmark.json")


if __name__ == "__main__":
    main()
