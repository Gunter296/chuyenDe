"""Dựng cache machine/container/instance và các bảng fit (Spec §3.1, §4.1, §4.2, §5.2, §5.3).

Chạy: `python scripts/01_build_cache.py [--budget B|A|smoke] [--instances-only]`.
Pass 1: coverage -> chọn machine; pass 2: gộp bin trên chỉ các machine đã chọn.
Phần instance: join batch_instance–batch_task, InstAgg, survival, ρ, Γ, q_cpu.
`--instances-only` bỏ qua pass 1–2 và đọc `machines.json` đã có. Budget `smoke` ghi vào
`cache/smoke/` (10 machine, full trace 8 ngày; Spec §12.3).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wa.config import apply_budget_scope, load_config, split_bounds, stage_dir  # noqa: E402
from wa.data.loaders import iter_csv  # noqa: E402
from wa.data.preprocess import (  # noqa: E402
    bin_container_usage,
    bin_machine_usage,
    container_assignment,
    coverage_by_machine,
    machines_with_container_usage,
    select_machines,
)
from wa.data.schema import SCHEMAS  # noqa: E402
from wa.data.stats_fit import (  # noqa: E402
    POOLED,
    GammaTable,
    fit_rho,
    q_cpu,
    save_fit_tables,
    select_fit,
)
from wa.data.survival import KaplanMeier, fit_survival_inputs  # noqa: E402
from wa.data.workload import build_instagg, join_tasks  # noqa: E402
from wa.runner import mark_stage_done, setup_logging  # noqa: E402

logger = logging.getLogger("build_cache")
_GB = 1024**3  # byte -> GB
_KEYS = ["job_name", "task_name"]
INST_COLS = [
    "task_name", "job_name", "task_type", "start_time", "end_time", "machine_id",
    "cpu_avg", "mem_avg",
]  # fmt: skip
TASK_COLS = ["task_name", "instance_num", "job_name", "plan_cpu", "plan_mem"]
# Cột của instances_*.parquet theo plan; instance_num thêm vào cho node task (§4.2).
CACHE_COLS = [
    "machine_id", "job_name", "task_name", "task_type", "start_time", "end_time", "censored",
    "r_cpu", "r_mem", "cpu_avg", "mem_avg", "instance_num",
]  # fmt: skip


def _stage(name: str, t0: float) -> None:
    """Log thời gian đã trôi và RAM của process (GB)."""
    rss = psutil.Process().memory_info().rss / _GB
    logger.info("%s xong: %.1f s, RAM %.2f GB", name, time.time() - t0, rss)


def _read_filtered(
    name: str, data_dir: Path, machines: set[str] | None, chunksize: int
) -> pd.DataFrame:
    """Đọc cả file theo chunk nhưng chỉ giữ dòng thuộc `machines`."""
    parts = list(iter_csv(name, data_dir, machines=machines, chunksize=chunksize))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=SCHEMAS[name])


def build_machine_cache(cfg: dict, t0: float) -> list[str]:
    """Pass 1 (coverage, chọn machine) và pass 2 (bin + parquet); trả danh sách machine."""
    cache: Path = cfg["cache_dir"]
    data_dir: Path = cfg["data_dir"]
    n_bins, chunk = cfg["n_bins"], cfg["io"]["chunksize"]

    cov = coverage_by_machine(data_dir, n_bins)
    _stage("Pass 1 coverage", t0)
    machines = select_machines(
        cov,
        machines_with_container_usage(data_dir),
        n=cfg["n_machines"],
        seed=cfg["machine_seed"],
        min_cov=cfg["min_coverage"],
    )
    (cache / "machines.json").write_text(json.dumps(machines), encoding="utf-8")
    sel = set(machines)
    logger.info("Chọn %d machine", len(machines))
    _stage("Chọn machine", t0)

    mu = _read_filtered("machine_usage_bigger", data_dir, sel, chunk)
    bin_machine_usage(mu, n_bins).reset_index().to_parquet(cache / "machine_bins.parquet")
    del mu
    _stage("Pass 2 machine_usage", t0)

    cu = _read_filtered("container_usage", data_dir, sel, chunk)
    bin_container_usage(cu, n_bins).reset_index().to_parquet(cache / "container_bins.parquet")
    del cu
    _stage("Pass 2 container_usage", t0)

    # Không lọc meta theo machine trước: phải thấy cả bản ghi chuyển sang machine ngoài tập.
    meta = _read_filtered("container_meta", data_dir, None, chunk)
    container_assignment(meta, n_bins, sel).to_parquet(cache / "container_assign.parquet")
    _stage("Pass 2 container_meta", t0)
    return machines


def build_instance_cache(cfg: dict, machines: list[str], t0: float) -> None:
    """Join instance–task, ghi instances_*/instagg parquet và fit_tables.npz."""
    cache: Path = cfg["cache_dir"]
    data_dir: Path = cfg["data_dir"]
    n_bins, chunk = cfg["n_bins"], cfg["io"]["chunksize"]
    bin_s, trace_end_s = cfg["bin_s"], cfg["trace_end_s"]
    # Mọi bảng fit (và median điền plan rỗng) chỉ dùng thông tin trước ranh giới fit (§3.2).
    fit_end_s = split_bounds(n_bins)["fit"][1] * bin_s

    parts = iter_csv("batch_instance", data_dir, usecols=INST_COLS, chunksize=chunk)
    inst = pd.concat(list(parts), ignore_index=True)
    logger.info("batch_instance: %d dòng, %d job", len(inst), inst["job_name"].nunique())
    if not (inst["start_time"] < fit_end_s).any():
        # Cửa sổ dữ liệu quá ngắn (trace thật: batch_instance chỉ bắt đầu từ giây 85.997) nên
        # không có instance nào trước fit_end và Kaplan-Meier không fit được.
        raise ValueError(
            f"Không có instance nào bắt đầu trước fit_end_s = {fit_end_s} s trong cửa sổ dữ liệu "
            f"({cfg['n_bins']} bin); trên trace thật batch_instance bắt đầu từ giây 85.997 "
            "nên cần dùng toàn bộ trace (xem README mục 5)."
        )
    _stage("Đọc batch_instance", t0)

    # batch_task có 4,2 triệu job: chỉ giữ job có instance để join không tốn RAM.
    jobs = set(inst["job_name"].unique())
    task = pd.concat(
        [
            c[c["job_name"].isin(jobs)]
            for c in iter_csv("batch_task", data_dir, usecols=TASK_COLS, chunksize=chunk)
        ],
        ignore_index=True,
    )
    _stage("Đọc batch_task", t0)

    # Tỉ lệ join theo instance (F1, kỳ vọng 1.0).
    cnt = inst.groupby(_KEYS).size().rename("n").reset_index()
    hit = cnt.merge(task[_KEYS].drop_duplicates(), on=_KEYS, how="left", indicator=True)
    rate = hit.loc[hit["_merge"] == "both", "n"].sum() / max(int(hit["n"].sum()), 1)
    logger.info("Tỉ lệ join instance -> task: %.6f (kỳ vọng 1.0)", rate)

    del cnt, hit
    joined = join_tasks(inst, task, cpu_cores=cfg["cpu_cores"], fit_end_s=fit_end_s)
    del inst, task
    n_cens = int(joined["censored"].sum())
    n_zero = int((joined["duration"] == 0).sum())
    logger.info("Instance censored (end_time = 0): %d (kỳ vọng khoảng 18.073)", n_cens)
    logger.info("Instance có end = start: %d", n_zero)
    joined = joined[CACHE_COLS]
    joined.to_parquet(cache / "instances_all.parquet")
    inst200 = joined[joined["machine_id"].isin(set(machines))].reset_index(drop=True)
    inst200.to_parquet(cache / "instances_200.parquet")
    logger.info("instances_200: %d dòng", len(inst200))
    _stage("Ghi instances parquet", t0)

    build_instagg(inst200, n_bins, trace_end_s, bin_s).to_parquet(cache / "instagg.parquet")
    del inst200
    _stage("Ghi instagg", t0)

    km = KaplanMeier().fit(*fit_survival_inputs(joined, fit_end_s))
    rho = fit_rho(select_fit(joined, fit_end_s, completed=True))
    started = select_fit(joined, fit_end_s, completed=False)
    # r_eff = ρ_τ · r_cpu (§5.3); type không có trong ρ dùng pooled.
    rho_j = started["task_type"].map(rho).fillna(rho[POOLED]).to_numpy()
    gamma = GammaTable.from_requests(rho_j * started["r_cpu"].to_numpy())
    q = q_cpu(started)
    save_fit_tables(cache / "fit_tables.npz", km, rho, gamma, q, fit_end_s)
    logger.info("q_cpu = %.4f %%; ρ pooled = %.3f; fit_end_s = %d", q, rho[POOLED], fit_end_s)
    _stage("Ghi fit_tables", t0)


def main() -> None:
    """Chạy phần machine/container (trừ khi `--instances-only`) rồi phần instance."""
    # Console Windows mặc định cp1252: không in được help/log tiếng Việt.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", default="B", choices=["B", "A", "smoke"])
    ap.add_argument("--instances-only", action="store_true", help="dùng machines.json đã có")
    args = ap.parse_args()
    cfg = load_config()
    apply_budget_scope(cfg, args.budget)
    cache: Path = cfg["cache_dir"]
    cache.mkdir(parents=True, exist_ok=True)
    setup_logging(cache / "build_cache.log")
    t0 = time.time()

    if args.instances_only:
        path = cache / "machines.json"
        if not path.is_file():
            raise FileNotFoundError(f"--instances-only cần {path}; chạy bản đầy đủ trước")
        machines = json.loads(path.read_text(encoding="utf-8"))
    else:
        machines = build_machine_cache(cfg, t0)
    build_instance_cache(cfg, machines, t0)
    mark_stage_done(stage_dir(cfg, "01"))


if __name__ == "__main__":
    main()
