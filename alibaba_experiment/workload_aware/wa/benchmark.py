"""Ngoại suy tổng thời gian chạy từ benchmark ngắn (Spec §12.3).

Từ thời gian 1 epoch GNN+GRU và 1 run simulator (đo ở `scripts/00_env_benchmark.py`), ước lượng
thời gian các stage 03 (forecast), 04 (tune) và 05 (sched) của một budget. Stage 01-02 (dựng
cache) không nằm trong ước lượng vì chỉ chạy một lần và phụ thuộc tốc độ đĩa.
"""

from __future__ import annotations

from typing import Any

from wa.config import split_bounds
from wa.sched.provider import PERFECT_B, SOURCES
from wa.sim.experiments import (
    SELECT_OR_IMB,
    RunSpec,
    n_workers,
    sched_matrix,
    tune_matrix,
)
from wa.train.predict import MODEL_REGISTRY, seeds_for

_HOUR_S = 3600.0  # giây trong một giờ


def _sim_seconds(
    specs: list[RunSpec], cfg: dict[str, Any], per_bin_s: float, n_bench: int
) -> float:
    """Tổng giây (song song hoá) của một danh sách spec simulator.

    Công thức (giả định chi phí tuyến tính theo số bin và số máy N):
    `t(spec) = per_bin_s * (số bin đo + warmup_bins) * N / n_bench`;
    tổng chia cho số tiến trình song song `n_workers`. Spec `scal` chỉ đo 1 bin (Spec §6.5).

    Args:
        specs: Danh sách `RunSpec`.
        cfg: Cấu hình (đã scope theo budget).
        per_bin_s: Giây mỗi bin (đã gồm warm-up) ở N = `n_bench`.
        n_bench: N lúc đo benchmark.

    Returns:
        Số giây ước lượng.
    """
    bounds = split_bounds(int(cfg["n_bins"]))
    warm = int(cfg["sim"]["warmup_bins"])
    total = 0.0
    for s in specs:
        lo, hi = bounds[s.split]
        n_meas = 1 if s.exp == "scal" else hi - lo
        total += per_bin_s * (n_meas + warm) * s.N / n_bench
    return total / n_workers(cfg)


def estimate_total(
    budget: str,
    cfg: dict[str, Any],
    gnn_epoch_s: float,
    sim_run_s: float,
    sim_n: int,
) -> dict[str, Any]:
    """Ước lượng thời gian stage 03-05 của `budget` (Spec §12.3).

    Forecast: mỗi run GNN+GRU tốn `gnn_epoch_s * max_epochs * f` (f = `gnn_epoch_fraction` cho
    ước lượng thường gặp, 1.0 cho xấu nhất); run GRU/RNN tốn `non_gnn_cost_ratio` lần; Naive coi
    là 0. Tune và sched: xem `_sim_seconds`; `per_bin_s = sim_run_s / (sim_bins + warmup_bins)`.

    Args:
        budget: `B`, `A` hoặc `smoke`.
        cfg: Cấu hình đã scope theo budget (`apply_budget_scope`).
        gnn_epoch_s: Giây của 1 epoch GNN+GRU.
        sim_run_s: Giây của 1 run simulator đo trên `benchmark.sim_bins` bin.
        sim_n: N dùng khi đo `sim_run_s`.

    Returns:
        dict `stage_s` (thường gặp: `03`, `04`, `05`, `total`), `stage_worst_s` (cùng khoá),
        `hours` và `hours_worst`.
    """
    bench = cfg["benchmark"]
    max_epochs = int(cfg["train"]["max_epochs"])
    per_bin = sim_run_s / (int(bench["sim_bins"]) + int(cfg["sim"]["warmup_bins"]))

    def forecast(frac: float) -> float:
        total = 0.0
        for name, spec in MODEL_REGISTRY.items():
            if spec.kind == "naive":
                continue
            ratio = 1.0 if spec.kind == "gnn" else float(bench["non_gnn_cost_ratio"])
            total += len(seeds_for(name, cfg)) * gnn_epoch_s * max_epochs * frac * ratio
        return total

    # selected giả: chỉ để sinh ma trận (khoá + w + tau), số run không phụ thuộc giá trị.
    dummy = {k: {"w": [1.0, 0.0, 0.0], "tau": 0.5} for k in (*SOURCES, PERFECT_B, SELECT_OR_IMB)}
    tune_s = _sim_seconds(tune_matrix(budget, cfg), cfg, per_bin, sim_n)
    sched_s = _sim_seconds(sched_matrix(budget, cfg, dummy), cfg, per_bin, sim_n)

    def pack(frac: float) -> dict[str, float]:
        st = {"03": forecast(frac), "04": tune_s, "05": sched_s}
        return {**st, "total": sum(st.values())}

    typical = pack(float(bench["gnn_epoch_fraction"]))
    worst = pack(1.0)
    return {
        "stage_s": typical,
        "stage_worst_s": worst,
        "hours": typical["total"] / _HOUR_S,
        "hours_worst": worst["total"] / _HOUR_S,
    }
