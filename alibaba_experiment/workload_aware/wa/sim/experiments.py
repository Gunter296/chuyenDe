"""Ma trận thí nghiệm tune MOMS (stage 04) và scheduling (stage 05) (Spec §5.3 D15, §6.5, §12.1).

Mọi ma trận sinh từ `configs/default.yaml` (`budget.B`, `budget.A`, `budget.smoke`). Mỗi spec
là một run độc lập, ghi vào thư mục riêng và bọc bởi `run_once` (có `DONE` thì bỏ qua, run dở bị
xoá, Spec §12.3). Tune chỉ chạy trên cal với seed tune; không bao giờ chạm test (chống "chỉnh
theo test", §12.3).

Quyết định người dùng 2026-11-29: tập policy có 10 phần tử (Random, FF, BF, LL, MOMS x 5 nguồn,
Full Oracle); spec §12.1 ghi nhầm 11. Do đó: chính 10 x 10 = 100, robustness 10 x 4 x 3 = 120.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import gc
import hashlib
import json
import logging
import os
import signal
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wa.config import split_bounds
from wa.data.stats_fit import GammaTable, load_fit_tables
from wa.runner import DONE_NAME, run_once
from wa.sched.policies import (
    MOMS,
    BestFit,
    FirstFit,
    FullOracleMOMS,
    LeastLoaded,
    RandomPolicy,
    SimContext,
)
from wa.sched.provider import PERFECT_B, SOURCES, ForecastProvider, NoisyProvider
from wa.sched.state import container_mem_req_matrix
from wa.sim.metrics import compute_metrics, or_calibration, per_bin_series
from wa.sim.simulator import simulate
from wa.sim.stream import load_stream
from wa.train.predict import get_store, residual_vectors

logger = logging.getLogger(__name__)

BASELINES = ("random", "ff", "bf", "ll")
# Biến thể ablation MOMS (Spec §6.5) -> tên policy trong RunSpec.
ABLATIONS = ("moms_or_only", "moms_or_imb", "moms_gauss", "moms_max_h")
SELECT_OR_IMB = "gnn_gru_or_imb"  # khoá trong selected.json: tune lại với w3 = 0 (§6.5)
_TIE_TOL = 1e-12  # sai số khi so sánh hoà của số thực


@dataclass(frozen=True)
class RunSpec:
    """Một run simulator (Spec §12.1).

    Attributes:
        exp: `tune`, `main`, `robust`, `noise`, `ablation`, `scal` hoặc `bench` (benchmark).
        policy: `random, ff, bf, ll, moms, full_oracle` hoặc một biến thể trong `ABLATIONS`.
        source: Nguồn B̂ (một trong `SOURCES`); None với baseline không dùng dự báo.
        w: (w1, w2, w3) của MOMS; None với policy khác.
        tau: τ_OR của MOMS; None với policy khác.
        or_mode: `joint`, `max` hoặc `gauss`.
        N: Số máy của sub-cluster.
        theta: Ngưỡng θ_cpu của scheduler (%).
        kappa: Hệ số nhiễu κ (§6.5); None nếu không thêm nhiễu.
        seed: Seed (sub-cluster, checkpoint forecasting, RNG policy).
        split: `cal` (tune) hoặc `test`.
    """

    exp: str
    policy: str
    source: str | None
    w: tuple[float, float, float] | None
    tau: float | None
    or_mode: str
    N: int  # noqa: N815 - ký hiệu N của spec
    theta: float
    kappa: float | None
    seed: int
    split: str


# ------------------------------------------------------------------------------ ma trận


def simplex_grid(step: float) -> list[tuple[float, float, float]]:
    """Lưới simplex (w1, w2, w3) với w1 + w2 + w3 = 1, bước `step` (Spec §5.3).

    Args:
        step: Bước lưới, 1/step phải nguyên (0,25 cho 15 tổ hợp).

    Returns:
        Danh sách tổ hợp, thứ tự từ điển theo (w1, w2), làm tròn 12 chữ số.

    Raises:
        ValueError: step không thuộc (0, 1] hoặc 1/step không nguyên.
    """
    n = round(1.0 / step) if step > 0 else 0
    if not 0 < step <= 1 or abs(n * step - 1.0) > 1e-9:
        raise ValueError(f"step phải thuộc (0, 1] và 1/step nguyên, nhận {step}")
    return [
        (round(i / n, 12), round(j / n, 12), round((n - i - j) / n, 12))
        for i in range(n + 1)
        for j in range(n + 1 - i)
    ]


def _budget_cfg(budget: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Tra khối budget; raise ValueError nếu không có."""
    if budget not in cfg["budget"]:
        raise ValueError(f"Budget không hợp lệ: {budget!r}; chọn từ {sorted(cfg['budget'])}")
    return cfg["budget"][budget]


def _seeds(budget: str, cfg: dict[str, Any], key: str) -> list[int]:
    """Seed theo budget: smoke dùng `budget.smoke.seeds`, còn lại lấy `seeds[key]`."""
    if budget == "smoke":
        return [int(s) for s in cfg["budget"]["smoke"]["seeds"]]
    return [int(s) for s in cfg["seeds"][key]]


def _n_default(budget: str, cfg: dict[str, Any]) -> int:
    """N mặc định (40; smoke lấy từ `budget.smoke.N`)."""
    return int(cfg["budget"]["smoke"]["N"] if budget == "smoke" else cfg["sim"]["N_default"])


def tune_matrix(budget: str, cfg: dict[str, Any]) -> list[RunSpec]:
    """Ma trận tune MOMS trên cal, N = 40, kèm baseline LL (Spec §5.3 D15, §12.1).

    Budget B: 15 tổ hợp x 3 τ x seed {0, 1} x 5 nguồn = 450 spec MOMS. Budget A: chỉ nguồn
    `gnn_gru`. Thêm LL trên cal (mỗi seed một run) để có ràng buộc rejection.

    Args:
        budget: `B`, `A` hoặc `smoke`.
        cfg: Cấu hình (`budget`, `moms`, `sim`, `theta_cpu`, `seeds`).

    Returns:
        Danh sách `RunSpec` (exp = `tune`, split = `cal`).
    """
    bud = _budget_cfg(budget, cfg)
    src_cfg = bud.get("tune_sources", "all")
    sources = list(SOURCES) if src_cfg == "all" else list(src_cfg)
    seeds = [int(s) for s in bud["tune_seeds"]] if "tune_seeds" in bud else None
    if budget == "smoke":
        seeds = _seeds(budget, cfg, "tune")
    elif seeds is None:
        seeds = [int(s) for s in cfg["seeds"]["tune"]]
    grid = simplex_grid(float(bud.get("weight_step", cfg["moms"]["weight_step"])))
    n, theta = _n_default(budget, cfg), float(cfg["theta_cpu"])
    taus = bud.get("tau_or", cfg["moms"]["tau_or"])  # smoke chỉ dùng 1 τ (Spec §12.3)
    out = [
        RunSpec("tune", "moms", src, w, float(tau), "joint", n, theta, None, s, "cal")
        for src in sources
        for w in grid
        for tau in taus
        for s in seeds
    ]
    out += [
        RunSpec("tune", "ll", None, None, None, "joint", n, theta, None, s, "cal") for s in seeds
    ]
    _check_pool(out, budget, cfg)
    return out


def _check_pool(specs: list[RunSpec], budget: str, cfg: dict[str, Any]) -> None:
    """Kiểm N <= số máy sẵn có (smoke: `budget.smoke.n_machines`, khác: `n_machines`).

    Raises:
        ValueError: Có spec với N vượt pool; thông báo nêu experiment và N.
    """
    pool = int(cfg["budget"]["smoke"]["n_machines"] if budget == "smoke" else cfg["n_machines"])
    for s in specs:
        if pool < s.N:
            raise ValueError(
                f"Experiment {s.exp!r}: N = {s.N} vượt số máy sẵn có ({pool}) của budget "
                f"{budget!r}; chỉnh danh sách N trong cấu hình"
            )


def select_weights(df: pd.DataFrame, budget: str) -> dict[str, dict[str, Any]]:
    """Chọn (w, τ_OR) cho mỗi nguồn dự báo từ kết quả tune (Spec §5.3 D15).

    Với mỗi nguồn: lấy trung bình qua seed của từng (w, τ), rồi
      1. giữ tổ hợp có rejection <= max(rejection_LL_cal, 0.01);
      2. chọn overload_80 trung bình nhỏ nhất;
      3. hoà thì chọn util_cpu cao hơn (hoà tiếp: tổ hợp đứng trước trong thứ tự w, τ).
    Không tổ hợp nào thoả ràng buộc thì lấy tổ hợp có rejection nhỏ nhất, `constraint_met` =
    False (ghi cảnh báo). Thêm khoá `gnn_gru_or_imb`: cùng quy tắc nhưng chỉ xét w3 = 0 (ablation
    OR + Imb, §6.5), dùng lại các run tune sẵn có. Budget A: mọi nguồn dùng kết quả gnn_gru.

    Args:
        df: Cột `policy, source, w1, w2, w3, tau, seed, overload_80, rejection, util_cpu`;
            dòng baseline có `policy = "ll"`.
        budget: `B`, `A` hoặc `smoke`.

    Returns:
        dict nguồn -> `{w, tau, overload_80, util_cpu, rejection, constraint_met}`.

    Raises:
        ValueError: Thiếu baseline LL, hoặc nguồn không có dòng MOMS nào.
    """
    ll = df[df["policy"] == "ll"]
    if ll.empty:
        raise ValueError("Thiếu baseline LL trên cal: không đặt được ràng buộc rejection")
    rej_cap = max(float(ll["rejection"].mean()), 0.01)
    moms = df[df["policy"] == "moms"]
    keys = ["source", "w1", "w2", "w3", "tau"]
    agg = (
        moms.groupby(keys, sort=True)[["overload_80", "rejection", "util_cpu"]].mean().reset_index()
    )

    def pick(sub: pd.DataFrame) -> dict[str, Any]:
        ok = sub[sub["rejection"] <= rej_cap + _TIE_TOL]
        met = not ok.empty
        if not met:
            logger.warning("Không tổ hợp nào có rejection <= %.4f; lấy rejection nhỏ nhất", rej_cap)
            ok = sub[sub["rejection"] <= sub["rejection"].min() + _TIE_TOL]
        best_ov = ok["overload_80"].min()
        tied = ok[ok["overload_80"] <= best_ov + _TIE_TOL]
        row = tied.loc[tied["util_cpu"].idxmax()]  # idxmax lấy dòng đầu khi hoà
        return {
            "w": [float(row["w1"]), float(row["w2"]), float(row["w3"])],
            "tau": float(row["tau"]),
            "overload_80": float(row["overload_80"]),
            "util_cpu": float(row["util_cpu"]),
            "rejection": float(row["rejection"]),
            "constraint_met": bool(met),
        }

    out: dict[str, dict[str, Any]] = {}
    for src in sorted(agg["source"].unique()):
        out[str(src)] = pick(agg[agg["source"] == src])
    if "gnn_gru" not in out:
        raise ValueError("Kết quả tune thiếu nguồn gnn_gru")
    g3 = agg[(agg["source"] == "gnn_gru") & (agg["w3"].abs() < _TIE_TOL)]
    if not g3.empty:
        out[SELECT_OR_IMB] = pick(g3)
    if budget == "A":
        out = {s: dict(out["gnn_gru"]) for s in SOURCES} | {SELECT_OR_IMB: out[SELECT_OR_IMB]}
    return out


def _sel(selected: dict[str, dict[str, Any]], key: str) -> tuple[tuple[float, float, float], float]:
    """(w, τ) của một khoá trong `selected`; raise ValueError nếu thiếu."""
    if key not in selected:
        raise ValueError(f"selected thiếu khoá {key!r}; chạy script 04 trước")
    w = tuple(float(x) for x in selected[key]["w"])
    return (w[0], w[1], w[2]), float(selected[key]["tau"])


def sched_matrix(
    budget: str, cfg: dict[str, Any], selected: dict[str, dict[str, Any]]
) -> list[RunSpec]:
    """Ma trận thí nghiệm scheduling trên test (Spec §12.1, §6.5).

    Gồm: chính (10 policy x seed chính, N = 40, θ = 80); robustness ({N = 20, N = 80, θ = 70,
    θ = 90} x 10 policy x seed robustness, trọng số đã tune ở θ = 80); nhiễu (MOMS + gnn_gru x κ
    x seed robustness); ablation MOMS (4 biến thể x seed robustness); scalability (10 policy x
    N in {20, 40, 80, 200}, seed 0, đo latency trên 1 bin).

    Args:
        budget: `B`, `A` hoặc `smoke`.
        cfg: Cấu hình.
        selected: Kết quả `select_weights` (đọc từ `results/tune/selected.json`).

    Returns:
        Danh sách `RunSpec` (split = `test`).
    """
    _budget_cfg(budget, cfg)
    sim, theta0 = cfg["sim"], float(cfg["theta_cpu"])
    n0 = _n_default(budget, cfg)
    main_seeds, rob_seeds = _seeds(budget, cfg, "sched_main"), _seeds(budget, cfg, "sched_robust")

    def policies(n: int, theta: float, seed: int, exp: str) -> list[RunSpec]:
        out = [
            RunSpec(exp, p, None, None, None, "joint", n, theta, None, seed, "test")
            for p in BASELINES
        ]
        for src in SOURCES:
            w, tau = _sel(selected, src)
            out.append(RunSpec(exp, "moms", src, w, tau, "joint", n, theta, None, seed, "test"))
        w, tau = _sel(selected, PERFECT_B)  # Full Oracle dùng trọng số của Perfect-B
        out.append(
            RunSpec(exp, "full_oracle", PERFECT_B, w, tau, "joint", n, theta, None, seed, "test")
        )
        return out

    specs: list[RunSpec] = []
    for s in main_seeds:
        specs += policies(n0, theta0, s, "main")
    conditions = [(int(n), theta0) for n in sim["N_robust"]] + [
        (n0, float(t)) for t in sim["theta_robust"]
    ]
    for n, theta in conditions:
        for s in rob_seeds:
            specs += policies(n, theta, s, "robust")
    w, tau = _sel(selected, "gnn_gru")
    for kappa in sim["kappa"]:
        for s in rob_seeds:
            specs.append(
                RunSpec(
                    "noise", "moms", "gnn_gru", w, tau, "joint", n0, theta0, float(kappa), s, "test"
                )
            )
    w_imb, tau_imb = _sel(selected, SELECT_OR_IMB)
    variants = {
        "moms_or_only": ((1.0, 0.0, 0.0), tau, "joint"),  # chỉ OR: w = (1, 0, 0)
        "moms_or_imb": (w_imb, tau_imb, "joint"),  # tune lại với w3 = 0
        "moms_gauss": (w, tau, "gauss"),
        "moms_max_h": (w, tau, "max"),
    }
    for name, (vw, vtau, mode) in variants.items():
        for s in rob_seeds:
            specs.append(
                RunSpec("ablation", name, "gnn_gru", vw, vtau, mode, n0, theta0, None, s, "test")
            )
    scal_n = [int(n) for n in (*sim["N_robust"][:1], n0, *sim["N_robust"][1:], cfg["n_machines"])]
    for n in scal_n:
        specs += policies(n, theta0, rob_seeds[0], "scal")
    _check_pool(specs, budget, cfg)
    return specs


# ------------------------------------------------------------------------------ đường dẫn


def _label(spec: RunSpec) -> str:
    """Nhãn thư mục của policy (kèm nguồn, trọng số, τ khi cần để các spec không trùng)."""
    parts = [spec.policy]
    if spec.source is not None:
        parts.append(spec.source)
    if spec.w is not None and spec.exp == "tune":
        parts.append("w" + "-".join(f"{x:.2f}" for x in spec.w))
    if spec.tau is not None and spec.exp == "tune":
        parts.append(f"tau{spec.tau:g}")
    return "_".join(parts)


def run_dir(spec: RunSpec, cfg: dict[str, Any]) -> Path:
    """Thư mục kết quả của một spec (Spec §12.1; `results_dir` đã scope theo budget).

    Tune: `tune/{source|ll}/{policy}_.../seed{s}`; còn lại
    `sched/{exp}/{policy}_{source}/N{N}_th{θ}[_k{κ}]/seed{s}`.
    """
    base = Path(cfg["results_dir"])
    if spec.exp == "tune":
        return base / "tune" / (spec.source or "ll") / _label(spec) / f"seed{spec.seed}"
    cond = f"N{spec.N}_th{spec.theta:g}" + (f"_k{spec.kappa:g}" if spec.kappa is not None else "")
    return base / "sched" / spec.exp / _label(spec) / cond / f"seed{spec.seed}"


SPEC_META = "spec.json"  # hash + spec của run, kiểm tra khi resume (H1 scenario 3)


def spec_hash(spec: RunSpec) -> str:
    """Hash ngắn (12 ký tự hex) của toàn bộ spec, gồm (w, τ) lấy từ `selected.json`.

    Thư mục run sched không mã hoá w/τ (`run_dir`), nên hash này là thứ phân biệt kết quả của
    hai lần chọn trọng số khác nhau.

    Args:
        spec: Run cần hash.

    Returns:
        12 ký tự đầu của SHA-1 trên JSON chuẩn hoá của `asdict(spec)`.
    """
    canon = json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()[:12]


def _stored_hash(d: Path) -> str | None:
    """Hash spec đã lưu trong thư mục run; None nếu không đọc được.

    Ưu tiên `spec.json`; run cũ (trước khi có file này) dùng khoá `spec` trong `metrics.json`.
    """
    meta = d / SPEC_META
    if meta.is_file():
        return json.loads(meta.read_text(encoding="utf-8")).get("hash")
    metrics = d / "metrics.json"
    if metrics.is_file():
        raw = json.loads(metrics.read_text(encoding="utf-8")).get("spec")
        if isinstance(raw, dict):
            raw = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
            return spec_hash(RunSpec(**raw))
    return None


def run_is_current(spec: RunSpec, cfg: dict[str, Any]) -> bool:
    """True nếu run của `spec` đã `DONE` và được chạy với đúng spec này (cùng w, τ, ...).

    Run `DONE` nhưng hash khác (ví dụ `selected.json` đã đổi sau khi chạy lại stage 04) coi như
    chưa chạy: `run_spec` sẽ xoá và chạy lại, không dùng kết quả cũ.

    Args:
        spec: Run cần kiểm tra.
        cfg: Cấu hình (`results_dir` đã scope theo budget).

    Returns:
        True nếu dùng lại được kết quả trong `run_dir(spec, cfg)`.
    """
    d = run_dir(spec, cfg)
    return (d / DONE_NAME).exists() and _stored_hash(d) == spec_hash(spec)


def subcluster(seed: int, pool: np.ndarray, n: int) -> np.ndarray:
    """Chọn N máy: `default_rng(seed).choice(pool, n, replace=False)` (Spec §6.1)."""
    return np.random.default_rng(int(seed)).choice(np.asarray(pool), int(n), replace=False)


# ------------------------------------------------------------------------------ chạy một spec


@dataclass
class Env:
    """Dữ liệu cache dùng chung của các run trong một tiến trình.

    Attributes:
        y_raw: float64[M, K, 2], (CPU%, MEM%) thật.
        mask: int8[M, K].
        machines: Danh sách machine_id theo thứ tự `machines.json`.
        assign: `container_assign` (cột `machine_id, k_from, k_to, mem_size`).
        fit_tables: Kết quả `load_fit_tables`.
    """

    y_raw: np.ndarray
    mask: np.ndarray
    machines: list[str]
    assign: pd.DataFrame
    fit_tables: dict[str, Any]


_ENV: dict[str, Env] = {}
_STREAMS: dict[tuple[str, str], pd.DataFrame] = {}


def load_env(cfg: dict[str, Any]) -> Env:
    """Nạp `Env` một lần cho mỗi tiến trình và thư mục cache.

    Raises:
        FileNotFoundError: Thiếu cache (chạy script 01, 02 trước).
    """
    cache = Path(cfg["cache_dir"])
    key = str(cache.resolve())
    if key not in _ENV:
        store = get_store(cache)
        assign = pd.read_parquet(
            cache / "container_assign.parquet",
            columns=["machine_id", "k_from", "k_to", "mem_size"],
        )
        _ENV[key] = Env(
            store.y_raw,
            store.mask,
            list(store.machines),
            assign,
            load_fit_tables(cache / "fit_tables.npz"),
        )
    return _ENV[key]


def _stream_for(cfg: dict[str, Any], split: str) -> pd.DataFrame:
    """Stream của split, cache theo tiến trình (cùng stream cho mọi seed, Spec §3.4)."""
    key = (str(Path(cfg["cache_dir"]).resolve()), split)
    if key not in _STREAMS:
        _STREAMS.clear()  # chỉ giữ một stream (~0,2 GB với test thật)
        _STREAMS[key] = load_stream(cfg, split)
    return _STREAMS[key]


def _noise_params(
    pred_path: Path, env: Env, cfg: dict[str, Any], cal: tuple[int, int]
) -> tuple[float, np.ndarray]:
    """(φ, RMSE_h) của residual CPU trên cal cho nhiễu AR(1) (Spec §6.5).

    φ = lag-1 autocorrelation của residual theo origin liên tiếp (cùng machine, cùng h), gộp
    mọi machine và horizon: Σ r_t r_{t+1} / sqrt(Σ r_t² · Σ r_{t+1}²) trên các cặp đều hợp lệ;
    RMSE_h = sqrt(mean(ε_h²)) trên các vector residual cal.
    """
    hs = np.asarray(cfg["horizons"], dtype=np.int64)
    vec = residual_vectors(pred_path, env.y_raw, env.mask, cal, [int(h) for h in hs])
    rmse = np.sqrt((vec**2).mean(axis=0))
    with np.load(pred_path) as z:
        y_hat, origins = z["y_hat"][..., 0].astype(np.float64), z["origins"].astype(np.int64)
    sel = (origins >= cal[0]) & (origins + int(hs.max()) < cal[1])
    ks = origins[sel]
    tgt = env.y_raw[:, ks[:, None] + hs[None, :], 0].transpose(1, 0, 2)
    ok = env.mask[:, ks].T[:, :, None] * env.mask[:, ks[:, None] + hs[None, :]].transpose(1, 0, 2)
    res = np.where(ok > 0, tgt - y_hat[sel], np.nan)  # (n_k, M, H)
    a, b = res[:-1], res[1:]
    both = np.isfinite(a) & np.isfinite(b)
    den = np.sqrt((a[both] ** 2).sum() * (b[both] ** 2).sum())
    phi = float((a[both] * b[both]).sum() / den) if den > 0 else 0.0
    return float(np.clip(phi, -0.999, 0.999)), rmse


def _ckpt_seed(spec: RunSpec) -> int:
    """Seed checkpoint forecasting: s mod 5 (model chính), s mod 3 (ablation) (Spec §3.4)."""
    return spec.seed % (3 if spec.exp == "ablation" else 5)


def _make_policy(spec: RunSpec) -> Any:
    """Dựng policy từ spec."""
    if spec.policy == "random":
        return RandomPolicy()
    if spec.policy == "ff":
        return FirstFit()
    if spec.policy == "bf":
        return BestFit()
    if spec.policy == "ll":
        return LeastLoaded()
    if spec.w is None or spec.tau is None:
        raise ValueError(f"Policy {spec.policy!r} cần w và tau")
    if spec.policy == "full_oracle":
        return FullOracleMOMS(spec.w, spec.tau)
    if spec.policy == "moms" or spec.policy in ABLATIONS:
        return MOMS(spec.w, spec.tau, spec.or_mode)  # type: ignore[arg-type]
    raise ValueError(f"Policy lạ: {spec.policy!r}")


def _execute(
    spec: RunSpec, cfg: dict[str, Any], out_dir: Path, env: Env, stream: pd.DataFrame
) -> None:
    """Chạy simulate cho một spec và ghi `metrics.json`, `series.npz`, `decisions.parquet`.

    Sub-cluster = `subcluster(seed, 0..M−1, N)`. Chạy từ `warmup_bins` bin trước đoạn; đo trên
    đoạn (cal hoặc test). Với `scal` chỉ chạy đúng 1 bin đo (cộng warm-up) để lấy latency.
    `decisions.parquet` và `calibration.csv` chỉ ghi cho MOMS (§6.4). `decisions` dùng cho
    calibration OR.
    """
    n_bins = int(cfg["n_bins"])
    bounds = split_bounds(n_bins)[spec.split]
    warm = int(cfg["sim"]["warmup_bins"])
    if spec.exp == "scal":
        measure = (bounds[0], bounds[0] + 1)
    elif spec.exp == "bench":  # benchmark (Spec §12.3): đo `benchmark.sim_bins` bin đầu của split
        measure = (bounds[0], bounds[0] + int(cfg["benchmark"]["sim_bins"]))
    else:
        measure = bounds
    k_range = (max(measure[0] - warm, 0), measure[1])
    idx = np.sort(subcluster(spec.seed, np.arange(env.y_raw.shape[0]), spec.N))
    # Baseline không đọc B̂; provider Perfect-B chỉ cung cấp horizons/n_bins cho simulator.
    source = spec.source or PERFECT_B
    provider: Any = ForecastProvider(source, cfg, _ckpt_seed(spec), y_raw=env.y_raw, mask=env.mask)
    if spec.kappa is not None:
        cal = split_bounds(n_bins)["cal"]
        pred = Path(cfg["results_dir"]) / "forecast" / source / f"seed{_ckpt_seed(spec)}"
        phi, rmse_h = _noise_params(pred / "predictions.npz", env, cfg, cal)
        provider = NoisyProvider(provider, spec.kappa, phi, rmse_h, spec.seed)
    mem_req = container_mem_req_matrix(env.assign, [env.machines[i] for i in idx], n_bins)
    ctx = SimContext(
        provider=provider,
        eps=provider.eps(),
        fit_tables=env.fit_tables,
        B_true_cpu=np.ascontiguousarray(env.y_raw[idx, :, 0]),
        B_true_mem=np.ascontiguousarray(env.y_raw[idx, :, 1]),
        container_mem_req=mem_req,
        theta=spec.theta,
        rng=np.random.default_rng(spec.seed),
        idx=idx,
    )
    policy = _make_policy(spec)
    is_moms = isinstance(policy, MOMS)
    res = simulate(policy, stream, ctx, k_range, record_decisions=is_moms)
    gamma = GammaTable(env.fit_tables["gamma_x"], env.fit_tables["gamma_p"])
    q = float(env.fit_tables["q_cpu"])
    metrics = compute_metrics(res, q, gamma, measure)
    (out_dir / "metrics.json").write_text(
        json.dumps({**metrics, "spec": asdict(spec)}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    series = per_bin_series(res, measure, q, gamma)
    np.savez(out_dir / "series.npz", **series)
    if is_moms:
        res.decisions.to_parquet(out_dir / "decisions.parquet")
        or_calibration(res, measure=measure).to_csv(out_dir / "calibration.csv", index=False)
    # Review L9: MOMS giữ tham chiếu mạnh tới ClusterState và provider (~50–100 MB).
    del policy, res, ctx, provider
    gc.collect()


def run_spec(spec: RunSpec, cfg: dict[str, Any]) -> None:
    """Chạy một spec nếu chưa có `DONE` (Spec §12.3).

    Run đã `DONE` với đúng spec (`run_is_current`) thì bỏ qua; run dở, hoặc `DONE` nhưng spec
    khác (w/τ đã đổi), bị xoá rồi chạy lại. Ghi `metrics.json`, `series.npz`,
    `decisions.parquet` (chỉ MOMS), `spec.json` (hash + spec) và `DONE` vào `run_dir(spec, cfg)`.

    Args:
        spec: Run cần chạy.
        cfg: Cấu hình đầy đủ (`results_dir` đã scope theo budget).

    Raises:
        FileNotFoundError: Thiếu cache (chạy script 01, 02, 03 trước).
    """
    d = run_dir(spec, cfg)
    if run_is_current(spec, cfg):
        logger.info("Bỏ qua (DONE): %s", d)
        return
    if (d / DONE_NAME).exists():
        # Kết quả của spec khác (w/τ cũ): bỏ DONE để run_once xoá thư mục và chạy lại.
        logger.warning("Spec đổi (hash %s), chạy lại: %s", spec_hash(spec), d)
        (d / DONE_NAME).unlink()

    def body(out: Path) -> None:
        env = load_env(cfg)
        _execute(spec, cfg, out, env, _stream_for(cfg, spec.split))
        (out / SPEC_META).write_text(
            json.dumps({"hash": spec_hash(spec), "spec": asdict(spec)}, ensure_ascii=False),
            encoding="utf-8",
        )

    run_once(d, body)


# ------------------------------------------------------------------------------ chạy song song


def _worker(spec: RunSpec, cfg: dict[str, Any]) -> RunSpec:
    """Điểm vào của tiến trình con (top-level để spawn pickle được)."""
    run_spec(spec, cfg)
    return spec


def n_workers(cfg: dict[str, Any]) -> int:
    """min(sim.max_workers, cpu_count − 1), tối thiểu 1 (Spec §12.2)."""
    return max(1, min(int(cfg["sim"]["max_workers"]), (os.cpu_count() or 2) - 1))


def _ignore_sigint() -> None:
    """Worker bỏ qua Ctrl+C: tiến trình cha quyết định dừng sạch và chờ spec đang chạy xong."""
    # ValueError: không phải main thread (test dùng ThreadPoolExecutor)
    with contextlib.suppress(ValueError):
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def run_specs_ex(
    specs: list[RunSpec], cfg: dict[str, Any], tag: str, stop: Any | None = None
) -> tuple[int, bool]:
    """Chạy các spec còn thiếu song song, dừng sạch ở ranh giới spec khi `stop` kích hoạt.

    Spec đã `DONE` bị lọc ở tiến trình cha (không tốn spawn). Mỗi lần nộp spec mới, hàm kiểm
    `stop.should_stop()` rồi gọi `stop.note_run()` (tính lúc nộp, nên `--max-runs N` chạy đúng N
    spec mới). Khi dừng thì không nộp thêm, chờ các spec đang chạy xong. Tiến độ/ETA ghi vào
    `results/progress.log`. Phải gọi dưới `if __name__ == "__main__":` (Windows spawn).

    Args:
        specs: Ma trận spec.
        cfg: Cấu hình đầy đủ.
        tag: Nhãn stage (`tune`, `sched`) cho dòng log.
        stop: Đối tượng có `should_stop()` và `note_run()` (`wa.stop.StopCondition`); None là
            chạy hết.

    Returns:
        `(số spec đã chạy trong lần gọi này, còn spec chưa chạy vì dừng sớm)`.

    Raises:
        Exception: Lỗi của một spec (fail fast: huỷ spec chưa chạy, ghi spec và traceback).
    """
    pending = [s for s in specs if not run_is_current(s, cfg)]
    total, t0 = len(pending), time.time()
    progress = Path(cfg["results_dir"]) / "progress.log"
    progress.parent.mkdir(parents=True, exist_ok=True)

    def note(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{tag}] {msg}"
        logger.info(msg)
        with progress.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    note(f"{len(specs) - total}/{len(specs)} spec đã DONE, còn {total}")
    if not pending:
        return 0, False
    todo = iter(pending)
    inflight: dict[cf.Future, RunSpec] = {}
    finished, stopped = 0, False
    with cf.ProcessPoolExecutor(max_workers=n_workers(cfg), initializer=_ignore_sigint) as pool:

        def submit_next() -> bool:
            nonlocal stopped
            if stop is not None and stop.should_stop():
                stopped = True
                return False
            spec = next(todo, None)
            if spec is None:
                return False
            inflight[pool.submit(_worker, spec, cfg)] = spec
            if stop is not None:
                stop.note_run()
            return True

        for _ in range(n_workers(cfg)):
            if not submit_next():
                break
        while inflight:
            done, _ = cf.wait(inflight, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                spec = inflight.pop(fut)
                try:
                    fut.result()
                except BaseException as exc:
                    # Fail fast: huỷ các spec chưa chạy, ghi spec lỗi + traceback rồi ném lại.
                    pool.shutdown(wait=False, cancel_futures=True)
                    tb = "".join(traceback.format_exception(exc))
                    note(f"FAILED {spec!r}\n{tb}")
                    raise
                finished += 1
                el = time.time() - t0
                eta = el / finished * (total - finished)
                note(f"{finished}/{total} xong (đã {el:.0f} s, ETA {eta:.0f} s)")
                submit_next()
    return finished, stopped or finished < total


def run_specs(specs: list[RunSpec], cfg: dict[str, Any], tag: str, stop: Any | None = None) -> int:
    """Như `run_specs_ex` nhưng chỉ trả số spec đã chạy trong lần gọi này."""
    return run_specs_ex(specs, cfg, tag, stop)[0]


# ------------------------------------------------------------------------------ tổng hợp tune


def collect_tune(specs: list[RunSpec], cfg: dict[str, Any]) -> pd.DataFrame:
    """Gom `metrics.json` của các run tune thành DataFrame cho `select_weights`.

    Raises:
        FileNotFoundError: Có run tune chưa xong (thiếu `DONE`).
    """
    rows = []
    for s in specs:
        d = run_dir(s, cfg)
        if not run_is_current(s, cfg):
            raise FileNotFoundError(f"Run tune chưa xong: {d}")
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        w = s.w if s.w is not None else (np.nan,) * 3
        rows.append(
            {
                "policy": s.policy,
                "source": s.source,
                "w1": w[0],
                "w2": w[1],
                "w3": w[2],
                "tau": s.tau if s.tau is not None else np.nan,
                "seed": s.seed,
                **{k: m[k] for k in ("overload_80", "rejection", "util_cpu")},
            }
        )
    return pd.DataFrame(rows)


def write_tune_outputs(
    df: pd.DataFrame, selected: dict[str, dict[str, Any]], cfg: dict[str, Any]
) -> Path:
    """Ghi `results/tune/selected.json` và `pareto.csv`.

    `pareto.csv`: trung bình qua seed của mỗi (nguồn, w, τ), cột `pareto` đánh dấu tổ hợp không
    bị chi phối trong cùng nguồn theo (overload_80 nhỏ, rejection nhỏ, util_cpu lớn).

    Returns:
        Thư mục `results/tune`.
    """
    out = Path(cfg["results_dir"]) / "tune"
    out.mkdir(parents=True, exist_ok=True)
    (out / "selected.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    keys = ["source", "w1", "w2", "w3", "tau"]
    agg = df[df["policy"] == "moms"].groupby(keys)[["overload_80", "rejection", "util_cpu"]].mean()
    agg = agg.reset_index()
    flags = pd.Series(False, index=agg.index)
    for _, g in agg.groupby("source"):
        v = g[["overload_80", "rejection"]].to_numpy()
        u = g["util_cpu"].to_numpy()
        for pos, row_id in enumerate(g.index):
            better = (v <= v[pos]).all(axis=1) & (u >= u[pos])
            dom = better & ((v < v[pos]).any(axis=1) | (u > u[pos]))
            flags[row_id] = not dom.any()
    agg["pareto"] = flags
    agg.to_csv(out / "pareto.csv", index=False)
    return out


def benchmark_sim_run(cfg: dict[str, Any], n: int) -> float:
    """Đo thời gian (giây) của 1 run simulator MOMS (Perfect-B) trên `benchmark.sim_bins` bin test.

    Dùng cho benchmark (Spec §12.3): ghi vào thư mục tạm, không tạo `DONE` trong `results/`.
    Thời gian nạp cache và stream không tính; khởi động warm-up (`sim.warmup_bins` bin) có tính.

    Args:
        cfg: Cấu hình đầy đủ (đã scope theo budget), cache đã có.
        n: Số máy N của sub-cluster (không vượt số machine trong cache).

    Returns:
        Số giây của một run.

    Raises:
        FileNotFoundError: Thiếu cache (chạy script 01, 02 trước).
    """
    taus = cfg["moms"]["tau_or"]
    equal = 1.0 / 3.0  # trọng số đều: chi phí không phụ thuộc w, chỉ cần một điểm cố định
    spec = RunSpec(
        "bench", "moms", PERFECT_B, (equal, equal, equal), float(taus[len(taus) // 2]),
        "joint", int(n), float(cfg["theta_cpu"]), None, 0, "test",
    )  # fmt: skip
    env = load_env(cfg)
    stream = _stream_for(cfg, "test")
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        _execute(spec, cfg, Path(tmp), env, stream)
        return time.time() - t0
