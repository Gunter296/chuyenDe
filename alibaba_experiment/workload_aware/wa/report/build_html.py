"""Stage 06: sinh report HTML tự chứa từ kết quả forecasting và scheduling (Spec §7.1).

Đầu vào: `results/forecast/summary/*.csv`, `results/tune/*`, `results/sched/*` (đã scope theo
budget) và `pattern_summary.csv` của baseline (chỉ đọc). Đầu ra trong `out_dir`: `report.html`
(CSS/JS/SVG inline), `tables/*.csv` (dữ liệu gốc của mọi bảng) và `summary.md`.

Quy ước hiển thị:
  * Mỗi bảng có `<p class="what">` ngay trước, nêu so sánh gì trên dữ liệu nào (Spec §4.7).
  * Số dạng mean ± std qua seed; ô tốt nhất mỗi cột in đậm.
  * Dấu ✓ forecasting: p_Holm(Wilcoxon) < 0,05, p_Holm(DM) < 0,05 và HL-CI hẳn dưới 0 (cột
    `conclusion` của `tests.csv`, Spec §4.7). ✓ scheduling: CI 95% circular block bootstrap của
    chênh lệch với baseline Least-Loaded nằm hẳn về phía có lợi (Spec §6.4).
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from wa.config import get_config, split_bounds
from wa.runner import DONE_NAME
from wa.sim.metrics import compare_policies
from wa.train.predict import get_store

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).parent / "templates"
SECTION_TITLES = [
    "Tóm tắt kết luận",
    "Tái tạo bài gốc",
    "Dự báo từng máy",
    "Dự báo trung bình 200 máy",
    "Ablation dự báo",
    "Scheduling",
    "Ablation MOMS",
    "Robustness và scalability",
    "Hạn chế",
]
_CHECK = "✓"
_REF_SCHED = "ll"  # baseline của kiểm định scheduling (Spec §6.4)
_WIN = "A tốt hơn B"  # giá trị cột `conclusion` của tests.csv khi có ý nghĩa
_C_NAME = {0: "CPU", 1: "MEM"}
# Metric scheduling: (nhãn, hướng tốt: min/max). Latency không có chuỗi theo bin nên không có ✓.
SCHED_METRICS: dict[str, tuple[str, str]] = {
    "overload_80": ("Overload 80", "min"),
    "overload_90": ("Overload 90", "min"),
    "overload_mem95": ("MEM overload 95", "min"),
    "sla_time": ("SLA", "min"),
    "rejection": ("Rejection", "min"),
    "mean_wait": ("Chờ TB (bin)", "min"),
    "util_cpu": ("Util CPU (%)", "max"),
    "util_mem": ("Util MEM (%)", "max"),
    "imbalance": ("Imbalance", "min"),
    "frag_rate": ("Frag rate", "min"),
    "frag_amount": ("Frag amount", "min"),
    "latency_p50_us": ("Latency p50 (µs)", "min"),
    "latency_p99_us": ("Latency p99 (µs)", "min"),
}
_LIMITS = [
    "Đoạn test chỉ khoảng 1,6 ngày (461 bin) nên CI chỉ đại diện cho khoảng giờ đó, chưa phủ "
    "nhiều chu kỳ ngày.",
    "Replay dồn tải lên N máy (D1) là thiết lập nhân tạo; kết luận về scheduler chỉ áp dụng cho "
    "thiết lập này.",
    "Instance gốc (khoảng 0,4%) nằm trong tải nền B; sai số nhỏ và như nhau cho mọi scheduler.",
    "MEM nền khoảng 88% (page cache) nên MEM overload chỉ là metric phụ.",
    "Forecaster không thấy instance do simulator đặt; instance mới đi qua I_{m,h}.",
    "Frag hiếm khi khác 0 nên w3 có thể ít tác dụng; Frag thiên vị MOMS vì MOMS tối ưu trực tiếp "
    "đại lượng gần với nó.",
    "F_h có thể lệch khi tải drift; xem calibration của OR trên test (Spec §6.4).",
    "Bài gốc chỉ có một cặp số cho RNN, không ghi horizon, nên chỉ so được thứ hạng model, không "
    "so độ lớn sai số (Spec §4.7).",
    "Kiểm định forecasting coi 200 máy là mẫu của cùng một cụm; DM bù một phần tương quan chéo "
    "giữa máy.",
]


@dataclass
class Table:
    """Một bảng HTML kèm dữ liệu gốc.

    Attributes:
        name: Tên file CSV trong `tables/`.
        what: Mô tả "so sánh gì, trên dữ liệu nào" (in trong `<p class="what">`).
        header: Tiêu đề cột.
        rows: Các dòng; mỗi ô là `(text, bold)`.
        raw: DataFrame gốc ghi ra CSV.
    """

    name: str
    what: str
    header: list[str]
    rows: list[list[tuple[str, bool]]]
    raw: pd.DataFrame


@dataclass
class Section:
    """Một mục của report: văn bản, bảng và biểu đồ SVG."""

    title: str
    notes: list[str] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    figures: list[tuple[str, str]] = field(default_factory=list)  # (chú thích, svg)


# ------------------------------------------------------------------------------ tiện ích bảng


def _fmt(x: float, digits: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:.{digits}f}"


def _ms(mean: float, std: float, digits: int = 3) -> str:
    """Định dạng `mean ± std` (std NaN khi chỉ có một seed thì chỉ in mean)."""
    if not np.isfinite(mean):
        return "–"
    if not np.isfinite(std):
        return _fmt(mean, digits)
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _seed_stats(df: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    """Mean và std (ddof = 0) của `value` qua các seed số, theo nhóm `keys`.

    Dòng `seed = "mean"` do `forecast_summary` thêm vào bị loại để tự tính lại std.
    """
    sub = df[df["seed"].astype(str) != "mean"]
    if sub.empty:
        raise ValueError("Không có dòng theo seed nào để tính mean ± std")
    g = sub.groupby(keys, sort=False)[value]
    return pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0)}).reset_index()


def _bin_min() -> int:
    """Số phút của một bin, suy từ `bin_s` trong config."""
    return int(get_config()["bin_s"]) // 60


def _col_label(c: int, hb: int) -> str:
    return f"{_C_NAME[int(c)]} {int(hb) * _bin_min()} phút"


def _pivot_table(
    name: str,
    what: str,
    df: pd.DataFrame,
    index: str,
    value: str,
    direction: str = "min",
    marks: set[tuple[str, str]] | None = None,
) -> Table:
    """Bảng index x (c, h): mean ± std của `value`, ô tốt nhất mỗi cột in đậm."""
    st = _seed_stats(df, [index, "c", "horizon_bins"], value)
    st["col"] = [_col_label(c, h) for c, h in zip(st["c"], st["horizon_bins"], strict=True)]
    cols = list(dict.fromkeys(st.sort_values(["c", "horizon_bins"])["col"]))
    names = list(dict.fromkeys(st[index]))
    mean = st.pivot(index=index, columns="col", values="mean").reindex(index=names, columns=cols)
    std = st.pivot(index=index, columns="col", values="std").reindex(index=names, columns=cols)
    best = mean.min() if direction == "min" else mean.max()
    rows = []
    for n in names:
        cells = [(str(n), False)]
        for c in cols:
            txt = _ms(mean.at[n, c], std.at[n, c])
            if marks and (str(n), c) in marks:
                txt += " " + _CHECK
            cells.append((txt, bool(np.isclose(mean.at[n, c], best[c]))))
        rows.append(cells)
    raw = mean.add_suffix(" (mean)").join(std.add_suffix(" (std)")).reset_index()
    return Table(name, what, [index, *cols], rows, raw)


def _tests_table(name: str, what: str, tests: pd.DataFrame) -> Table:
    """Bảng kiểm định (Wilcoxon + HL-CI + DM, Holm) kèm % cải thiện và ✓ (Spec §4.7)."""
    header = [
        "A", "B", "Biến", "Seed", "MAE A", "MAE B", "% cải thiện", "p Holm (Wilcoxon)",
        "p Holm (DM)", "HL-CI 95%", "Kết luận",
    ]  # fmt: skip
    rows = []
    for r in tests.itertuples():
        imp = (r.mae_b - r.mae_a) / r.mae_b * 100 if r.mae_b else float("nan")
        concl = f"{_CHECK} {r.conclusion}" if r.conclusion == _WIN else r.conclusion
        cells = [
            r.a, r.b, _col_label(r.c, r.horizon_bins), str(r.seeds), _fmt(r.mae_a),
            _fmt(r.mae_b), _fmt(imp, 1), f"{r.holm_wilcoxon:.4f}", f"{r.holm_dm:.4f}",
            f"[{_fmt(r.hl_low)}, {_fmt(r.hl_high)}]", concl,
        ]  # fmt: skip
        rows.append([(str(c), False) for c in cells])
    return Table(name, what, header, rows, tests)


# ------------------------------------------------------------------------------ biểu đồ


def _svg(fig: plt.Figure) -> str:
    """Xuất figure thành SVG inline (bỏ khai báo XML đầu file)."""
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    plt.close(fig)
    text = buf.getvalue()
    return text[text.index("<svg") :]


def _fig_mae_horizon(pooled: pd.DataFrame) -> str:
    st = _seed_stats(pooled, ["model", "c", "horizon_bins"], "mae")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for c, ax in zip((0, 1), axes, strict=True):
        for model, g in st[st["c"] == c].groupby("model", sort=False):
            g = g.sort_values("horizon_bins")
            ax.errorbar(
                g["horizon_bins"] * _bin_min(), g["mean"], yerr=g["std"], marker="o", label=model,
                capsize=2,
            )  # fmt: skip
        ax.set(title=_C_NAME[c], xlabel="horizon (phút)", ylabel="MAE (%)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    return _svg(fig)


def _fig_overload_cond(runs: pd.DataFrame) -> str:
    """Overload Rate theo N (θ mặc định) và theo θ (N mặc định), mỗi policy một đường."""
    base = runs[runs["exp"].isin(["main", "robust"])]
    main = base[base["exp"] == "main"]
    if main.empty:
        raise ValueError("Cần run main để biết N và θ mặc định")
    theta0, n0 = float(main["theta"].iloc[0]), int(main["N"].iloc[0])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for lab, g in base.groupby("label", sort=False):
        a = g[g["theta"] == theta0].groupby("N")["overload_80"].mean()
        b = g[g["N"] == n0].groupby("theta")["overload_80"].mean()
        axes[0].plot(a.index, a.values, marker="o", label=lab)
        axes[1].plot(b.index, b.values, marker="o", label=lab)
    axes[0].set(xlabel="N (máy)", ylabel="Overload Rate (80)", title=f"theo N, θ={theta0:g}")
    axes[1].set(xlabel="θ_cpu của scheduler", title=f"theo θ, N={n0}")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    return _svg(fig)


def _fig_pareto(pareto: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for src, g in pareto.groupby("source"):
        ax.scatter(g["overload_80"], g["util_cpu"], s=14, alpha=0.5, label=str(src))
        p = g[g["pareto"].astype(bool)]
        ax.scatter(p["overload_80"], p["util_cpu"], s=40, marker="*", color="k", zorder=3)
    ax.set(
        xlabel="Overload Rate (80), cal", ylabel="Utilization CPU (%)",
        title="Pareto tune (★ = không bị chi phối)",
    )  # fmt: skip
    ax.legend(fontsize=6)
    fig.tight_layout()
    return _svg(fig)


def _fig_latency(scal: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for lab, g in scal.groupby("label", sort=False):
        g = g.groupby("N")["latency_p50_us"].mean()
        ax.plot(g.index, g.values, marker="o", label=lab)
    ax.set(xlabel="N (máy)", ylabel="latency p50 (µs/quyết định)", yscale="log")
    ax.legend(fontsize=6)
    fig.tight_layout()
    return _svg(fig)


def _fig_examples(results_dir: Path, cache_dir: Path) -> str | None:
    """Chuỗi CPU thật và dự báo h = 1 của 3 máy (MAE test thấp, trung vị, cao) (Spec §7.1).

    Bin thiếu dữ liệu (mask = 0) để trống. Trả None nếu thiếu cache hoặc predictions.
    """
    runs = {}
    for name in ("gnn_gru", "rnn_paper"):
        f = results_dir / "forecast" / name / "seed0"
        if (f / DONE_NAME).exists() and (f / "predictions.npz").is_file():
            runs[name] = np.load(f / "predictions.npz")
    if "gnn_gru" not in runs:
        return None
    try:
        store = get_store(cache_dir)
    except (FileNotFoundError, OSError) as e:
        logger.warning("Bỏ biểu đồ ví dụ: không đọc được cache (%s)", e)
        return None
    cal_end = split_bounds(int(store.n_bins))["cal"][1]
    z = runs["gnn_gru"]
    origins = z["origins"].astype(int)
    tgt = origins + 1  # horizon 1 bin
    keep = tgt >= cal_end
    if not keep.any():
        return None
    y = store.y_raw[:, tgt[keep], 0].astype(float)  # (M, K) CPU thật
    ok = store.mask[:, tgt[keep]] > 0
    ok &= store.mask[:, origins[keep]] > 0
    err = np.where(ok, np.abs(z["y_hat"][keep][:, :, 0, 0].T - y), np.nan)
    mae = np.nanmean(err, axis=1)
    order = [
        int(i) for i in np.argsort(np.where(np.isfinite(mae), mae, np.inf)) if np.isfinite(mae[i])
    ]
    if not order:
        return None
    picks = [order[0], order[len(order) // 2], order[-1]]  # thấp, trung vị, cao
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    for ax, m, tag in zip(axes, picks, ("MAE thấp", "MAE trung vị", "MAE cao"), strict=True):
        t = tgt[keep]
        ax.plot(t, np.where(ok[m], y[m], np.nan), color="k", label="thật")
        for name, zz in runs.items():
            yh = zz["y_hat"][(zz["origins"].astype(int) + 1) >= cal_end][:, m, 0, 0]
            ax.plot(t, np.where(ok[m], yh, np.nan), label=name, alpha=0.8)
        ax.set(ylabel="CPU (%)", title=f"máy {store.machines[m]} ({tag})")
    axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("bin (đoạn test, h = 1)")
    fig.tight_layout()
    return _svg(fig)


# ------------------------------------------------------------------------------ đọc kết quả


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path}; chạy stage 03 (forecast) trước")
    return pd.read_csv(path)


def _policy_label(spec: dict[str, Any]) -> str:
    return spec["policy"] if not spec.get("source") else f"{spec['policy']}:{spec['source']}"


def load_sched_runs(results_dir: Path) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
    """Gom mọi run scheduling đã `DONE` dưới `results/sched/{exp}/...` (Spec §12.1).

    Returns:
        (DataFrame mỗi dòng một run gồm `exp, label, N, theta, kappa, seed` và các metric;
        dict `chỉ số dòng -> chuỗi theo bin của series.npz`).
    """
    rows, series = [], {}
    for mfile in sorted((results_dir / "sched").glob("*/*/*/seed*/metrics.json")):
        if not (mfile.parent / DONE_NAME).exists():
            continue
        m = json.loads(mfile.read_text(encoding="utf-8"))
        spec = m.pop("spec")
        rows.append(
            {
                "exp": spec["exp"], "label": _policy_label(spec), "N": spec["N"],
                "theta": spec["theta"], "kappa": spec.get("kappa"), "seed": spec["seed"], **m,
            }
        )  # fmt: skip
        with np.load(mfile.parent / "series.npz") as z:
            series[len(rows) - 1] = {k: z[k] for k in z.files}
    return pd.DataFrame(rows), series


def _combine_series(runs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Gộp chuỗi nhiều seed: trung bình metric theo bin, cộng tử/mẫu số (Spec §6.4)."""
    out = {}
    for k in runs[0]:
        stack = np.stack([r[k] for r in runs])
        out[k] = stack.sum(axis=0) if k.endswith(("_num", "_den")) else stack.mean(axis=0)
    return out


def _significance(
    runs: pd.DataFrame, series: dict[int, dict[str, np.ndarray]], n_boot: int
) -> tuple[set[tuple[str, str]], pd.DataFrame]:
    """CI bootstrap của chênh lệch mỗi policy so với LL (Spec §6.4, D16).

    Returns:
        (tập (label, metric) có CI hẳn về phía có lợi; bảng chênh lệch kèm CI ở block chính và
        các block sensitivity).
    """
    stats = get_config()["stats"]
    sub = runs[runs["exp"] == "main"]
    if _REF_SCHED not in set(sub["label"]):
        return set(), pd.DataFrame()
    comb = {lab: _combine_series([series[i] for i in g.index]) for lab, g in sub.groupby("label")}
    marks: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    blk = int(stats["block_len"])
    for lab, sa in comb.items():
        if lab == _REF_SCHED:
            continue
        res = compare_policies(
            sa,
            comb[_REF_SCHED],
            int(stats["block_len"]),
            n_boot,
            int(stats["boot_seed"]),
            stats["block_sens"],
        )
        for metric, r in res.items():
            direction = SCHED_METRICS.get(metric, ("", ""))[1]
            lo, hi = r["ci"]
            if (direction == "min" and hi < 0) or (direction == "max" and lo > 0):
                marks.add((lab, metric))
            row = {"policy": lab, "metric": metric, "diff": r["diff"], f"ci_b{blk}": r["ci"]}
            row.update({f"ci_b{b}": r["sens"][b] for b in r["sens"]})
            rows.append(row)
    return marks, pd.DataFrame(rows)


_SENS_METRICS = ["overload_80", "sla_time", "rejection", "util_cpu"]


def _sens_tables(main: pd.DataFrame, sens: pd.DataFrame) -> list[Table]:
    """Bảng sensitivity theo block và bảng min–max qua seed (Spec §6.4)."""
    ci_cols = [c for c in sens.columns if c.startswith("ci_b")]
    ci_cols.sort(key=lambda c: int(c[4:]))
    sub = sens[sens["metric"].isin(_SENS_METRICS)]
    rows = [
        [(r.policy, False), (r.metric, False), (_fmt(r.diff, 4), False)]
        + [
            (f"[{_fmt(ci[0], 4)}, {_fmt(ci[1], 4)}]", False)
            for ci in (getattr(r, c) for c in ci_cols)
        ]
        for r in sub.itertuples()
    ]
    t1 = Table(
        "sched_sensitivity",
        f"So sánh từng scheduler với Least-Loaded ({_REF_SCHED}): chênh lệch trung bình và CI 95% "
        "(circular block bootstrap) với độ dài block chính và các block sensitivity, đoạn test, "
        "trung bình qua seed.",
        ["policy", "metric", "chênh lệch", *[f"CI block {c[4:]}" for c in ci_cols]],
        rows,
        sub.astype({c: str for c in ci_cols}),
    )
    g = main.groupby("label", sort=False)[_SENS_METRICS]
    lo, hi = g.min(), g.max()
    rows2 = [
        [(str(lab), False)]
        + [(f"{_fmt(lo.at[lab, m], 4)} – {_fmt(hi.at[lab, m], 4)}", False) for m in _SENS_METRICS]
        for lab in lo.index
    ]
    raw = lo.add_suffix(" (min)").join(hi.add_suffix(" (max)")).reset_index()
    t2 = Table(
        "sched_minmax",
        "Min–max của metric qua các seed (độ phân tán do chọn sub-cluster) của từng scheduler, "
        "đoạn test.",
        ["policy", *[SCHED_METRICS[m][0] for m in _SENS_METRICS]],
        rows2,
        raw,
    )
    return [t1, t2]


def _sched_table(
    name: str,
    what: str,
    runs: pd.DataFrame,
    marks: set[tuple[str, str]] | None = None,
) -> Table:
    """Bảng policy x metric: mean ± std qua seed, in đậm ô tốt nhất, ✓ nếu có ý nghĩa."""
    metrics = [m for m in SCHED_METRICS if m in runs.columns]
    g = runs.groupby("label", sort=False)
    mean, std = g[metrics].mean(), g[metrics].std(ddof=0)
    best = {m: (mean[m].min() if SCHED_METRICS[m][1] == "min" else mean[m].max()) for m in metrics}
    rows = []
    for lab in mean.index:
        cells = [(str(lab), False)]
        for m in metrics:
            txt = _ms(mean.at[lab, m], std.at[lab, m], 4 if m.startswith(("over", "sla")) else 3)
            if marks and (lab, m) in marks:
                txt += " " + _CHECK
            cells.append((txt, bool(np.isclose(mean.at[lab, m], best[m]))))
        rows.append(cells)
    raw = mean.add_suffix(" (mean)").join(std.add_suffix(" (std)")).reset_index()
    return Table(name, what, ["policy", *[SCHED_METRICS[m][0] for m in metrics]], rows, raw)


def _cond_label(r: Any) -> str:
    s = f"N={int(r.N)}, θ={r.theta:g}"
    return s + (f", κ={r.kappa:g}" if pd.notna(r.kappa) else "")


def _cond_table(name: str, what: str, runs: pd.DataFrame, metric: str) -> Table:
    """Bảng policy x điều kiện (N, θ, κ) cho một metric."""
    runs = runs.assign(cond=[_cond_label(r) for r in runs.itertuples()])
    g = runs.groupby(["label", "cond"], sort=False)[metric]
    st = pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0)}).reset_index()
    cols = list(dict.fromkeys(st["cond"]))
    labs = list(dict.fromkeys(st["label"]))
    mean = st.pivot(index="label", columns="cond", values="mean").reindex(index=labs, columns=cols)
    std = st.pivot(index="label", columns="cond", values="std").reindex(index=labs, columns=cols)
    best = mean.min() if SCHED_METRICS[metric][1] == "min" else mean.max()
    rows = [
        [(str(lab), False)]
        + [
            (_ms(mean.at[lab, c], std.at[lab, c], 4), bool(np.isclose(mean.at[lab, c], best[c])))
            for c in cols
        ]
        for lab in labs
    ]
    raw = mean.add_suffix(" (mean)").join(std.add_suffix(" (std)")).reset_index()
    return Table(name, what, ["policy", *cols], rows, raw)


# ------------------------------------------------------------------------------ các mục


def _reproduction(baseline: pd.DataFrame) -> Table:
    """Bảng tái tạo bài gốc (Spec §4.7, so sánh (1)): MAE/RMSE bài báo và tái tạo."""
    need = {"var", "model", "MAE", "RMSE", "paper_MAE", "paper_RMSE"}
    if not need <= set(baseline.columns):
        raise ValueError(f"pattern_summary.csv thiếu cột {sorted(need - set(baseline.columns))}")
    rows = [
        [
            (str(r.var), False), (str(r.model), False), (_fmt(r.paper_MAE), False),
            (_fmt(r.MAE, 4), False), (_fmt(r.paper_RMSE), False), (_fmt(r.RMSE, 4), False),
        ]
        for r in baseline.itertuples()
    ]  # fmt: skip
    what = (
        "So sánh MAE/RMSE do code gốc tái tạo (chuỗi trung bình toàn cụm, thang Min-Max) với số "
        "trong bài báo: ta đã chạy lại đúng bài gốc chưa (thứ hạng model có khớp không). Chỉ so "
        "được thứ hạng, không so độ lớn."
    )
    header = ["Biến", "Model", "MAE (bài báo)", "MAE (tái tạo)", "RMSE (bài báo)", "RMSE (tái tạo)"]
    return Table("reproduction", what, header, rows, baseline)


def _forecast_sections(
    fs: Path, baseline: pd.DataFrame, results_dir: Path, cache_dir: Path
) -> tuple[list[Section], list[str]]:
    """Các mục 2-5 (Spec §4.7) và các dòng kết luận forecasting."""
    pooled = _read_csv(fs / "pooled.csv")
    tests = _read_csv(fs / "tests.csv")
    fa = tests[tests["family"] == "F-A"]
    fb = tests[tests["family"] == "F-B"]
    win = {(r.a, _col_label(r.c, r.horizon_bins)) for r in fa.itertuples() if r.conclusion == _WIN}
    where = "trên đoạn test, 200 máy, thang % gốc, mean ± std qua seed"

    s2 = Section(SECTION_TITLES[1], tables=[_reproduction(baseline)])
    s3 = Section(SECTION_TITLES[2])
    s3.figures.append(("MAE theo horizon (200 máy, đoạn test)", _fig_mae_horizon(pooled)))
    ex = _fig_examples(results_dir, cache_dir)
    if ex is not None:
        s3.figures.append(("Chuỗi CPU thật và dự báo h = 1 của 3 máy (đoạn test)", ex))
    else:
        s3.notes.append("Chưa vẽ chuỗi ví dụ 3 máy: thiếu cache hoặc predictions.")
    s3.tables.append(
        _pivot_table(
            "forecast_mae",
            f"So sánh MAE dự báo CPU/MEM từng máy giữa các model, {where}. ✓ = tốt hơn RNN-paper "
            "có ý nghĩa (Wilcoxon + DM, Holm, HL-CI).",
            pooled, "model", "mae", marks=win,
        )
    )  # fmt: skip
    s3.tables.append(
        _pivot_table(
            "forecast_rmse", f"So sánh RMSE dự báo từng máy giữa các model, {where}.",
            pooled, "model", "rmse",
        )
    )  # fmt: skip
    s3.tables.append(
        _pivot_table(
            "forecast_mase",
            f"So sánh MASE = MAE_model / MAE_Naive (dưới 1 là tốt hơn Naive), {where}.",
            _read_csv(fs / "mase.csv"), "model", "mase",
        )
    )  # fmt: skip
    s3.tables.append(
        _pivot_table(
            "forecast_mae_new",
            "So sánh MAE chỉ trên các (máy, bin) có instance mới bắt đầu tại bin origin "
            f"(n_new > 0), {where}.",
            _read_csv(fs / "mae_new.csv"), "model", "mae_new",
        )
    )  # fmt: skip
    ov = _read_csv(fs / "overload.csv")
    ov_theta = float(ov["theta"].min())
    ov = ov[ov["theta"] == ov_theta].assign(c=0)
    s3.tables.append(
        _pivot_table(
            "forecast_overload_f1",
            f"So sánh F1 phát hiện overload CPU (nhãn y > {ov_theta:g}) giữa các model, "
            f"{where}; cao hơn là tốt hơn.",
            ov, "model", "f1", direction="max",
        )
    )  # fmt: skip
    s3.tables.append(
        _tests_table(
            "forecast_tests_fa",
            "So sánh mỗi model mới (A) với RNN-paper (B) cho từng máy: Wilcoxon trên MAE của 200 "
            "máy (trung bình qua seed chung của A và B), HL-CI 95% của chênh lệch median, DM "
            "(HAC) và Holm trong family F-A. ✓ khi cả hai p_Holm < 0,05 và HL-CI hẳn dưới 0.",
            fa,
        )
    )

    s4 = Section(SECTION_TITLES[3])
    s4.notes.append(
        "Phép so sánh (3) của Spec §4.7: chấm trên chuỗi trung bình 200 máy đúng kiểu bài gốc. "
        "`*_avg200` là trung bình dự báo per-machine; `*_direct` là RNN dự báo thẳng chuỗi "
        "trung bình."
    )
    m200 = _read_csv(fs / "mean200.csv")
    for key, lab in (("mae", "MAE"), ("rmse", "RMSE")):
        s4.tables.append(
            _pivot_table(
                f"mean200_{key}",
                f"So sánh {lab} trên chuỗi CPU/MEM trung bình 200 máy giữa phương pháp (a) gộp "
                "dự báo từng máy và (b) dự báo thẳng chuỗi trung bình, trên đoạn test, thang % "
                "gốc.",
                m200, "method", key,
            )
        )  # fmt: skip

    s5 = Section(SECTION_TITLES[4])
    abl = pooled[pooled["model"].str.startswith("gnn_gru")]
    s5.tables.append(
        _pivot_table(
            "ablation_mae",
            "So sánh MAE giữa GNN+GRU và các ablation (Level, bỏ instance, bỏ container, thêm "
            f"App), {where}.",
            abl, "model", "mae",
        )
    )  # fmt: skip
    s5.tables.append(
        _tests_table(
            "forecast_tests_fb",
            "So sánh GNN+GRU (A) với từng ablation (B) cho từng máy, cùng quy trình kiểm định, "
            "family F-B. ✓ nghĩa là bỏ thành phần đó làm tệ đi có ý nghĩa.",
            fb,
        )
    )
    lat_path = fs / "latency.csv"
    if lat_path.is_file():
        lat = pd.read_csv(lat_path)
        rows = [
            [(str(r.model), False), (_fmt(r.p50_ms, 2), False), (_fmt(r.p99_ms, 2), False)]
            for r in lat.itertuples()
        ]
        s5.tables.append(
            Table(
                "forecast_latency",
                "So sánh latency (ms) của một lần dự báo cả cụm giữa các model, p50 và p99 "
                "trên nhiều lần đo.",
                ["model", "p50 (ms)", "p99 (ms)"], rows, lat,
            )
        )  # fmt: skip
    concl = [
        f"Forecasting F-A: {int((fa['conclusion'] == _WIN).sum())}/{len(fa)} so sánh (model mới "
        "so với RNN-paper) có ý nghĩa theo Wilcoxon + DM + HL-CI (Holm).",
        f"Forecasting F-B: GNN+GRU tốt hơn ablation có ý nghĩa ở "
        f"{int((fb['conclusion'] == _WIN).sum())}/{len(fb)} so sánh.",
    ]
    return [s2, s3, s4, s5], concl


def _tune_table(sel: dict[str, Any]) -> Table:
    rows = [
        [
            (k, False), (", ".join(f"{x:g}" for x in v["w"]), False), (f"{v['tau']:g}", False),
            (_fmt(v["overload_80"], 4), False), (_fmt(v["util_cpu"], 2), False),
            (_fmt(v["rejection"], 4), False), ("có" if v["constraint_met"] else "không", False),
        ]
        for k, v in sel.items()
    ]  # fmt: skip
    raw = pd.DataFrame(
        [{"source": k, **{kk: str(vv) for kk, vv in v.items()}} for k, v in sel.items()]
    )
    header = ["Nguồn", "w", "τ_OR", "Overload 80", "Util CPU", "Rejection", "Thoả ràng buộc"]
    what = (
        "Trọng số (w1, w2, w3) và τ_OR được chọn cho mỗi nguồn dự báo, từ tune trên đoạn cal "
        "(rejection không vượt LL, overload nhỏ nhất)."
    )
    return Table("tune_selected", what, header, rows, raw)


def _sched_sections(results_dir: Path, n_boot: int) -> tuple[list[Section], list[str]]:
    """Các mục 6-8 (Spec §6.4, §6.5) và các dòng kết luận scheduling."""
    s6, s7, s8 = (Section(SECTION_TITLES[i]) for i in (5, 6, 7))
    runs, series = load_sched_runs(results_dir)
    if runs.empty:
        for s in (s6, s7, s8):
            s.notes.append("Chưa có run scheduling nào hoàn tất (chạy stage 05).")
        return [s6, s7, s8], ["Scheduling: chưa có kết quả."]
    concl: list[str] = []
    main = runs[runs["exp"] == "main"]
    marks, sens = _significance(runs, series, n_boot)
    if len(main):
        n0, th0 = int(main["N"].iloc[0]), float(main["theta"].iloc[0])
        s6.tables.append(
            _sched_table(
                "sched_main",
                f"So sánh các scheduler theo metric §6.4 trên đoạn test (N={n0}, θ={th0:g}, mean "
                "± std qua seed). ✓ = CI 95% (circular block bootstrap) của chênh lệch với "
                f"baseline Least-Loaded ({_REF_SCHED}) hẳn về phía có lợi.",
                main, marks,
            )
        )  # fmt: skip
        mom = main[main["label"].str.startswith("moms:")]
        if len(mom) and _REF_SCHED in set(main["label"]):
            ov = mom.groupby("label")["overload_80"].mean()
            best = ov.idxmin()
            wins = sorted(m for (lab, m) in marks if lab == best)
            ref = main[main["label"] == _REF_SCHED]["overload_80"].mean()
            concl.append(
                f"Scheduling: {best} có {len(wins)} metric tốt hơn Least-Loaded có ý nghĩa "
                f"({', '.join(wins) or 'không có'}); overload_80 trung bình {ov[best]:.4f} so "
                f"với {ref:.4f}."
            )
    if len(sens):
        s6.tables.extend(_sens_tables(main, sens))
    sel_path = results_dir / "tune" / "selected.json"
    if sel_path.is_file():
        s6.tables.append(_tune_table(json.loads(sel_path.read_text(encoding="utf-8"))))
    par_path = results_dir / "tune" / "pareto.csv"
    if par_path.is_file():
        s6.figures.append(
            ("Pareto Overload–Utilization (tune trên cal)", _fig_pareto(pd.read_csv(par_path)))
        )
    abl = runs[runs["exp"] == "ablation"]
    if len(abl):
        full = main[main["label"].str.startswith("moms:gnn_gru") & main["seed"].isin(abl["seed"])]
        s7.tables.append(
            _sched_table(
                "sched_ablation",
                "So sánh các biến thể MOMS (chỉ OR, OR + Imb, OR Gaussian, OR max_h) với MOMS "
                "đầy đủ trên đoạn test, cùng seed, mean ± std.",
                pd.concat([full.assign(label="moms (đầy đủ)"), abl]),
            )
        )  # fmt: skip
    else:
        s7.notes.append("Chưa có run ablation MOMS.")
    rob = runs[runs["exp"] == "robust"]
    if len(rob):
        s8.figures.append(("Overload Rate theo N và θ", _fig_overload_cond(runs)))
        s8.tables.append(
            _cond_table(
                "sched_robust",
                "So sánh Overload Rate (80) của các scheduler khi đổi N hoặc θ_cpu của "
                "scheduler (trọng số tune ở θ = 80), đoạn test, mean ± std.",
                rob, "overload_80",
            )
        )  # fmt: skip
    noise = runs[runs["exp"] == "noise"]
    if len(noise):
        s8.tables.append(
            _cond_table(
                "sched_noise",
                "So sánh Overload Rate (80) của MOMS khi dự báo bị cộng nhiễu AR(1) với hệ số "
                "κ, đoạn test, mean ± std.",
                noise, "overload_80",
            )
        )  # fmt: skip
    scal = runs[runs["exp"] == "scal"]
    if len(scal):
        s8.figures.append(("Latency p50 theo N", _fig_latency(scal)))
        s8.tables.append(
            _cond_table(
                "sched_scal_latency",
                "So sánh latency p50 (µs/quyết định) của các scheduler khi đổi N, đoạn test.",
                scal, "latency_p50_us",
            )
        )  # fmt: skip
    return [s6, s7, s8], concl


def build_report(
    results_dir: Path,
    baseline_summary: Path,
    out_dir: Path,
    n_boot: int | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Sinh `report.html`, `tables/*.csv` và `summary.md` (Spec §7.1).

    Args:
        results_dir: Thư mục kết quả đã scope theo budget (chứa `forecast/`, `tune/`, `sched/`).
        baseline_summary: `pattern_summary.csv` của baseline (chỉ đọc, không ghi).
        out_dir: Thư mục ghi report.
        cache_dir: Cache dữ liệu (cho biểu đồ ví dụ 3 máy); mặc định `cache_dir` của config.
        n_boot: Số lần bootstrap của kiểm định scheduling; mặc định `stats.n_boot` (10000).

    Returns:
        Đường dẫn `report.html`.

    Raises:
        FileNotFoundError: Thiếu `baseline_summary` hoặc CSV tổng hợp forecasting.
    """
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    if not Path(baseline_summary).is_file():
        raise FileNotFoundError(f"Thiếu {baseline_summary}")
    n_boot = int(get_config()["stats"]["n_boot"]) if n_boot is None else n_boot
    baseline = pd.read_csv(baseline_summary)
    fsec, fconcl = _forecast_sections(
        results_dir / "forecast" / "summary",
        baseline,
        results_dir,
        Path(cache_dir or get_config()["cache_dir"]),
    )
    ssec, sconcl = _sched_sections(results_dir, n_boot)
    concl = [*fconcl, *sconcl]
    sections = [
        Section(SECTION_TITLES[0], notes=concl),
        *fsec,
        *ssec,
        Section(SECTION_TITLES[8], notes=_LIMITS),
    ]
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    for sec in sections:
        for t in sec.tables:
            t.raw.to_csv(out_dir / "tables" / f"{t.name}.csv", index=False, encoding="utf-8")
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR), autoescape=select_autoescape(["j2", "html"])
    )
    path = out_dir / "report.html"
    path.write_text(env.get_template("report.html.j2").render(sections=sections), encoding="utf-8")
    lines = ["# Tóm tắt kết quả", "", *[f"- {c}" for c in concl], ""]
    lines.append("Chi tiết và bảng đầy đủ trong `report.html` và `tables/*.csv`.")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Ghi report vào %s", path)
    return path
