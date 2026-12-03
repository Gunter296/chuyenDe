"""Nội dung riêng của từng trang stage (Spec §5.3-§5.5 của thiết kế 2026-12-03).

`sections_for(stage, cfg, status)` trả danh sách HTML các phần của trang. Mọi hàm chỉ đọc file
kết quả; thiếu file thì phần đó hiện "Chưa có dữ liệu" thay vì ném lỗi.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from wa.config import WA_ROOT, split_bounds
from wa.report.stage_pages import NO_DATA, _esc, svg_bars, svg_lines, svg_scatter

_CHANNEL = {0: "CPU", 1: "MEM"}
_RATIO_MIN = 2.0  # |gap| / std seed của model tham chiếu < 2 thì 1 seed có thể kết luận sai


# ------------------------------------------------------------------------------ số liệu stage 03


def _numeric_seeds(pooled: pd.DataFrame) -> pd.DataFrame:
    """Bỏ dòng `seed = "mean"` (do `forecast_summary` thêm) và đưa `seed` về số."""
    df = pooled[pooled["seed"].astype(str) != "mean"].copy()
    df["seed"] = pd.to_numeric(df["seed"])
    return df


def seed_evidence(pooled: pd.DataFrame, ref: str = "rnn_paper") -> pd.DataFrame:
    """Dẫn chứng một seed so với nhiều seed cho từng `(horizon_bins, c, model)`.

    Args:
        pooled: `pooled.csv` (cột `model, seed, c, mae, horizon_bins`).
        ref: Model tham chiếu (RNN-paper của bài gốc).

    Returns:
        DataFrame cột `model, horizon_bins, c, mean, std, min, max, n_seeds, wins_vs_ref,
        n_pairs, gap, ratio, one_seed_unreliable`. `gap` là trung bình (MAE model − MAE ref) trên
        các seed chung; `wins_vs_ref` là số seed chung mà model thấp hơn ref; `ratio` là
        `|gap| / std seed của ref` (NaN nếu ref chỉ có một seed); `one_seed_unreliable` là
        `ratio < 2` hoặc NaN (không đủ căn cứ). Dòng của chính `ref` có `gap, ratio` là NaN.
    """
    df = _numeric_seeds(pooled)
    rows: list[dict[str, Any]] = []
    for (hb, c), g in df.groupby(["horizon_bins", "c"]):
        wide = g.pivot_table(index="seed", columns="model", values="mae")
        ref_s = wide[ref].dropna() if ref in wide else pd.Series(dtype=float)
        std_ref = float(ref_s.std(ddof=1)) if len(ref_s) > 1 else math.nan
        for model in wide.columns:
            vals = wide[model].dropna()
            common = vals.index.intersection(ref_s.index)
            is_ref = model == ref
            gap = (
                math.nan
                if is_ref or len(common) == 0
                else float((vals[common] - ref_s[common]).mean())
            )
            ratio = math.nan
            if not is_ref and math.isfinite(gap) and math.isfinite(std_ref) and std_ref > 0:
                ratio = abs(gap) / std_ref
            rows.append(
                {
                    "model": model,
                    "horizon_bins": int(hb),
                    "c": int(c),
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else math.nan,
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "n_seeds": int(len(vals)),
                    "wins_vs_ref": 0 if is_ref else int((vals[common] < ref_s[common]).sum()),
                    "n_pairs": 0 if is_ref else int(len(common)),
                    "gap": gap,
                    "ratio": ratio,
                    "one_seed_unreliable": (not is_ref) and not (ratio >= _RATIO_MIN),
                }
            )
    return pd.DataFrame(rows)


def model_ranks(pooled: pd.DataFrame) -> pd.DataFrame:
    """Hạng model (1 = MAE trung bình thấp nhất) theo từng `(horizon_bins, c)`."""
    df = _numeric_seeds(pooled)
    m = df.groupby(["horizon_bins", "c", "model"])["mae"].mean().rename("mean").reset_index()
    m["rank"] = m.groupby(["horizon_bins", "c"])["mean"].rank(method="min").astype(int)
    return m


def _col_label(c: int, horizon_bins: int) -> str:
    return f"{_CHANNEL.get(c, f'c{c}')} {horizon_bins * 5} phút"


def _fmt(v: float, digits: int = 3) -> str:
    return "-" if v is None or not math.isfinite(v) else f"{v:.{digits}f}"


# ------------------------------------------------------------------------------ phần của trang 03


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _curves_html(cfg: dict[str, Any]) -> str:
    """Đường val MAE theo epoch: các run seed 0 đã xong và run đang chạy (history_partial)."""
    base = Path(cfg["results_dir"]) / "forecast"
    lines: dict[str, list[float]] = {}
    for hist in sorted(base.glob("*/seed0/history.json")):
        data = _read_json(hist)
        name = hist.parent.parent.name
        if isinstance(data, dict):
            lines[name] = list(data.get("val_mae", []))
        elif isinstance(data, list):
            for c, h in enumerate(data):
                lines[f"{name} {_CHANNEL.get(c, c)}"] = list(h.get("val_mae", []))
    for part in sorted(base.glob("*/seed*/history_partial.json")):
        if (part.parent / "DONE").exists():
            continue
        data = _read_json(part)
        if isinstance(data, dict):
            tag = "" if data.get("c") is None else f" {_CHANNEL.get(data['c'], data['c'])}"
            lines[f"ĐANG CHẠY {part.parent.parent.name} {part.parent.name}{tag}"] = list(
                data.get("val_mae", [])
            )
    return svg_lines(lines, title="Val MAE theo epoch (seed 0 và run đang chạy)")


def _bars_html(ev: pd.DataFrame) -> str:
    figs = []
    for (c, hb), g in ev.groupby(["c", "horizon_bins"]):
        series = [(r.model, r.mean, r.std) for r in g.sort_values("mean").itertuples()]
        figs.append(svg_bars(series, title=f"MAE {_col_label(c, hb)} (mean ± std qua seed)"))
    return "".join(figs) or NO_DATA


def _seed_table_html(ev: pd.DataFrame, ref: str = "rnn_paper") -> str:
    head = (
        "<tr><th>Cột</th><th>Model</th><th>MAE mean ± std (số seed)</th><th>min–max</th>"
        f"<th>Thắng {_esc(ref)}</th><th>Chênh lệch TB</th>"
        f"<th>Chênh lệch / std seed {_esc(ref)}</th>"
        "<th>Kết luận</th></tr>"
    )
    rows = []
    for r in ev.sort_values(["c", "horizon_bins", "mean"]).itertuples():
        if r.model == ref:
            verdict, wins = "tham chiếu", "-"
        else:
            wins = f"{r.wins_vs_ref}/{r.n_pairs}"
            verdict = "1 seed có thể sai" if r.one_seed_unreliable else "ổn định qua seed"
        rows.append(
            f"<tr><td>{_esc(_col_label(r.c, r.horizon_bins))}</td><td>{_esc(r.model)}</td>"
            f"<td>{_fmt(r.mean)} ± {_fmt(r.std)} ({r.n_seeds})</td>"
            f"<td>{_fmt(r.min)}–{_fmt(r.max)}</td><td>{wins}</td><td>{_fmt(r.gap)}</td>"
            f"<td>{_fmt(r.ratio, 1)}</td><td>{verdict}</td></tr>"
        )
    return f"<table>{head}{''.join(rows)}</table>"


def _rank_line(df: pd.DataFrame, col: str) -> str:
    sub = df.dropna(subset=[col]).sort_values(col)
    return " < ".join(_esc(m) for m in sub["model"])


def paper_html(df: pd.DataFrame) -> str:
    """Bảng "Tái tạo bài gốc" và thứ hạng model theo bài báo so với tái tạo (spec §4.7, (1))."""
    need = {"var", "model", "MAE", "RMSE", "paper_MAE", "paper_RMSE"}
    if not need <= set(df.columns):
        return NO_DATA
    rows = "".join(
        f"<tr><td>{_esc(r.var)}</td><td>{_esc(r.model)}</td><td>{_fmt(r.paper_MAE)}</td>"
        f"<td>{_fmt(r.MAE, 4)}</td><td>{_fmt(r.paper_RMSE)}</td><td>{_fmt(r.RMSE, 4)}</td></tr>"
        for r in df.itertuples()
    )
    ranks = []
    for var, g in df.groupby("var"):
        paper_g = g.dropna(subset=["paper_MAE"])
        if paper_g.empty:
            continue
        ranks.append(
            f"<li>{_esc(var)}: thứ hạng bài báo (MAE tăng dần) {_rank_line(paper_g, 'paper_MAE')}; "
            f"tái tạo {_rank_line(paper_g, 'MAE')}</li>"
        )
    return (
        "<table><tr><th>Biến</th><th>Model</th><th>MAE (bài báo)</th><th>MAE (tái tạo)</th>"
        f"<th>RMSE (bài báo)</th><th>RMSE (tái tạo)</th></tr>{rows}</table>"
        f"<ul>{''.join(ranks)}</ul>"
        '<p class="note">Bài gốc dự báo một chuỗi trung bình toàn cụm trên thang Min-Max và chỉ '
        "công bố một cặp số cho RNN, không ghi horizon, nên chỉ so được thứ hạng model, không so "
        "độ lớn sai số với dự báo từng máy của cách mới (spec §4.7).</p>"
    )


def stage03_sections(cfg: dict[str, Any]) -> list[str]:
    """Các phần của trang stage 03."""
    pooled_path = Path(cfg["results_dir"]) / "forecast" / "summary" / "pooled.csv"
    parts = ["<h2>Đường học (val MAE theo epoch)</h2>" + _curves_html(cfg)]
    if not pooled_path.is_file():
        parts.append("<h2>Kết quả theo model</h2>" + NO_DATA)
        parts.append("<h2>Một seed so với nhiều seed</h2>" + NO_DATA)
    else:
        ev = seed_evidence(pd.read_csv(pooled_path))
        parts.append("<h2>MAE từng máy theo model</h2>" + _bars_html(ev))
        parts.append(
            "<h2>Một seed so với nhiều seed</h2>"
            + _seed_table_html(ev)
            + '<p class="note">Wilcoxon, DM và Holm của stage 03 trung bình MAE qua seed rồi mới '
            "kiểm, nên đo biến thiên giữa các máy và theo thời gian, không đo biến thiên giữa các "
            'seed. Phần đó chỉ thể hiện ở std qua seed và bảng này. Dòng "1 seed có thể sai": '
            "chênh lệch nhỏ hơn 2 lần std seed của model tham chiếu.</p>"
        )
    pattern = WA_ROOT.parent / "results" / "pattern_summary.csv"
    paper = paper_html(pd.read_csv(pattern)) if pattern.is_file() else NO_DATA
    parts.append("<h2>Đối chiếu bài gốc</h2>" + paper)
    return parts


# ------------------------------------------------------------------------------ bảng và tiện ích


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _hours(seconds: float) -> float:
    return float(seconds) / 3600.0


# ------------------------------------------------------------------------------ stage 00-02


def stage00_sections(cfg: dict[str, Any]) -> list[str]:
    """Môi trường, cảnh báo và thời gian ước lượng từ `benchmark.json`."""
    bm = _read_json(Path(cfg["results_dir"]) / "benchmark.json")
    if not isinstance(bm, dict):
        return ["<h2>Benchmark</h2>" + NO_DATA]
    env, est, bench = bm.get("env") or {}, bm.get("estimate"), bm.get("bench")
    parts = []
    warn = []
    min_ram = float(cfg.get("benchmark", {}).get("min_free_ram_gb", 8))
    if env.get("ram_free_gb") is not None and float(env["ram_free_gb"]) < min_ram:
        warn.append(f"RAM trống {env['ram_free_gb']} GB, thấp hơn khuyến nghị {min_ram:g} GB.")
    if not env.get("cuda_available", True):
        warn.append("Không có GPU CUDA: train chạy CPU, rất chậm.")
    if warn:
        parts.append('<p class="err">' + "<br>".join(_esc(w) for w in warn) + "</p>")
    parts.append(
        "<h2>Môi trường</h2>"
        + _table(["Mục", "Giá trị"], [[_esc(k), _esc(v)] for k, v in env.items()])
    )
    if est:
        stages = [k for k in ("03", "04", "05") if k in est.get("stage_s", {})]
        typ = [(f"Stage {k}", _hours(est["stage_s"][k]), None) for k in stages]
        worst = [(f"Stage {k}", _hours(est["stage_worst_s"][k]), None) for k in stages]
        parts.append(
            f"<h2>Thời gian ước lượng</h2><p>Thường gặp {est['hours']:.2f} giờ, "
            f"xấu nhất {est['hours_worst']:.2f} giờ (stage 03-05).</p>"
            + svg_bars(typ, title="Ước lượng thường gặp (giờ)")
            + svg_bars(worst, title="Ước lượng xấu nhất (giờ)")
        )
    else:
        parts.append("<p class='note'>Chưa benchmark (thiếu cache); chạy lại sau stage 02.</p>")
    if isinstance(bench, dict):
        parts.append(
            "<h2>Số đo benchmark</h2>"
            + _table(["Mục", "Giá trị"], [[_esc(k), _esc(_fmt(v, 2))] for k, v in bench.items()])
        )
    return parts


def stage01_sections(cfg: dict[str, Any]) -> list[str]:
    """Số máy, số bin và các đoạn split fit/val/cal/test."""
    machines = _read_json(Path(cfg["cache_dir"]) / "machines.json")
    n_bins = int(cfg["n_bins"])
    head = f"<p>Số bin: <b>{n_bins}</b> (mỗi bin {int(cfg['bin_s'])} s). "
    head += (
        f"Số machine: <b>{len(machines)}</b>.</p>"
        if isinstance(machines, list)
        else "Số machine: chưa có dữ liệu.</p>"
    )
    rows = [
        [_esc(name), str(a), str(b), str(b - a), f"{100 * (b - a) / n_bins:.1f}%"]
        for name, (a, b) in split_bounds(n_bins).items()
    ]
    return [
        "<h2>Dữ liệu đã dựng cache</h2>" + head,
        "<h2>Chia đoạn thời gian</h2>"
        + _table(["Đoạn", "Bin đầu", "Bin cuối", "Số bin", "Tỉ lệ"], rows),
    ]


def stage02_sections(cfg: dict[str, Any]) -> list[str]:
    """Số snapshot và dung lượng theo `edge_set`."""
    snap = Path(cfg["cache_dir"]) / "snapshots"
    rows, bars = [], []
    for d in sorted(p for p in snap.glob("*") if p.is_dir()):
        files = list(d.glob("G_*.pt"))
        size = sum(f.stat().st_size for f in files)
        rows.append([_esc(d.name), str(len(files)), str(cfg["n_bins"]), f"{size / 2**20:.1f} MB"])
        bars.append((d.name, float(len(files)), None))
    if not rows:
        return ["<h2>Snapshot</h2>" + NO_DATA]
    return [
        "<h2>Snapshot theo edge_set</h2>"
        + _table(["edge_set", "Số snapshot", "Cần có", "Dung lượng"], rows)
        + svg_bars(bars, title="Số snapshot theo edge_set")
    ]


# ------------------------------------------------------------------------------ stage 04-06


def _mean_metrics(paths: list[Path], keys: list[str]) -> dict[str, tuple[float, float]]:
    """Mean và std (ddof = 0) của các metric qua các file `metrics.json`."""
    data = [d for d in (_read_json(p) for p in paths) if isinstance(d, dict)]
    out: dict[str, tuple[float, float]] = {}
    for k in keys:
        vals = [float(d[k]) for d in data if d.get(k) is not None]
        if vals:
            m = sum(vals) / len(vals)
            out[k] = (m, math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)))
    return out


def stage04_sections(cfg: dict[str, Any]) -> list[str]:
    """Pareto của lưới (w, τ), trọng số được chọn và so với Least-Loaded."""
    tune = Path(cfg["results_dir"]) / "tune"
    parts = []
    pareto = tune / "pareto.csv"
    if pareto.is_file():
        df = pd.read_csv(pareto)
        pts = [
            (
                float(r.util_cpu),
                float(r.overload_80),
                f"{r.source} w=({r.w1:g}, {r.w2:g}, {r.w3:g}) τ={r.tau:g}: "
                f"overload_80={r.overload_80:.4f}, util_cpu={r.util_cpu:.2f}, "
                f"rejection={r.rejection:.4f}",
                bool(r.pareto),
            )
            for r in df.itertuples()
        ]
        parts.append(
            "<h2>Pareto của lưới (w, τ)</h2>"
            + svg_scatter(pts, title="overload_80 theo util_cpu (điểm đỏ: Pareto)",
                          x_label="util_cpu (%)", y_label="overload_80")
        )  # fmt: skip
    else:
        parts.append("<h2>Pareto của lưới (w, τ)</h2>" + NO_DATA)
    sel = _read_json(tune / "selected.json")
    rows: list[list[str]] = []
    if isinstance(sel, dict):
        for src, v in sel.items():
            w = ", ".join(f"{x:g}" for x in v.get("w", []))
            rows.append(
                [_esc(src), f"({w})", _fmt(v.get("tau"), 2), _fmt(v.get("overload_80"), 4),
                 _fmt(v.get("util_cpu"), 2), _fmt(v.get("rejection"), 4),
                 "đạt" if v.get("constraint_met") else "không đạt"]
            )  # fmt: skip
    ll = _mean_metrics(
        sorted(tune.glob("ll/*/seed*/metrics.json")), ["overload_80", "util_cpu", "rejection"]
    )
    if ll:
        rows.append(
            ["Least-Loaded (baseline)", "-", "-", _fmt(ll["overload_80"][0], 4),
             _fmt(ll["util_cpu"][0], 2), _fmt(ll["rejection"][0], 4), "-"]
        )  # fmt: skip
    parts.append(
        "<h2>Trọng số được chọn</h2>"
        + (
            _table(
                ["Nguồn dự báo", "w", "τ", "overload_80", "util_cpu", "rejection", "ràng buộc"],
                rows,
            )
            if rows
            else NO_DATA
        )
    )
    return parts


_SCHED_METRICS = [
    "overload_80",
    "overload_90",
    "overload_mem95",
    "util_cpu",
    "imbalance",
    "rejection",
    "mean_wait",
]


def stage05_sections(cfg: dict[str, Any]) -> list[str]:
    """Metric theo policy (mean ± std qua seed) và chênh lệch so với Least-Loaded."""
    sched = Path(cfg["results_dir"]) / "sched"
    pol: dict[str, dict[str, tuple[float, float]]] = {}
    for d in sorted(p for p in (sched / "main").glob("*") if p.is_dir()):
        paths = sorted(d.glob("*/seed*/metrics.json"))
        if paths:
            pol[d.name] = _mean_metrics(paths, _SCHED_METRICS)
    counts = {
        e.name: len(list(e.glob("*/*/seed*/metrics.json")))
        for e in sorted(sched.glob("*"))
        if e.is_dir()
    }
    parts = []
    if not pol:
        parts.append("<h2>Policy so với Least-Loaded</h2>" + NO_DATA)
    else:
        base = pol.get("ll", {})
        rows = []
        for name, m in pol.items():
            cells = [_esc("Least-Loaded (ll)" if name == "ll" else name)]
            for k in _SCHED_METRICS:
                if k not in m:
                    cells.append("-")
                    continue
                txt = f"{m[k][0]:.3f} ± {m[k][1]:.3f}"
                if name != "ll" and k in base:
                    txt += f" ({m[k][0] - base[k][0]:+.3f})"
                cells.append(txt)
            rows.append(cells)
        bars = [
            (n, m["overload_80"][0], m["overload_80"][1])
            for n, m in pol.items()
            if "overload_80" in m
        ]
        parts.append(
            "<h2>Policy so với Least-Loaded (thí nghiệm chính)</h2>"
            + svg_bars(bars, title="overload_80 theo policy (mean ± std qua seed)")
            + _table(["Policy", *_SCHED_METRICS], rows)
            + '<p class="note">Trong ngoặc: chênh lệch trung bình so với Least-Loaded (âm là '
            "tốt hơn với overload, rejection, imbalance, mean_wait). Kiểm định ý nghĩa bằng "
            "bootstrap nằm ở report stage 06.</p>"
        )
    if counts:
        parts.append(
            "<h2>Số run đã xong theo nhóm</h2>"
            + _table(["Nhóm", "Số run"], [[_esc(k), str(v)] for k, v in counts.items()])
        )
    return parts


def stage06_sections(cfg: dict[str, Any]) -> list[str]:
    """Liên kết tới report và các kết luận chính trong `summary.md`."""
    rep = Path(cfg["results_dir"]) / "report"
    parts = []
    if (rep / "report.html").is_file():
        parts.append('<h2>Report</h2><p><a href="../report/report.html">Mở report.html</a></p>')
    else:
        parts.append("<h2>Report</h2>" + NO_DATA)
    summary = rep / "summary.md"
    if summary.is_file():
        parts.append(
            "<h2>Kết luận chính</h2><pre>" + _esc(summary.read_text(encoding="utf-8")) + "</pre>"
        )
    return parts


def sections_for(stage: str, cfg: dict[str, Any], status: Any) -> list[str]:
    """Danh sách HTML các phần riêng của trang `stage` (rỗng nếu `stage` không hợp lệ)."""
    builders = {
        "00": stage00_sections,
        "01": stage01_sections,
        "02": stage02_sections,
        "03": stage03_sections,
        "04": stage04_sections,
        "05": stage05_sections,
        "06": stage06_sections,
    }
    build = builders.get(stage)
    return build(cfg) if build else []
