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

from wa.config import WA_ROOT
from wa.report.stage_pages import NO_DATA, _esc, svg_bars, svg_lines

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


def sections_for(stage: str, cfg: dict[str, Any], status: Any) -> list[str]:
    """Danh sách HTML các phần riêng của trang `stage` (rỗng nếu stage chưa có nội dung riêng)."""
    if stage == "03":
        return stage03_sections(cfg)
    return []
