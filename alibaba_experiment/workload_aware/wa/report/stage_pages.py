"""Trang HTML theo dõi từng stage của `run_all` (Spec §5.3 của thiết kế 2026-12-03).

Mỗi stage 00-06 có một trang `results/<budget>/pages/NN.html` và có `pages/index.html` liên kết
tất cả. Trang tự chứa (CSS và SVG inline, không JS, không CDN) nên mở bằng double-click là xem
được. Khi stage đang chạy, trang có `<meta refresh>` 15 giây và `run_all` dựng lại nó định kỳ.
Lỗi sinh trang không bao giờ được làm hỏng stage: `write_stage_page` bắt mọi lỗi và vẫn ghi một
trang có thông báo lỗi.

Biểu đồ là SVG do Python sinh; mỗi phần tử có `<title>` làm tooltip khi rê chuột.
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wa.runner import DONE_NAME, stage_marker

logger = logging.getLogger(__name__)

REFRESH_S = 15
STAGE_TITLES: dict[str, str] = {
    "00": "Môi trường và benchmark",
    "01": "Dựng cache dữ liệu",
    "02": "Snapshot đồ thị",
    "03": "Dự báo (train và đánh giá)",
    "04": "Tune trọng số MOMS",
    "05": "Thí nghiệm scheduling",
    "06": "Report tổng hợp",
}
STATE_LABELS: dict[str, str] = {
    "pending": "Chưa chạy",
    "running": "Đang chạy",
    "done": "Đã xong",
    "stopped": "Đã dừng chủ động (chạy lại đúng lệnh cũ để tiếp tục)",
    "failed": "Lỗi",
}
_PALETTE = ["#2a6fdb", "#d9534f", "#2e9e5b", "#b8860b", "#8e44ad", "#17a2b8", "#e67e22", "#555"]
NO_DATA = '<p class="empty">Chưa có dữ liệu.</p>'

_CSS = """
body{font:15px/1.5 system-ui,Segoe UI,sans-serif;margin:0;color:#1d2330;background:#f5f6f8}
main{max-width:980px;margin:0 auto;padding:20px}
h1{font-size:22px;margin:.2em 0}h2{font-size:17px;margin:1.4em 0 .4em}
nav a{margin-right:12px;color:#2a6fdb;text-decoration:none}
.card{background:#fff;border:1px solid #dde1e7;border-radius:8px;padding:14px 18px;margin:12px 0}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-size:13px;color:#fff}
.pending{background:#8a93a3}.running{background:#2a6fdb}.done{background:#2e9e5b}
.stopped{background:#b8860b}.failed{background:#d9534f}
.bar{background:#e6e9ee;border-radius:6px;height:14px;overflow:hidden}
.bar>span{display:block;height:100%;background:#2a6fdb}
table{border-collapse:collapse;width:100%;font-size:14px}
td,th{border-bottom:1px solid #e6e9ee;padding:4px 8px;text-align:left}
.empty{color:#6b7280;font-style:italic}.note{color:#555;font-size:13px}
.err{color:#b02a2a}svg text{font:12px system-ui,sans-serif;fill:#333}
svg .hl{fill:#d9534f}svg .axis{stroke:#9aa3b2}
"""


@dataclass(frozen=True)
class StageStatus:
    """Trạng thái một stage: `pending`, `running`, `done`, `stopped` hoặc `failed`."""

    state: str
    elapsed_s: float | None = None
    eta_s: float | None = None
    updated: str = ""


# ------------------------------------------------------------------------------ tiện ích


def write_atomic(path: Path, text: str) -> None:
    """Ghi `text` vào `path` nguyên tử (`.tmp` rồi `os.replace`); thử lại 3 lần nếu bị khoá."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(3):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.2)


def _esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _num(v: float) -> str:
    return f"{v:.4g}"


def _fmt_s(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "không rõ"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h} g {m:02d} ph" if h else f"{m} ph {sec:02d} s"


def pages_dir(cfg: dict[str, Any]) -> Path:
    """Thư mục chứa các trang của budget hiện tại."""
    return Path(cfg["results_dir"]) / "pages"


# ------------------------------------------------------------------------------ biểu đồ SVG


def _svg(w: int, h: int, body: str, title: str) -> str:
    return (
        f"<figure><figcaption><b>{_esc(title)}</b></figcaption>"
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{_esc(title)}" '
        f'xmlns="http://www.w3.org/2000/svg">{body}</svg></figure>'
    )


def svg_bars(series: list[tuple[str, float, float | None]], *, title: str) -> str:
    """Biểu đồ cột ngang `mean ± std`; mỗi phần tử là `(nhãn, mean, std hoặc None)`."""
    rows = [(n, m, s) for n, m, s in series if m is not None and math.isfinite(m)]
    if not rows:
        return NO_DATA
    left, width, row_h = 170, 640, 26
    top = max(m + (s if s and math.isfinite(s) else 0.0) for _, m, s in rows) or 1.0
    scale = (width - left - 60) / top
    body = []
    for i, (name, mean, std) in enumerate(rows):
        y = 8 + i * row_h
        std_ok = std is not None and math.isfinite(std)
        tip = f"{name}: {_num(mean)}" + (f" ± {_num(std)}" if std_ok else "")
        parts = [
            f"<title>{_esc(tip)}</title>",
            f'<text x="{left - 8}" y="{y + 14}" text-anchor="end">{_esc(name)}</text>',
            f'<rect x="{left}" y="{y}" width="{max(mean * scale, 1):.1f}" height="18" '
            f'fill="{_PALETTE[i % len(_PALETTE)]}"/>',
        ]
        if std_ok:
            x0, x1 = left + max(mean - std, 0) * scale, left + (mean + std) * scale
            parts.append(
                f'<line class="axis" x1="{x0:.1f}" x2="{x1:.1f}" y1="{y + 9}" y2="{y + 9}"/>'
            )
        parts.append(f'<text x="{left + mean * scale + 6:.1f}" y="{y + 14}">{_num(mean)}</text>')
        body.append(f"<g>{''.join(parts)}</g>")
    return _svg(width, 16 + len(rows) * row_h, "".join(body), title)


def svg_lines(lines: dict[str, list[float]], *, title: str, x_label: str = "epoch") -> str:
    """Biểu đồ đường; mỗi chuỗi là giá trị theo chỉ số 0, 1, 2...; NaN bị bỏ qua."""
    clean = {
        n: [(i, v) for i, v in enumerate(vals) if v is not None and math.isfinite(v)]
        for n, vals in lines.items()
    }
    clean = {n: pts for n, pts in clean.items() if pts}
    if not clean:
        return NO_DATA
    w, h, ml, mb = 640, 260, 52, 36
    xs = [i for pts in clean.values() for i, _ in pts]
    ys = [v for pts in clean.values() for _, v in pts]
    x_max, y_min, y_max = max(max(xs), 1), min(ys), max(ys)
    span = (y_max - y_min) or 1.0

    def px(i: float) -> float:
        return ml + (w - ml - 12) * i / x_max

    def py(v: float) -> float:
        return h - mb - (h - mb - 14) * (v - y_min) / span

    body = [
        f'<line class="axis" x1="{ml}" x2="{w - 12}" y1="{h - mb}" y2="{h - mb}"/>',
        f'<line class="axis" x1="{ml}" x2="{ml}" y1="14" y2="{h - mb}"/>',
        f'<text x="{ml - 6}" y="{py(y_max) + 4:.0f}" text-anchor="end">{_num(y_max)}</text>',
        f'<text x="{ml - 6}" y="{py(y_min) + 4:.0f}" text-anchor="end">{_num(y_min)}</text>',
        f'<text x="{(w + ml) / 2:.0f}" y="{h - 8}" text-anchor="middle">{_esc(x_label)}</text>',
    ]
    for k, (name, pts) in enumerate(clean.items()):
        color = _PALETTE[k % len(_PALETTE)]
        poly = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in pts)
        body.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{poly}"/>')
        for i, v in pts:
            tip = f"{name}, {x_label} {i}: {_num(v)}"
            body.append(
                f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="3" fill="{color}">'
                f"<title>{_esc(tip)}</title></circle>"
            )
        body.append(
            f'<text x="{ml + 8 + 120 * (k % 4)}" y="12" fill="{color}" '
            f'style="fill:{color}">{_esc(name)}</text>'
        )
    return _svg(w, h, "".join(body), title)


def svg_scatter(
    points: list[tuple[float, float, str, bool]], *, title: str, x_label: str, y_label: str
) -> str:
    """Biểu đồ phân tán; mỗi điểm là `(x, y, tooltip, nổi bật)`."""
    pts = [p for p in points if math.isfinite(p[0]) and math.isfinite(p[1])]
    if not pts:
        return NO_DATA
    w, h, ml, mb = 640, 300, 56, 40
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    xs, ys = (x1 - x0) or 1.0, (y1 - y0) or 1.0
    body = [
        f'<line class="axis" x1="{ml}" x2="{w - 12}" y1="{h - mb}" y2="{h - mb}"/>',
        f'<line class="axis" x1="{ml}" x2="{ml}" y1="14" y2="{h - mb}"/>',
        f'<text x="{(w + ml) / 2:.0f}" y="{h - 8}" text-anchor="middle">{_esc(x_label)}</text>',
        f'<text x="14" y="{h / 2:.0f}" transform="rotate(-90 14 {h / 2:.0f})" '
        f'text-anchor="middle">{_esc(y_label)}</text>',
        f'<text x="{ml}" y="{h - mb + 14}">{_num(x0)}</text>',
        f'<text x="{w - 12}" y="{h - mb + 14}" text-anchor="end">{_num(x1)}</text>',
        f'<text x="{ml - 6}" y="{h - mb}" text-anchor="end">{_num(y0)}</text>',
        f'<text x="{ml - 6}" y="22" text-anchor="end">{_num(y1)}</text>',
    ]
    for x, y, tip, hl in pts:
        cx, cy = ml + (w - ml - 12) * (x - x0) / xs, h - mb - (h - mb - 14) * (y - y0) / ys
        cls = ' class="hl"' if hl else ""
        fill = "" if hl else f' fill="{_PALETTE[0]}"'
        r = 5 if hl else 3.5
        body.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}"{cls}{fill}>'
            f"<title>{_esc(tip)}</title></circle>"
        )
    return _svg(w, h, "".join(body), title)


# ------------------------------------------------------------------------------ tiến độ, output


def _budget_of(cfg: dict[str, Any]) -> str:
    name = Path(cfg["results_dir"]).name
    return name if name in ("A", "B", "smoke") else "B"


def stage_progress(stage: str, cfg: dict[str, Any]) -> tuple[int, int]:
    """`(số run xong, tổng run)` của stage; stage không nhiều run theo `DONE` là `(0|1, 1)`.

    Stage 05 cần `tune/selected.json` để biết ma trận; thiếu thì trả `(0, 0)`.
    """
    budget = _budget_of(cfg)
    if stage == "03":
        from wa.train.predict import MODEL_REGISTRY, seeds_for

        c = dict(cfg)
        if budget == "smoke":
            sm = cfg["budget"]["smoke"]["seeds"]
            c["seeds"] = {**cfg["seeds"], "forecast_main": sm, "forecast_ablation": sm}
        jobs = [(m, s) for m in MODEL_REGISTRY for s in seeds_for(m, c)]
        base = Path(cfg["results_dir"]) / "forecast"
        done = sum((base / m / f"seed{s}" / DONE_NAME).exists() for m, s in jobs)
        return done, len(jobs)
    if stage in ("04", "05"):
        from wa.sim.experiments import run_dir, sched_matrix, tune_matrix

        if stage == "04":
            specs = tune_matrix(budget, cfg)
        else:
            sel = Path(cfg["results_dir"]) / "tune" / "selected.json"
            if not sel.is_file():
                return 0, 0
            specs = sched_matrix(budget, cfg, json.loads(sel.read_text(encoding="utf-8")))
        return sum((run_dir(s, cfg) / DONE_NAME).exists() for s in specs), len(specs)
    from wa.config import stage_dir

    return (1 if stage_marker(stage_dir(cfg, stage)).exists() else 0), 1


_OUTPUTS: dict[str, list[tuple[str, str]]] = {
    "00": [("r", "benchmark.json"), ("r", "env_benchmark.log")],
    "01": [("c", "machines.json"), ("c", "fit_tables.npz"), ("c", "*.parquet")],
    "02": [("c", "scalers.json"), ("c", "snapshots/*/")],
    "03": [("r", "forecast/summary/*.csv"), ("r", "forecast/forecast.log")],
    "04": [("r", "tune/selected.json"), ("r", "tune/pareto.csv"), ("r", "tune/tune.log")],
    "05": [("r", "sched/sched.log"), ("r", "sched/*/")],
    "06": [("r", "report/report.html"), ("r", "report/summary.md"), ("r", "report/tables/*.csv")],
}


def list_outputs(stage: str, cfg: dict[str, Any]) -> list[tuple[str, int]]:
    """File output (hoặc thư mục, có dấu `/` cuối) đã tồn tại của stage: `(tên, byte)`."""
    bases = {"r": Path(cfg["results_dir"]), "c": Path(cfg["cache_dir"])}
    out: list[tuple[str, int]] = []
    for key, pattern in _OUTPUTS.get(stage, []):
        base, prefix = bases[key], ("" if key == "r" else "cache/")
        want_dir = pattern.endswith("/")
        for p in sorted(base.glob(pattern.rstrip("/"))):
            rel = p.relative_to(base).as_posix()
            if want_dir and p.is_dir():
                size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
                out.append((f"{prefix}{rel}/", size))
            elif not want_dir and p.is_file():
                out.append((f"{prefix}{rel}", p.stat().st_size))
    return out


# ------------------------------------------------------------------------------ trang


def _nav(stage: str) -> str:
    ids = list(STAGE_TITLES)
    i = ids.index(stage)
    parts = ['<a href="index.html">Tổng quan</a>']
    if i > 0:
        parts.append(f'<a href="{ids[i - 1]}.html">‹ Stage {ids[i - 1]}</a>')
    if i < len(ids) - 1:
        parts.append(f'<a href="{ids[i + 1]}.html">Stage {ids[i + 1]} ›</a>')
    return "<nav>" + "".join(parts) + "</nav>"


def _progress_html(stage: str, cfg: dict[str, Any], status: StageStatus) -> str:
    try:
        done, total = stage_progress(stage, cfg)
    except Exception:  # noqa: BLE001 (tiến độ chỉ để xem, không được làm hỏng trang)
        logger.exception("Không tính được tiến độ stage %s", stage)
        done, total = 0, 0
    pct = 100.0 * done / total if total else (100.0 if status.state == "done" else 0.0)
    return (
        f'<div class="bar"><span style="width:{pct:.1f}%"></span></div>'
        f'<p class="note">{done}/{total} run xong ({pct:.0f}%) · đã chạy {_fmt_s(status.elapsed_s)}'
        f" · ETA còn lại {_fmt_s(status.eta_s)} · cập nhật {_esc(status.updated or '-')}</p>"
    )


def _outputs_html(stage: str, cfg: dict[str, Any]) -> str:
    try:
        rows = list_outputs(stage, cfg)
    except Exception:  # noqa: BLE001
        logger.exception("Không liệt kê được output stage %s", stage)
        rows = []
    if not rows:
        return NO_DATA
    body = "".join(f"<tr><td>{_esc(n)}</td><td>{b / 1024:.1f} KB</td></tr>" for n, b in rows)
    return f"<table><tr><th>File output</th><th>Dung lượng</th></tr>{body}</table>"


def render_page(stage: str, status: StageStatus, sections: list[str], cfg: dict[str, Any]) -> str:
    """Dựng HTML đầy đủ của trang stage; `<meta refresh>` chỉ có khi `status.state = running`."""
    refresh = (
        f'<meta http-equiv="refresh" content="{REFRESH_S}">' if status.state == "running" else ""
    )
    label = STATE_LABELS.get(status.state, status.state)
    state = status.state if status.state in STATE_LABELS else "pending"
    body = "".join(f'<div class="card">{s}</div>' for s in sections)
    return (
        '<!doctype html><html lang="vi"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"{refresh}<title>Stage {stage}: {_esc(STAGE_TITLES[stage])}</title>"
        f"<style>{_CSS}</style></head><body><main>{_nav(stage)}"
        f"<h1>Stage {stage}: {_esc(STAGE_TITLES[stage])} "
        f'<span class="badge {state}">{_esc(label)}</span></h1>'
        f'<div class="card">{_progress_html(stage, cfg, status)}</div>{body}'
        f'<div class="card"><h2>File output</h2>{_outputs_html(stage, cfg)}</div>'
        "</main></body></html>"
    )


def write_stage_page(stage: str, cfg: dict[str, Any], status: StageStatus) -> Path:
    """Ghi `pages/NN.html`; không bao giờ ném lỗi (lỗi được log và hiện ngay trong trang)."""
    path = pages_dir(cfg) / f"{stage}.html"
    try:
        from wa.report import stage_sections

        try:
            sections = stage_sections.sections_for(stage, cfg, status)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Không dựng được nội dung trang stage %s", stage)
            sections = [f'<p class="err">Không dựng được nội dung: {_esc(exc)}</p>']
        write_atomic(path, render_page(stage, status, sections, cfg))
    except Exception:  # noqa: BLE001
        logger.exception("Không ghi được trang stage %s", stage)
    return path


def write_index(cfg: dict[str, Any], statuses: dict[str, StageStatus]) -> Path:
    """Ghi `pages/index.html` liên kết cả 7 trang kèm trạng thái và tiến độ."""
    rows = []
    for stage, title in STAGE_TITLES.items():
        st = statuses.get(stage, StageStatus("pending"))
        try:
            done, total = stage_progress(stage, cfg)
        except Exception:  # noqa: BLE001
            done, total = 0, 0
        state = st.state if st.state in STATE_LABELS else "pending"
        rows.append(
            f'<tr><td><a href="{stage}.html">Stage {stage}</a></td><td>{_esc(title)}</td>'
            f'<td><span class="badge {state}">'
            f"{_esc(STATE_LABELS.get(st.state, st.state))}</span></td>"
            f"<td>{done}/{total}</td></tr>"
        )
    running = any(s.state == "running" for s in statuses.values())
    refresh = f'<meta http-equiv="refresh" content="{REFRESH_S}">' if running else ""
    text = (
        '<!doctype html><html lang="vi"><head><meta charset="utf-8">'
        f"{refresh}<title>Tiến độ pipeline</title><style>{_CSS}</style></head><body><main>"
        f"<h1>Tiến độ pipeline (budget {_esc(_budget_of(cfg))})</h1>"
        '<div class="card"><table><tr><th>Stage</th><th>Nội dung</th><th>Trạng thái</th>'
        f"<th>Run</th></tr>{''.join(rows)}</table></div></main></body></html>"
    )
    path = pages_dir(cfg) / "index.html"
    write_atomic(path, text)
    return path
