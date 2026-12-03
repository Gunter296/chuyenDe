"""Trang HTML theo dõi từng stage (Spec §5.3): khung, SVG, tiến độ, ghi nguyên tử."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from wa.config import apply_budget_scope, load_config, stage_dir
from wa.report import stage_pages as sp
from wa.runner import mark_stage_done

STAGES = ["00", "01", "02", "03", "04", "05", "06"]


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    monkeypatch.setenv("WA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("WA_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("WA_DATA_DIR", str(tmp_path / "data"))
    c = load_config()
    apply_budget_scope(c, "smoke")
    return c


def test_refresh_tag_only_when_running(cfg: dict) -> None:
    running = sp.render_page("03", sp.StageStatus("running"), ["<p>x</p>"], cfg)
    done = sp.render_page("03", sp.StageStatus("done"), ["<p>x</p>"], cfg)
    assert 'http-equiv="refresh" content="15"' in running
    assert "refresh" not in done


def test_empty_series_shows_no_data() -> None:
    for html in (
        sp.svg_bars([], title="t"),
        sp.svg_lines({}, title="t"),
        sp.svg_scatter([], title="t", x_label="x", y_label="y"),
    ):
        assert "chưa có dữ liệu" in html.lower() and "<svg" not in html


def test_bar_tooltips_contain_values() -> None:
    html = sp.svg_bars([("gnn_gru", 4.11, 0.04), ("naive", 4.33, None)], title="MAE")
    assert "<svg" in html and "gnn_gru" in html and "4.11" in html and "0.04" in html
    assert html.count("<title>") >= 2


def test_lines_ignore_nan_and_single_point() -> None:
    html = sp.svg_lines({"a": [1.0, float("nan"), 0.5], "b": [2.0]}, title="loss")
    assert "<svg" in html and "nan" not in html.lower()


def test_scatter_marks_highlight() -> None:
    html = sp.svg_scatter(
        [(1.0, 2.0, "A", True), (2.0, 3.0, "B", False)], title="p", x_label="x", y_label="y"
    )
    assert html.count("<circle") == 2 and "hl" in html


def test_write_atomic_replaces_existing(tmp_path: Path) -> None:
    f = tmp_path / "a" / "p.html"
    sp.write_atomic(f, "một")
    sp.write_atomic(f, "hai")
    assert f.read_text(encoding="utf-8") == "hai"
    assert not list(f.parent.glob("*.tmp"))


@pytest.mark.parametrize("stage", STAGES)
def test_page_for_pending_stage_has_no_error(cfg: dict, stage: str) -> None:
    path = sp.write_stage_page(stage, cfg, sp.StageStatus("pending"))
    text = path.read_text(encoding="utf-8")
    assert path == Path(cfg["results_dir"]) / "pages" / f"{stage}.html"
    assert "Traceback" not in text and "chưa chạy" in text.lower()


def test_write_stage_page_swallows_errors(cfg: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from wa.report import stage_sections

    def boom(*a, **k):
        raise RuntimeError("hỏng")

    monkeypatch.setattr(stage_sections, "sections_for", boom)
    path = sp.write_stage_page("03", cfg, sp.StageStatus("running"))
    assert path.is_file() and "hỏng" in path.read_text(encoding="utf-8")


def test_index_links_all_seven_pages(cfg: dict) -> None:
    path = sp.write_index(cfg, {"03": sp.StageStatus("running")})
    text = path.read_text(encoding="utf-8")
    assert path.name == "index.html"
    for st in STAGES:
        assert f'href="{st}.html"' in text


def test_stage_progress_counts_done_markers(cfg: dict) -> None:
    from wa.sim.experiments import run_dir, tune_matrix

    specs = tune_matrix("smoke", cfg)
    for s in specs[:2]:
        d = run_dir(s, cfg)
        d.mkdir(parents=True)
        (d / "DONE").write_text("ok", encoding="utf-8")
    assert sp.stage_progress("04", cfg) == (2, len(specs))


def test_stage_progress_stage05_without_selected_is_zero(cfg: dict) -> None:
    assert sp.stage_progress("05", cfg) == (0, 0)


def test_stage_progress_single_run_stage_follows_marker(cfg: dict) -> None:
    assert sp.stage_progress("06", cfg) == (0, 1)
    mark_stage_done(stage_dir(cfg, "06"))
    assert sp.stage_progress("06", cfg) == (1, 1)


def test_list_outputs_reports_existing_files(cfg: dict) -> None:
    out = Path(cfg["results_dir"]) / "benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("{}", encoding="utf-8")
    assert ("benchmark.json", 2) in sp.list_outputs("00", cfg)
    assert sp.list_outputs("06", cfg) == []


# ---------------------------------------------------------------- nội dung stage 03 (Spec §5.4-5.5)


def _pooled(rows: list[tuple[str, object, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"model": m, "seed": s, "h": 0, "c": 0, "mae": v, "rmse": v * 1.3, "n": 100.0,
             "horizon_bins": 1}
            for m, s, v in rows
        ]
    )  # fmt: skip


def test_seed_evidence_matches_hand_computed() -> None:
    from wa.report.stage_sections import seed_evidence

    df = _pooled(
        [("rnn_paper", 0, 4.0), ("rnn_paper", 1, 4.2), ("rnn_paper", 2, 4.4),
         ("gnn_gru", 0, 3.9), ("gnn_gru", 1, 4.3), ("gnn_gru", 2, 4.1)]
    )  # fmt: skip
    ev = seed_evidence(df).set_index("model")
    row = ev.loc["gnn_gru"]
    assert row["wins_vs_ref"] == 2 and row["n_pairs"] == 3 and row["n_seeds"] == 3
    assert row["gap"] == pytest.approx(-0.1) and row["ratio"] == pytest.approx(0.5)
    assert bool(row["one_seed_unreliable"]) is True
    assert row["mean"] == pytest.approx(4.1) and row["std"] == pytest.approx(0.2)
    assert not bool(ev.loc["rnn_paper"]["one_seed_unreliable"])


def test_seed_evidence_big_gap_is_reliable() -> None:
    from wa.report.stage_sections import seed_evidence

    df = _pooled(
        [("rnn_paper", 0, 4.0), ("rnn_paper", 1, 4.1), ("rnn_paper", 2, 4.2),
         ("gru_multi", 0, 3.0), ("gru_multi", 1, 3.1), ("gru_multi", 2, 3.2)]
    )  # fmt: skip
    row = seed_evidence(df).set_index("model").loc["gru_multi"]
    assert row["wins_vs_ref"] == 3 and row["ratio"] == pytest.approx(10.0)
    assert bool(row["one_seed_unreliable"]) is False


def test_seed_evidence_ignores_mean_rows() -> None:
    from wa.report.stage_sections import seed_evidence

    df = _pooled(
        [("rnn_paper", 0, 4.0), ("rnn_paper", 1, 4.2), ("rnn_paper", "mean", 99.0),
         ("gnn_gru", 0, 3.9), ("gnn_gru", 1, 4.1), ("gnn_gru", "mean", 99.0)]
    )  # fmt: skip
    row = seed_evidence(df).set_index("model").loc["gnn_gru"]
    assert row["n_seeds"] == 2 and row["mean"] == pytest.approx(4.0)


def test_seed_evidence_single_seed_ref_gives_nan_ratio() -> None:
    import math

    from wa.report.stage_sections import seed_evidence

    df = _pooled([("rnn_paper", 0, 4.0), ("gnn_gru", 0, 3.9), ("gnn_gru", 1, 4.1)])
    row = seed_evidence(df).set_index("model").loc["gnn_gru"]
    assert math.isnan(row["ratio"]) and bool(row["one_seed_unreliable"]) is True


def test_model_ranks_orders_by_mean_mae() -> None:
    from wa.report.stage_sections import model_ranks

    df = _pooled([("a", 0, 3.0), ("a", 1, 3.2), ("b", 0, 2.0), ("b", 1, 2.1), ("c", 0, 5.0)])
    r = model_ranks(df).set_index("model")
    assert r.loc["b", "rank"] == 1 and r.loc["a", "rank"] == 2 and r.loc["c", "rank"] == 3


def test_paper_html_shows_both_scales_and_ranking() -> None:
    from wa.report.stage_sections import paper_html

    df = pd.DataFrame(
        {"var": ["cpu", "cpu"], "model": ["RNN", "LSTM"], "MAE": [0.07, 0.08], "MAE_std": [0, 0],
         "RMSE": [0.09, 0.10], "RMSE_std": [0, 0], "paper_MAE": [0.19, 0.21],
         "paper_RMSE": [0.25, 0.27]}
    )  # fmt: skip
    text = paper_html(df)
    assert "0.19" in text and "0.07" in text and "thứ hạng" in text.lower()
    assert "Min-Max" in text


def test_stage03_sections_without_data(cfg: dict) -> None:
    from wa.report.stage_sections import sections_for

    text = "".join(sections_for("03", cfg, sp.StageStatus("pending")))
    assert "chưa có dữ liệu" in text.lower()


def test_stage03_sections_on_real_b_summary() -> None:
    from wa.config import WA_ROOT
    from wa.report.stage_sections import sections_for

    if not (WA_ROOT / "results" / "B" / "forecast" / "summary" / "pooled.csv").is_file():
        pytest.skip("Chưa có kết quả B (chỉ đọc)")
    c = load_config()
    apply_budget_scope(c, "B")
    text = "".join(sections_for("03", c, sp.StageStatus("done")))
    assert "rnn_paper" in text and "gnn_gru" in text and "seed" in text.lower()
    assert "<svg" in text
