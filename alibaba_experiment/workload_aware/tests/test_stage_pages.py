"""Trang HTML theo dõi từng stage (Spec §5.3): khung, SVG, tiến độ, ghi nguyên tử."""

from __future__ import annotations

from pathlib import Path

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
