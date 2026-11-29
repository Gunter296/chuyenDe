"""Test report HTML stage 06 (Spec §7.1)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wa.report.build_html import SECTION_TITLES, build_report
from wa.runner import DONE_NAME

HS = [1, 3, 6]
MODELS = ["naive", "rnn_paper", "gru_multi", "gnn_gru", "gnn_gru_level"]
SERIES_KEYS = [
    "overload_80", "overload_90", "overload_mem95", "util_cpu", "util_mem", "imbalance",
    "frag_rate", "frag_amount", "sla_num", "sla_den", "rej_num", "rej_den", "wait_num",
    "wait_den",
]  # fmt: skip
N_BINS = 40


def _forecast_summary(root: Path) -> None:
    d = root / "forecast" / "summary"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i, m in enumerate(MODELS):
        for seed in (0, 1, "mean"):
            for j, hb in enumerate(HS):
                for c in range(2):
                    rows.append(
                        {"model": m, "seed": seed, "h": j, "c": c, "horizon_bins": hb,
                         "mae": 5 - 0.3 * i + 0.1 * j + rng.random() * 0.1,
                         "rmse": 6 - 0.3 * i + 0.1 * j, "n": 100}
                    )  # fmt: skip
    pd.DataFrame(rows).to_csv(d / "pooled.csv", index=False)
    pooled = pd.DataFrame(rows)
    pooled["mase"] = pooled["mae"] / 5
    pooled[["model", "seed", "h", "c", "horizon_bins", "mase"]].to_csv(d / "mase.csv", index=False)
    pooled.rename(columns={"mae": "mae_new"})[
        ["model", "seed", "h", "c", "horizon_bins", "mae_new", "n"]
    ].to_csv(d / "mae_new.csv", index=False)
    ov = pooled[pooled["c"] == 0].assign(theta=80.0, f1=0.5, average_precision=0.6)
    ov[["model", "seed", "theta", "h", "horizon_bins", "f1", "average_precision"]].to_csv(
        d / "overload.csv", index=False
    )
    m200 = pooled[pooled["model"].isin(["naive", "gnn_gru"])].assign(
        method=lambda x: x["model"] + "_avg200"
    )
    m200[["method", "seed", "h", "c", "horizon_bins", "mae", "rmse", "n"]].to_csv(
        d / "mean200.csv", index=False
    )
    tests = []
    for fam, a, b in (("F-A", "gnn_gru", "rnn_paper"), ("F-B", "gnn_gru", "gnn_gru_level")):
        for j, hb in enumerate(HS):
            for c in range(2):
                tests.append(
                    {"family": fam, "a": a, "b": b, "h": j, "horizon_bins": hb, "c": c,
                     "seeds": "0,1", "n_machines": 200, "mae_a": 4.0, "mae_b": 5.0,
                     "wilcoxon_p": 0.001, "hl_low": -1.2, "hl_high": -0.8, "dm_p": 0.001,
                     "holm_wilcoxon": 0.01, "holm_dm": 0.01,
                     "conclusion": "A tốt hơn B" if j == 0 else "không đủ bằng chứng A tốt hơn B"}
                )  # fmt: skip
    pd.DataFrame(tests).to_csv(d / "tests.csv", index=False)
    pd.DataFrame(
        [
            {"model": m, "seed": 0, "p50_ms": 1.0 + i, "p99_ms": 2.0 + i}
            for i, m in enumerate(MODELS)
        ]
    ).to_csv(d / "latency.csv", index=False)


def _sched_run(root: Path, exp: str, policy: str, source: str | None, n: int, theta: float,
               kappa: float | None, seed: int, level: float) -> None:  # fmt: skip
    label = policy + (f"_{source}" if source else "")
    cond = f"N{n}_th{theta:g}" + (f"_k{kappa:g}" if kappa is not None else "")
    d = root / "sched" / exp / label / cond / f"seed{seed}"
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed + n)
    series = {k: rng.random(N_BINS) * 0.1 + level for k in SERIES_KEYS}
    for k in ("sla_den", "rej_den", "wait_den"):
        series[k] = np.ones(N_BINS) * 5
    series["util_cpu"] = rng.random(N_BINS) * 5 + 50
    np.savez(d / "series.npz", **series)
    metrics = {k: float(v.mean()) for k, v in series.items() if not k.endswith(("_num", "_den"))}
    metrics.update(sla_time=level, rejection=level / 2, mean_wait=0.5, latency_p50_us=10.0 + n,
                   latency_p99_us=30.0 + n, n_placed=10, n_rejected=1, n_queued_end=0)  # fmt: skip
    metrics["spec"] = {"exp": exp, "policy": policy, "source": source, "N": n, "theta": theta,
                       "kappa": kappa, "seed": seed, "w": None, "tau": None}  # fmt: skip
    (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (d / DONE_NAME).write_text("ok")


def _sched(root: Path) -> None:
    pols = [("ll", None, 0.5), ("random", None, 0.6), ("moms", "gnn_gru", 0.1)]
    for seed in (0, 1):
        for p, s, lv in pols:
            _sched_run(root, "main", p, s, 40, 80.0, None, seed, lv)
            _sched_run(root, "robust", p, s, 20, 80.0, None, seed, lv)
            _sched_run(root, "robust", p, s, 40, 70.0, None, seed, lv)
        _sched_run(root, "noise", "moms", "gnn_gru", 40, 80.0, 1.0, seed, 0.2)
        _sched_run(root, "ablation", "moms_gauss", "gnn_gru", 40, 80.0, None, seed, 0.3)
    for n in (20, 40):
        for p, s, lv in pols:
            _sched_run(root, "scal", p, s, n, 80.0, None, 0, lv)
    tune = root / "tune"
    tune.mkdir()
    sel = {"gnn_gru": {"w": [0.5, 0.25, 0.25], "tau": 0.5, "overload_80": 0.1,
                       "util_cpu": 50.0, "rejection": 0.0, "constraint_met": True}}  # fmt: skip
    (tune / "selected.json").write_text(json.dumps(sel), encoding="utf-8")
    pd.DataFrame(
        {"source": "gnn_gru", "w1": [1.0, 0.5], "w2": [0.0, 0.25], "w3": [0.0, 0.25],
         "tau": 0.5, "overload_80": [0.2, 0.1], "rejection": 0.0, "util_cpu": [50.0, 52.0],
         "pareto": [False, True]}
    ).to_csv(tune / "pareto.csv", index=False)  # fmt: skip


@pytest.fixture
def report(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "results"
    _forecast_summary(root)
    _sched(root)
    base = tmp_path / "pattern_summary.csv"
    pd.DataFrame(
        {"var": ["cpu", "cpu"], "model": ["Naive", "RNN"], "MAE": [0.07, 0.19],
         "MAE_std": [0.0, 0.01], "RMSE": [0.09, 0.25], "RMSE_std": [0.0, 0.01],
         "paper_MAE": [np.nan, 0.285], "paper_RMSE": [np.nan, 0.35]}
    ).to_csv(base, index=False)  # fmt: skip
    out = tmp_path / "out"
    html = build_report(root, base, out, n_boot=200)
    return html, out


def test_report_self_contained(report: tuple[Path, Path]) -> None:
    text = report[0].read_text(encoding="utf-8")
    assert 'src="http' not in text and "<link href=" not in text
    assert "<svg" in text and "<script>" in text


def test_report_sections(report: tuple[Path, Path]) -> None:
    text = report[0].read_text(encoding="utf-8")
    assert len(SECTION_TITLES) == 9
    for i, title in enumerate(SECTION_TITLES, 1):
        assert f"{i}. {title}" in text


def test_every_table_has_caption(report: tuple[Path, Path]) -> None:
    text = report[0].read_text(encoding="utf-8")
    n_tables = len(re.findall(r"<table", text))
    assert n_tables >= 8
    assert len(re.findall(r'<p class="what">[^<]+</p>\s*<table', text)) == n_tables


def test_report_from_fixture_results(report: tuple[Path, Path]) -> None:
    html, out = report
    text = html.read_text(encoding="utf-8")
    assert "✓" in text and "<b>" in text
    assert (out / "summary.md").is_file()
    csvs = list((out / "tables").glob("*.csv"))
    assert len(csvs) >= 8
    stems = {p.stem for p in csvs}
    assert {"sched_main", "sched_sensitivity", "sched_minmax"} <= stems
    sens = pd.read_csv(out / "tables" / "sched_sensitivity.csv")
    assert {"ci_b6", "ci_b12", "ci_b36"} <= set(sens.columns)


def test_missing_baseline_raises(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _forecast_summary(root)
    with pytest.raises(FileNotFoundError):
        build_report(root, tmp_path / "nope.csv", tmp_path / "out", n_boot=50)


class _Store:
    n_bins = 2304
    machines = ["m0", "m1", "m2", "m3"]

    def __init__(self) -> None:
        rng = np.random.default_rng(1)
        self.y_raw = rng.random((4, 2304, 2)) * 100
        self.mask = np.ones((4, 2304))
        self.mask[1, 1900:1910] = 0  # khoảng trống


def test_example_series_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: tuple[Path, Path]
) -> None:
    import wa.report.build_html as bh

    root = report[1].parent / "results"
    run = root / "forecast" / "gnn_gru" / "seed0"
    run.mkdir(parents=True)
    origins = np.arange(1843, 2303)
    rng = np.random.default_rng(2)
    np.savez(run / "predictions.npz", origins=origins,
             y_hat=rng.random((len(origins), 4, 3, 2)) * 100)  # fmt: skip
    (run / DONE_NAME).write_text("ok")
    monkeypatch.setattr(bh, "get_store", lambda _p: _Store())
    html = build_report(root, report[1].parent / "pattern_summary.csv", tmp_path / "o2",
                        n_boot=50, cache_dir=tmp_path)  # fmt: skip
    text = html.read_text(encoding="utf-8")
    assert "Chuỗi CPU thật và dự báo" in text and "Chưa vẽ chuỗi ví dụ" not in text
    assert "Chưa vẽ chuỗi ví dụ" in report[0].read_text(encoding="utf-8")
