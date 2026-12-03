from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_policies import make_fit_tables

from wa.config import load_config
from wa.runner import DONE_NAME
from wa.sched.provider import SOURCES
from wa.sim import experiments as ex
from wa.sim.experiments import (
    Env,
    RunSpec,
    select_weights,
    simplex_grid,
    subcluster,
    tune_matrix,
)
from wa.sim.stream import STREAM_COLS


def test_simplex_grid() -> None:
    g = simplex_grid(0.25)
    assert len(g) == 15
    assert all(abs(sum(w) - 1.0) < 1e-12 for w in g)
    assert len(set(g)) == 15


def _tune_df(rows: list[tuple]) -> pd.DataFrame:
    cols = ["policy", "source", "w1", "w2", "w3", "tau", "seed", "overload_80", "rejection"]
    df = pd.DataFrame(rows, columns=cols)
    df["util_cpu"] = 50.0
    return df


def test_select_weights_constraint() -> None:
    rows = []
    for seed in (0, 1):
        rows.append(("ll", None, np.nan, np.nan, np.nan, np.nan, seed, 0.2, 0.0))
        # Tổ hợp A: overload thấp nhất nhưng reject 5% > max(0, 1%) -> bị loại.
        rows.append(("moms", "gnn_gru", 1.0, 0.0, 0.0, 0.5, seed, 0.01, 0.05))
        rows.append(("moms", "gnn_gru", 0.5, 0.5, 0.0, 0.5, seed, 0.05, 0.005))
        rows.append(("moms", "gnn_gru", 0.0, 0.5, 0.5, 0.5, seed, 0.08, 0.0))
    sel = select_weights(_tune_df(rows), "B")
    assert sel["gnn_gru"]["w"] == [0.5, 0.5, 0.0]
    assert sel["gnn_gru"]["constraint_met"] is True
    # Ablation OR+Imb: chỉ xét w3 = 0.
    assert sel["gnn_gru_or_imb"]["w"] == [0.5, 0.5, 0.0]


def test_select_weights_tie_and_budget_a() -> None:
    rows = [("ll", None, np.nan, np.nan, np.nan, np.nan, 0, 0.2, 0.0)]
    rows.append(("moms", "gnn_gru", 1.0, 0.0, 0.0, 0.3, 0, 0.05, 0.0))
    rows.append(("moms", "gnn_gru", 0.0, 1.0, 0.0, 0.3, 0, 0.05, 0.0))
    df = _tune_df(rows)
    df.loc[2, "util_cpu"] = 60.0  # hoà overload -> util cao hơn thắng
    sel = select_weights(df, "A")
    assert sel["gnn_gru"]["w"] == [0.0, 1.0, 0.0]
    for s in SOURCES:  # budget A: mọi source dùng kết quả của gnn_gru
        assert sel[s]["w"] == sel["gnn_gru"]["w"]


def test_matrix_counts_B() -> None:  # noqa: N802 - tên theo plan
    cfg = load_config()
    tm = tune_matrix("B", cfg)
    assert sum(s.policy == "moms" for s in tm) == 450
    assert sum(s.policy == "ll" for s in tm) == 2 and all(s.split == "cal" for s in tm)
    assert {s.seed for s in tm} == {0, 1} and {s.N for s in tm} == {40}
    sel = {s: {"w": [0.25, 0.5, 0.25], "tau": 0.5} for s in SOURCES}
    sel["gnn_gru_or_imb"] = {"w": [0.5, 0.5, 0.0], "tau": 0.5}
    sm = ex.sched_matrix("B", cfg, sel)
    by = pd.Series([s.exp for s in sm]).value_counts().to_dict()
    # Quyết định người dùng 2026-11-29: 10 policy, spec ghi nhầm 11.
    assert by["main"] == 100
    assert by["robust"] == 120
    assert by["noise"] == 9 and by["ablation"] == 12
    assert by["scal"] == 10 * 4
    assert len({ex.run_dir(s, cfg) for s in tm + sm}) == len(tm) + len(sm)


def test_subcluster_deterministic() -> None:
    pool = np.arange(200)
    a, b = subcluster(3, pool, 40), subcluster(3, pool, 40)
    np.testing.assert_array_equal(a, b)
    assert len(set(a.tolist())) == 40
    assert not np.array_equal(a, subcluster(4, pool, 40))
    np.testing.assert_array_equal(a, np.random.default_rng(3).choice(pool, 40, replace=False))


def test_resume_skips_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config()
    cfg["results_dir"] = tmp_path
    spec = RunSpec("tune", "ll", None, None, None, "joint", 40, 80.0, None, 0, "cal")
    d = ex.run_dir(spec, cfg)
    d.mkdir(parents=True)
    (d / DONE_NAME).write_text("ok")
    (d / ex.SPEC_META).write_text(json.dumps({"hash": ex.spec_hash(spec)}))  # run của đúng spec
    calls: list[int] = []
    monkeypatch.setattr(ex, "_execute", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(ex, "load_env", lambda cfg: None)
    monkeypatch.setattr(ex, "_stream_for", lambda cfg, split: None)
    ex.run_spec(spec, cfg)
    assert not calls
    # Run dở (không có DONE) bị xoá rồi chạy lại.
    (d / DONE_NAME).unlink()
    (d / "junk.txt").write_text("x")
    ex.run_spec(spec, cfg)
    assert calls == [1] and not (d / "junk.txt").exists()


def test_sched_rerun_when_selected_weights_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # H1 scenario 3: run sched đã DONE với (w, τ) cũ không được dùng lại khi selected.json đổi.
    cfg = load_config()
    cfg["results_dir"] = tmp_path
    old = RunSpec(
        "main", "moms", "gnn_gru", (0.5, 0.3, 0.2), 0.5, "joint", 40, 80.0, None, 0, "test"
    )
    new = RunSpec(
        "main", "moms", "gnn_gru", (0.25, 0.5, 0.25), 0.7, "joint", 40, 80.0, None, 0, "test"
    )
    assert ex.run_dir(old, cfg) == ex.run_dir(new, cfg)  # cùng thư mục: path không mã hoá w/τ
    calls: list[RunSpec] = []

    def fake_execute(spec, cfg, out, env, stream) -> None:
        calls.append(spec)
        (out / "metrics.json").write_text(json.dumps({"spec": ex.asdict(spec)}), encoding="utf-8")

    monkeypatch.setattr(ex, "_execute", fake_execute)
    monkeypatch.setattr(ex, "load_env", lambda cfg: None)
    monkeypatch.setattr(ex, "_stream_for", lambda cfg, split: None)
    ex.run_spec(old, cfg)
    ex.run_spec(old, cfg)
    assert calls == [old]  # cùng spec: resume bỏ qua
    ex.run_spec(new, cfg)
    assert calls == [old, new]  # (w, τ) đổi: chạy lại, không dùng kết quả cũ
    m = json.loads((ex.run_dir(new, cfg) / "metrics.json").read_text(encoding="utf-8"))
    assert tuple(m["spec"]["w"]) == new.w
    assert ex.run_is_current(new, cfg) and not ex.run_is_current(old, cfg)


def test_run_is_current_legacy_dir_uses_metrics_spec(tmp_path: Path) -> None:
    # Run cũ (trước khi có spec.json) vẫn được nhận nếu metrics.json khớp spec.
    cfg = load_config()
    cfg["results_dir"] = tmp_path
    spec = RunSpec("main", "ll", None, None, None, "joint", 40, 80.0, None, 0, "test")
    d = ex.run_dir(spec, cfg)
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"spec": ex.asdict(spec)}), encoding="utf-8")
    assert not ex.run_is_current(spec, cfg)  # chưa có DONE
    (d / DONE_NAME).write_text("ok")
    assert ex.run_is_current(spec, cfg)
    other = RunSpec("main", "ll", None, None, None, "joint", 40, 80.0, None, 0, "test")
    assert ex.run_is_current(other, cfg)


N_BINS = 200
N_M = 6


def _env(tmp_path: Path) -> tuple[Env, dict]:
    cfg = load_config()
    cfg["n_bins"] = N_BINS
    cfg["results_dir"] = tmp_path
    rng = np.random.default_rng(0)
    y_raw = rng.uniform(10, 60, (N_M, N_BINS, 2))
    env = Env(
        y_raw=y_raw,
        mask=np.ones((N_M, N_BINS), dtype=np.int8),
        machines=[f"m_{i}" for i in range(N_M)],
        assign=pd.DataFrame(columns=["machine_id", "k_from", "k_to", "mem_size"]),
        fit_tables=make_fit_tables(tmp_path),
    )
    return env, cfg


def _stream() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    start = np.sort(rng.integers(157 * 300, N_BINS * 300 - 10, 40))
    return pd.DataFrame(
        {
            "start": start,
            "end": start + rng.integers(0, 1500, 40),
            "censored": False,
            "task_type": 1,
            "r_cpu": 1.0,
            "r_mem": 1.0,
            "cpu_avg": 96.0,
            "mem_avg": 1.0,
        }
    )[STREAM_COLS]


@pytest.mark.parametrize(
    ("policy", "or_mode"),
    [("ll", "joint"), ("moms", "joint"), ("full_oracle", "joint"), ("moms_gauss", "gauss")],
)
def test_execute_outputs(tmp_path: Path, policy: str, or_mode: str) -> None:
    env, cfg = _env(tmp_path)
    src = None if policy == "ll" else "perfect_b"
    w = None if policy == "ll" else (0.5, 0.5, 0.0)
    tau = None if policy == "ll" else 0.5
    spec = RunSpec("main", policy, src, w, tau, or_mode, 3, 80.0, None, 0, "test")
    d = tmp_path / "run"
    d.mkdir()
    ex._execute(spec, cfg, d, env, _stream())
    m = json.loads((d / "metrics.json").read_text())
    assert "overload_80" in m and "latency_p50_us" in m
    assert (d / "series.npz").is_file()
    assert (d / "decisions.parquet").is_file() == (policy != "ll")


def test_execute_noise(tmp_path: Path) -> None:
    env, cfg = _env(tmp_path)
    hs = np.asarray(cfg["horizons"])
    origins = np.arange(139, N_BINS - 1, dtype=np.int32)
    rng = np.random.default_rng(2)
    y_hat = rng.uniform(10, 60, (len(origins), N_M, len(hs), 2)).astype(np.float32)
    d_pred = tmp_path / "forecast" / "gnn_gru" / "seed0"
    d_pred.mkdir(parents=True)
    np.savez(
        d_pred / "predictions.npz",
        y_hat=y_hat,
        origins=origins,
        machines=np.array(env.machines),
        horizons=hs.astype(np.int32),
    )
    spec = RunSpec(
        "noise", "moms", "gnn_gru", (0.5, 0.5, 0.0), 0.7, "joint", 3, 80.0, 1.0, 0, "test"
    )
    d = tmp_path / "run"
    d.mkdir()
    ex._execute(spec, cfg, d, env, _stream())
    assert (d / "metrics.json").is_file()


def test_run_specs_fail_fast_logs_spec(tmp_path: Path) -> None:
    # M3: lỗi của worker được ghi (spec + traceback) vào progress.log rồi ném lại.
    cfg = load_config()
    cfg["results_dir"] = tmp_path
    cfg["cache_dir"] = tmp_path / "no_cache"  # thiếu cache -> worker ném FileNotFoundError
    specs = [
        RunSpec("tune", "ll", None, None, None, "joint", 5, 80.0, None, s, "cal") for s in range(4)
    ]
    with pytest.raises(FileNotFoundError):
        ex.run_specs(specs, cfg, "tune")
    log = (tmp_path / "progress.log").read_text(encoding="utf-8")
    assert "FAILED" in log and "RunSpec(" in log and "Traceback" in log


def test_matrix_rejects_n_above_pool() -> None:
    # M2 (guard): smoke có pool 10 máy; N_robust = [20, 80] vượt pool -> ValueError nêu experiment.
    cfg = load_config()
    sel = {s: {"w": [0.25, 0.5, 0.25], "tau": 0.5} for s in SOURCES}
    sel["gnn_gru_or_imb"] = {"w": [0.5, 0.5, 0.0], "tau": 0.5}
    with pytest.raises(ValueError, match="robust"):
        ex.sched_matrix("smoke", cfg, sel)
    cfg["budget"]["smoke"]["N"] = 50
    with pytest.raises(ValueError, match="tune"):
        tune_matrix("smoke", cfg)


# ---------------------------------------------- dừng sạch ở ranh giới spec (Spec §5.1)


def _fake_pool_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ran: list[int], after=None):
    """Chạy `run_specs` đồng bộ trong tiến trình hiện tại: thay pool và `run_spec` bằng bản giả."""
    import concurrent.futures as cf

    cfg = load_config()
    cfg["results_dir"] = tmp_path
    cfg["sim"]["max_workers"] = 1
    monkeypatch.setattr(ex.cf, "ProcessPoolExecutor", cf.ThreadPoolExecutor)

    def fake_run_spec(spec, cfg_):
        d = ex.run_dir(spec, cfg_)
        d.mkdir(parents=True, exist_ok=True)
        (d / DONE_NAME).write_text("ok")
        (d / ex.SPEC_META).write_text(json.dumps({"hash": ex.spec_hash(spec)}))
        ran.append(spec.seed)
        if after is not None:
            after(spec)

    monkeypatch.setattr(ex, "run_spec", fake_run_spec)
    specs = [
        RunSpec("tune", "ll", None, None, None, "joint", 5, 80.0, None, s, "cal") for s in range(4)
    ]
    return cfg, specs


def test_run_specs_stops_submitting_after_max_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wa.stop import StopCondition

    ran: list[int] = []
    cfg, specs = _fake_pool_env(tmp_path, monkeypatch, ran)
    done, stopped = ex.run_specs_ex(specs, cfg, "tune", StopCondition(max_runs=2))
    assert (done, stopped) == (2, True) and ran == [0, 1]
    assert [ex.run_is_current(s, cfg) for s in specs] == [True, True, False, False]


def test_run_specs_without_stop_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[int] = []
    cfg, specs = _fake_pool_env(tmp_path, monkeypatch, ran)
    assert ex.run_specs_ex(specs, cfg, "tune") == (4, False)
    assert ex.run_specs(specs, cfg, "tune") == 0  # đã xong hết: không chạy thêm
    assert ran == [0, 1, 2, 3]


def test_run_specs_stop_file_stops_between_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wa.stop import StopCondition

    stop_file = tmp_path / "STOP"
    ran: list[int] = []
    cfg, specs = _fake_pool_env(
        tmp_path, monkeypatch, ran, after=lambda s: stop_file.write_text("")
    )
    done, stopped = ex.run_specs_ex(specs, cfg, "tune", StopCondition(stop_file=stop_file))
    assert stopped and done == 1 and ran == [0]


def test_run_specs_zero_runs_when_stop_already_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wa.stop import StopCondition

    ran: list[int] = []
    cfg, specs = _fake_pool_env(tmp_path, monkeypatch, ran)
    assert ex.run_specs_ex(specs, cfg, "tune", StopCondition(max_runs=0)) == (0, True)
    assert ran == []


def _script(name: str, tmp_path: Path, *args: str):
    import os
    import subprocess
    import sys

    env = {
        **os.environ,
        "WA_CACHE_DIR": str(tmp_path / "cache"),
        "WA_RESULTS_DIR": str(tmp_path / "results"),
        "PYTHONUTF8": "1",
    }
    script = Path(__file__).resolve().parents[1] / "scripts" / name
    return subprocess.run(
        [sys.executable, str(script), "--budget", "smoke", *args],
        env=env, capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip


def test_tune_script_exit_75_skips_select_weights(tmp_path: Path) -> None:
    proc = _script("04_tune_moms.py", tmp_path, "--max-runs", "0")
    assert proc.returncode == 75, proc.stdout[-1500:] + proc.stderr[-1500:]
    assert not list((tmp_path / "results").rglob("selected.json"))
    assert "dừng chủ động" in (tmp_path / "results" / "smoke" / "progress.log").read_text(
        encoding="utf-8"
    )


def test_sched_script_exit_75_when_stopped(tmp_path: Path) -> None:
    sel = tmp_path / "results" / "smoke" / "tune" / "selected.json"
    sel.parent.mkdir(parents=True)
    full = {s: {"w": [0.25, 0.5, 0.25], "tau": 0.5} for s in SOURCES}
    full["gnn_gru_or_imb"] = {"w": [0.5, 0.5, 0.0], "tau": 0.5}
    sel.write_text(json.dumps(full), encoding="utf-8")
    proc = _script("05_run_sched.py", tmp_path, "--max-runs", "0")
    assert proc.returncode == 75, proc.stdout[-1500:] + proc.stderr[-1500:]
