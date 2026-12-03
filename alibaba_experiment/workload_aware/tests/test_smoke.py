"""Smoke run end-to-end trên dữ liệu tổng hợp (Spec §12.3) và scope cache/kết quả theo budget."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wa.config import (
    WA_ROOT,
    apply_budget_scope,
    load_config,
    scope_cache_to_budget,
    split_bounds,
    stage_dir,
)

N_MACHINES = 12  # nhiều hơn budget.smoke.n_machines (10) để bước chọn machine có việc làm
N_BINS = 288  # 1 ngày
BIN_S = 300
DAY_S = N_BINS * BIN_S
N_INST = 2500
N_JOBS = 120
STAGES = ["00", "01", "02", "03", "04", "05", "06"]


def _write_data(data: Path) -> None:
    """Ghi 6 CSV tổng hợp đúng schema vào `data` (12 machine, 1 ngày, 2500 instance)."""
    data.mkdir(parents=True)
    rng = np.random.default_rng(0)
    machines = [f"m_{i:03d}" for i in range(N_MACHINES)]
    ks = np.arange(N_BINS)

    rows = []
    for m in machines:
        cpu = np.clip(
            35 + 20 * np.sin(ks / 20 + rng.uniform(0, 6)) + rng.normal(0, 4, N_BINS), 1, 99
        )
        mem = np.clip(45 + 5 * np.sin(ks / 50) + rng.normal(0, 1, N_BINS), 1, 99)
        for k in ks:
            rows.append((m, k * BIN_S + 10, cpu[k], mem[k], 1.0, 1.0, 1.0, 1.0, 5.0))
    cols = ["machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent", "mem_gps",
            "mkpi", "net_in", "net_out", "disk_io_percent"]  # fmt: skip
    pd.DataFrame(rows, columns=cols).to_csv(data / "machine_usage_bigger.csv", index=False)

    cu, meta = [], []
    for m in machines:
        for j in range(3):
            cid = f"c_{m}_{j}"
            meta.append((cid, m, 0, f"app_{j}", "started", 400, 400, 0.5))
            cpu = np.clip(10 + 5 * rng.standard_normal(N_BINS), 0, 50)
            for k in ks:
                cu.append((cid, m, k * BIN_S + 20, cpu[k], 20.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
    cols_cu = ["container_id", "machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent",
               "cpi", "mem_gps", "mpki", "net_in", "net_out", "disk_io_percent"]  # fmt: skip
    pd.DataFrame(cu, columns=cols_cu).to_csv(data / "container_usage.csv", index=False)
    pd.DataFrame(meta).to_csv(data / "container_meta.csv", index=False, header=False)

    task_rows, inst_rows = [], []
    for j in range(N_JOBS):
        task_rows.append(
            ("task_1", 20, f"j_{j}", 1 + j % 4, "Terminated", 0, 0,
             float(rng.integers(100, 400)), float(rng.uniform(0.5, 3.0)))
        )  # fmt: skip
    for i in range(N_INST):
        j = int(rng.integers(0, N_JOBS))
        start = int(rng.integers(0, DAY_S - 600))
        dur = int(rng.integers(60, 1500))
        end = 0 if i % 40 == 0 else start + dur  # ~2,5% censored (end_time = 0)
        end = start if i % 97 == 0 else end  # vài instance end = start
        inst_rows.append(
            (f"i_{i}", "task_1", f"j_{j}", 1 + j % 4, "Terminated", start, end,
             machines[int(rng.integers(0, N_MACHINES))], 1, 20,
             float(rng.integers(30, 300)), 300.0, 0.02, 0.03)
        )  # fmt: skip
    pd.DataFrame(task_rows).to_csv(data / "batch_task.csv", index=False, header=False)
    cols_i = ["instance_name", "task_name", "job_name", "task_type", "status", "start_time",
              "end_time", "machine_id", "seq_no", "total_seq_no", "cpu_avg", "cpu_max",
              "mem_avg", "mem_max"]  # fmt: skip
    pd.DataFrame(inst_rows, columns=cols_i).to_csv(data / "batch_instance.csv", index=False)


def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    """Đặt WA_DATA_DIR/WA_CACHE_DIR/WA_RESULTS_DIR vào `tmp_path`; trả các đường dẫn."""
    paths = {k: tmp_path / k for k in ("data", "cache", "results")}
    monkeypatch.setenv("WA_DATA_DIR", str(paths["data"]))
    monkeypatch.setenv("WA_CACHE_DIR", str(paths["cache"]))
    monkeypatch.setenv("WA_RESULTS_DIR", str(paths["results"]))
    return paths


def test_smoke_scope_separates_cache_and_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths = _env(monkeypatch, tmp_path)
    for budget in ("A", "B"):
        cfg = load_config()
        apply_budget_scope(cfg, budget)
        assert cfg["cache_dir"] == paths["cache"].resolve()
        assert cfg["results_dir"] == paths["results"].resolve() / budget  # row #13
        assert cfg["n_bins"] == 2304 and cfg["n_machines"] == 200
    cfg = load_config()
    apply_budget_scope(cfg, "smoke")
    assert cfg["cache_dir"] == paths["cache"].resolve() / "smoke"
    assert cfg["results_dir"] == paths["results"].resolve() / "smoke"
    # 10 machine, full trace 8 ngày = 2304 bin, split 70/5/5/20 như B (Spec §12.3, row #12)
    assert (cfg["n_machines"], cfg["n_bins"], cfg["trace_end_s"]) == (10, 2304, 691200)
    assert split_bounds(cfg["n_bins"])["fit"] == (0, 1612)
    monkeypatch.setenv("WA_SMOKE_DAYS", "1")  # ghi đè cho test với dữ liệu tổng hợp
    short = load_config()
    apply_budget_scope(short, "smoke")
    assert (short["n_bins"], short["trace_end_s"]) == (288, 86400)
    assert max(cfg["sim"]["N_robust"]) <= cfg["n_machines"]
    assert cfg["budget"]["smoke"]["N"] == 5
    # cấu hình gốc không bị đổi: load_config trả bản sao
    assert load_config()["n_bins"] == 2304
    with pytest.raises(ValueError):
        apply_budget_scope(load_config(), "Z")


def test_budgets_a_b_have_separate_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A và B ghi kết quả vào `results/A` và `results/B`, dùng chung cache (row #13, Spec §12)."""
    from wa.sim.experiments import RunSpec, run_dir

    paths = _env(monkeypatch, tmp_path)
    cfgs = {}
    for budget in ("A", "B"):
        cfgs[budget] = load_config()
        apply_budget_scope(cfgs[budget], budget)
        assert cfgs[budget]["results_dir"] == paths["results"].resolve() / budget
        assert cfgs[budget]["cache_dir"] == paths["cache"].resolve()  # cache dùng chung
    res_a, res_b = cfgs["A"]["results_dir"], cfgs["B"]["results_dir"]
    assert res_a != res_b
    tune = RunSpec("tune", "moms", "gnn_gru", (0.5, 0.3, 0.2), 0.5, "joint", 40, 80, None, 0, "cal")
    main = RunSpec("main", "moms", "gnn_gru", None, None, "joint", 40, 80, None, 0, "test")
    a_paths = [stage_dir(cfgs["A"], s) for s in ("00", "03", "04", "05", "06")]
    a_paths += [run_dir(tune, cfgs["A"]), run_dir(main, cfgs["A"])]
    for p in a_paths:
        assert p.is_relative_to(res_a) and not p.is_relative_to(res_b), p
    # Stage cache (01-02) vẫn dùng chung giữa A và B.
    assert stage_dir(cfgs["A"], "01") == stage_dir(cfgs["B"], "01")


def test_scope_cache_does_not_mutate_other_budgets() -> None:
    cfg = load_config()
    base = Path(cfg["cache_dir"])
    assert scope_cache_to_budget(cfg, "B") == base
    assert scope_cache_to_budget(cfg, "smoke") == base / "smoke"


def test_stage_dir_places_markers() -> None:
    cfg = load_config()
    apply_budget_scope(cfg, "smoke")
    assert stage_dir(cfg, "01") == cfg["cache_dir"] / "stages" / "01"
    assert stage_dir(cfg, "03") == cfg["results_dir"] / "stages" / "03"


def _load_run_all():
    path = WA_ROOT / "scripts" / "run_all.py"
    spec = importlib.util.spec_from_file_location("run_all_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_all_stage_selection() -> None:
    ra = _load_run_all()
    assert ra.select_stages(None, None) == STAGES
    assert ra.select_stages("04", None) == ["04", "05", "06"]
    assert ra.select_stages(None, "03") == ["03"]
    assert ra.parse_stage("3") == "03"
    with pytest.raises(ValueError):
        ra.select_stages("01", "02")
    with pytest.raises(Exception, match="Stage không hợp lệ"):
        ra.parse_stage("9")


def test_rerun_stage_04_invalidates_05_06(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Stage 04 chạy lại (selected.json có thể đổi) thì xoá DONE của 05 và 06 (H1 scenario 3)."""
    ra = _load_run_all()
    _env(monkeypatch, tmp_path)
    cfg = load_config()
    apply_budget_scope(cfg, "A")
    for st in ("04", "05", "06"):
        ra.mark_stage_done(stage_dir(cfg, st))

    class _Done:
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(ra, "subprocess", types.SimpleNamespace(Popen=lambda *a, **k: _Done()))
    ra.run_stage("04", "A", cfg, ["04"], force=True)  # như `--only 04`
    assert ra.stage_marker(stage_dir(cfg, "04")).exists()
    assert not ra.stage_marker(stage_dir(cfg, "05")).exists()
    assert not ra.stage_marker(stage_dir(cfg, "06")).exists()
    # Stage 04 bị bỏ qua (DONE) thì không đụng tới 05/06.
    for st in ("05", "06"):
        ra.mark_stage_done(stage_dir(cfg, st))
    ra.run_stage("04", "A", cfg, ["04"], force=False)
    assert ra.stage_marker(stage_dir(cfg, "05")).exists()


def test_smoke_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    baseline = WA_ROOT.parent / "results" / "pattern_summary.csv"
    if not baseline.is_file():
        pytest.skip(f"Thiếu baseline {baseline} (stage 06 cần, chỉ đọc)")
    paths = _env(monkeypatch, tmp_path)
    monkeypatch.setenv("WA_SMOKE_DAYS", "1")  # dữ liệu tổng hợp chỉ 1 ngày (288 bin)
    _write_data(paths["data"])
    proc = subprocess.run(
        [sys.executable, str(WA_ROOT / "scripts" / "run_all.py"), "--budget", "smoke"],
        capture_output=True, text=True, encoding="utf-8", cwd=WA_ROOT, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-6000:]

    cfg = load_config()
    apply_budget_scope(cfg, "smoke")
    assert (cfg["results_dir"] / "report" / "report.html").is_file()
    pages = cfg["results_dir"] / "pages"
    assert (pages / "index.html").is_file()
    for st in STAGES:
        html = (pages / f"{st}.html").read_text(encoding="utf-8")
        assert 'http-equiv="refresh"' not in html, f"Trang {st} xong mà còn refresh"
    assert 'http-equiv="refresh"' not in (pages / "index.html").read_text(encoding="utf-8")
    for st in STAGES:
        assert (stage_dir(cfg, st) / "DONE").is_file(), f"Stage {st} thiếu DONE"
    log = (cfg["results_dir"] / "progress.log").read_text(encoding="utf-8")
    assert "ERROR" not in log and "FAILED" not in log

    # Smoke không được chạm cache/kết quả của budget B (cache 200 machine thật).
    assert [p.name for p in paths["cache"].iterdir()] == ["smoke"]
    assert [p.name for p in paths["results"].iterdir()] == ["smoke"]
    machines = json.loads((cfg["cache_dir"] / "machines.json").read_text(encoding="utf-8"))
    assert len(machines) == 10
    bench = json.loads((cfg["results_dir"] / "benchmark.json").read_text(encoding="utf-8"))
    assert bench["bench"] is not None and bench["estimate"]["hours"] > 0

    # Chạy lại: mọi stage đã DONE nên bị bỏ qua (resumable)
    again = subprocess.run(
        [sys.executable, str(WA_ROOT / "scripts" / "run_all.py"), "--budget", "smoke"],
        capture_output=True, text=True, encoding="utf-8", cwd=WA_ROOT, check=False,
    )  # fmt: skip
    assert again.returncode == 0, again.stderr[-3000:]
    assert log.count("bỏ qua (DONE)") < (cfg["results_dir"] / "progress.log").read_text(
        encoding="utf-8"
    ).count("bỏ qua (DONE)")


def test_smoke_stop_and_resume(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`--max-runs 1` dừng sạch (mã 0, stage 03 chưa DONE); chạy lại không cờ thì xong hết."""
    baseline = WA_ROOT.parent / "results" / "pattern_summary.csv"
    if not baseline.is_file():
        pytest.skip(f"Thiếu baseline {baseline} (stage 06 cần, chỉ đọc)")
    paths = _env(monkeypatch, tmp_path)
    monkeypatch.setenv("WA_SMOKE_DAYS", "1")
    _write_data(paths["data"])
    cmd = [sys.executable, str(WA_ROOT / "scripts" / "run_all.py"), "--budget", "smoke"]
    first = subprocess.run(
        [*cmd, "--max-runs", "1"],
        capture_output=True, text=True, encoding="utf-8", cwd=WA_ROOT, check=False,
    )  # fmt: skip
    assert first.returncode == 0, first.stdout[-3000:] + first.stderr[-3000:]
    cfg = load_config()
    apply_budget_scope(cfg, "smoke")
    assert not (stage_dir(cfg, "03") / "DONE").exists()
    assert (cfg["results_dir"] / "pages" / "03.html").is_file()
    second = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", cwd=WA_ROOT, check=False
    )
    assert second.returncode == 0, second.stdout[-3000:] + second.stderr[-3000:]
    for st in STAGES:
        assert (stage_dir(cfg, st) / "DONE").is_file(), f"Stage {st} thiếu DONE"
