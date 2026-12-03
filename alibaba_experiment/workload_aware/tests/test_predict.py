"""Test stage 03 forecasting: registry, predictions.npz, residual cal, resume (Spec §4.3-§4.7)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wa.config import load_config, split_bounds
from wa.data.preprocess import bin_container_usage, bin_machine_usage, container_assignment
from wa.data.workload import build_instagg, join_tasks
from wa.eval.forecast_summary import build_summary
from wa.graph.snapshot import CacheStore, fit_scalers, precompute, save_scalers
from wa.train.predict import (
    MODEL_REGISTRY,
    measure_latency,
    residual_vectors,
    seeds_for,
    train_and_predict,
)

N_BINS = 200
BIN_S = 300
TRACE_END_S = N_BINS * BIN_S
MACHINES = ["m_1", "m_2", "m_3", "m_4"]
GAP = (60, 72)  # m_3 thiếu 12 bin liên tiếp (> ffill_max) -> mask = 0
RUN_MODELS = [
    "naive",
    "rnn_paper",
    "lstm_paper",
    "gru_multi",
    "rnn_paper_mean200",
    "gnn_gru",
    "gnn_gru_level",
]


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Cache tổng hợp 4 machine x 200 bin + snapshot `full` + cfg nhỏ (train 2 epoch)."""
    d = tmp_path_factory.mktemp("fc_cache")
    rng = np.random.default_rng(0)
    rows = []
    for mi, m in enumerate(MACHINES):
        cpu = 50.0 + 10 * mi
        for k in range(N_BINS):
            cpu = float(np.clip(cpu + rng.normal(0, 4), 1, 99))
            if m == "m_3" and GAP[0] <= k < GAP[1]:
                continue
            rows.append((m, k * BIN_S + 5, cpu, 50.0 + rng.normal(0, 2), 1.0, 2.0, 3.0))
    mu = pd.DataFrame(
        rows,
        columns=[
            "machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent",
            "net_in", "net_out", "disk_io_percent",
        ],
    )  # fmt: skip
    bin_machine_usage(mu, N_BINS).reset_index().to_parquet(d / "machine_bins.parquet")
    cu = pd.DataFrame(
        {
            "container_id": ["c_1"] * N_BINS,
            "time_stamp": [k * BIN_S + 7 for k in range(N_BINS)],
            "cpu_util_percent": 5.0,
            "mem_util_percent": 6.0,
        }
    )
    bin_container_usage(cu, N_BINS).reset_index().to_parquet(d / "container_bins.parquet")
    meta = pd.DataFrame(
        {
            "container_id": ["c_1"],
            "machine_id": ["m_1"],
            "time_stamp": [0],
            "app_du": ["app_1"],
            "status": "started",
            "cpu_request": [400],
            "cpu_limit": [400],
            "mem_size": [0.5],
        }
    )
    container_assignment(meta, N_BINS, set(MACHINES)).to_parquet(d / "container_assign.parquet")
    n_i = 30
    starts = np.sort(rng.integers(0, TRACE_END_S - 1200, n_i))
    inst = pd.DataFrame(
        {
            "job_name": ["j_1"] * n_i,
            "task_name": ["T1"] * n_i,
            "task_type": 1,
            "start_time": starts,
            "end_time": starts + rng.integers(60, 1000, n_i),
            "machine_id": rng.choice(MACHINES, n_i),
            "cpu_avg": 5.0,
            "mem_avg": 5.0,
        }
    )
    task = pd.DataFrame(
        {
            "job_name": ["j_1"],
            "task_name": ["T1"],
            "instance_num": [n_i],
            "plan_cpu": [96.0],
            "plan_mem": [0.1],
        }
    )
    joined = join_tasks(inst, task, cpu_cores=96, fit_end_s=TRACE_END_S)
    joined.to_parquet(d / "instances_200.parquet")
    build_instagg(joined, N_BINS, TRACE_END_S, BIN_S).to_parquet(d / "instagg.parquet")
    (d / "machines.json").write_text(json.dumps(MACHINES), encoding="utf-8")

    store = CacheStore(d)
    fit_end = split_bounds(N_BINS)["fit"][1]
    scalers = fit_scalers(store, fit_end)
    save_scalers(d / "scalers.json", scalers)
    precompute(store, "full", d / "snapshots" / "full", range(N_BINS), scalers)

    cfg = load_config()
    cfg["cache_dir"] = d
    cfg["results_dir"] = d.parent / "fc_results"
    cfg["n_bins"] = N_BINS
    cfg["T"] = 4
    cfg["hidden"] = 8
    cfg["prefer_gpu"] = False  # test chạy CPU, tái lập được
    cfg["train"].update(max_epochs=2, patience=2, block_bins=16, rnn_batch=32)
    return {"cfg": cfg, "store": store, "cache": d}


@pytest.fixture(scope="module")
def runs(env: dict) -> dict[str, Path]:
    """Chạy seed 0 của mỗi model (tái dùng cho nhiều test)."""
    return {name: train_and_predict(name, 0, env["cfg"]) for name in RUN_MODELS}


def test_registry_contents() -> None:
    main = {"naive", "rnn_paper", "lstm_paper", "gru_multi", "gnn_gru"}
    abl = {"gnn_gru_level", "gnn_gru_no_inst", "gnn_gru_no_cont", "gnn_gru_app"}
    assert set(MODEL_REGISTRY) == main | abl | {"rnn_paper_mean200"}
    assert MODEL_REGISTRY["gnn_gru"].edge_set == "full"
    assert MODEL_REGISTRY["gnn_gru"].target == "delta"
    assert MODEL_REGISTRY["gnn_gru_level"].target == "level"
    assert MODEL_REGISTRY["gnn_gru_no_inst"].edge_set == "no_inst"
    assert MODEL_REGISTRY["gnn_gru_no_cont"].edge_set == "no_cont"
    assert MODEL_REGISTRY["gnn_gru_app"].edge_set == "app"
    assert all(MODEL_REGISTRY[n].seeds_key == "forecast_main" for n in main | {"rnn_paper_mean200"})
    assert all(MODEL_REGISTRY[n].seeds_key == "forecast_ablation" for n in abl)
    cfg = load_config()
    assert seeds_for("naive", cfg) == [0]  # Naive không train: một lượt là đủ
    assert seeds_for("gnn_gru", cfg) == [0, 1, 2, 3, 4]
    assert seeds_for("gnn_gru_app", cfg) == [0, 1, 2]


@pytest.mark.parametrize("name", RUN_MODELS)
def test_predictions_shape_and_scale(env: dict, runs: dict[str, Path], name: str) -> None:
    cfg = env["cfg"]
    z = np.load(runs[name])
    fit_end = split_bounds(N_BINS)["fit"][1]
    exp_origins = np.arange(fit_end - 1, N_BINS - 1)
    n_m = 1 if name == "rnn_paper_mean200" else len(MACHINES)
    assert z["y_hat"].shape == (len(exp_origins), n_m, len(cfg["horizons"]), 2)
    assert z["y_hat"].dtype == np.float32 and z["origins"].dtype == np.int32
    np.testing.assert_array_equal(z["origins"], exp_origins)
    assert list(z["machines"]) == (["mean200"] if n_m == 1 else MACHINES)
    assert np.isfinite(z["y_hat"]).all()
    assert z["y_hat"].min() >= 0.0 and z["y_hat"].max() <= 100.0


def test_origin_semantics_naive(env: dict, runs: dict[str, Path]) -> None:
    z = np.load(runs["naive"])
    y_raw = env["store"].y_raw
    for i, k in enumerate(z["origins"]):
        for j in range(len(env["cfg"]["horizons"])):
            np.testing.assert_allclose(z["y_hat"][i, :, j, :], y_raw[:, k, :], atol=1e-4)


def test_residual_vectors_only_cal(env: dict, runs: dict[str, Path]) -> None:
    store = env["store"]
    cal = split_bounds(N_BINS)["cal"]
    hs = env["cfg"]["horizons"]
    res = residual_vectors(runs["naive"], store.y_raw, store.mask, cal)
    assert res.ndim == 2 and res.shape[1] == len(hs)
    # Đếm tay: origin k trong cal, k + 6 < cal_end, đủ 3 h hợp lệ (mask hai đầu).
    n_exp = 0
    for k in range(cal[0], cal[1]):
        if k + max(hs) >= cal[1]:
            continue
        for m in range(len(MACHINES)):
            if store.mask[m, k] and all(store.mask[m, k + h] for h in hs):
                n_exp += 1
    assert res.shape[0] == n_exp > 0
    # Naive: residual = y_{k+h} - y_k; kiểm vector đầu tiên.
    k0 = cal[0]
    m0 = next(m for m in range(len(MACHINES)) if store.mask[m, k0])
    exp = [store.y_raw[m0, k0 + h, 0] - store.y_raw[m0, k0, 0] for h in hs]
    np.testing.assert_allclose(res[0], exp, atol=1e-4)
    assert np.isfinite(res).all()


def test_residual_excludes_masked(env: dict, tmp_path: Path) -> None:
    # Mask = 0 ở đầu k hoặc ở đích k + h thì vector bị bỏ (không sinh residual giả).
    n_m, n_h = 2, 3
    hs = env["cfg"]["horizons"]
    k_all = np.arange(0, 20)
    y_raw = np.zeros((n_m, 20, 2))
    mask = np.ones((n_m, 20))
    mask[1, 10] = 0  # máy 1 mất bin 10
    y_hat = np.zeros((len(k_all), n_m, n_h, 2), np.float32)
    p = tmp_path / "p.npz"
    np.savez(p, y_hat=y_hat, origins=k_all.astype(np.int32), machines=np.array(["a", "b"]))
    with pytest.raises(ValueError, match="horizons"):
        residual_vectors(p, y_raw, mask, (4, 16))  # npz không có horizons, không truyền tham số
    res = residual_vectors(p, y_raw, mask, (4, 16), horizons=hs)
    # origin 4..9 (k + 6 < 16); máy 1 mất k=10 -> loại origin 4 (k+6), 7 (k+3), 9 (k+1), 10 (k)
    exp = 6 * 2 - len({4, 7, 9})
    assert res.shape == (exp, n_h)
    assert hs == [1, 3, 6]


def test_resume_skips_done(env: dict, tmp_path: Path) -> None:
    cfg = dict(env["cfg"])
    cfg["results_dir"] = tmp_path
    p1 = train_and_predict("gru_multi", 0, cfg)
    run_dir = p1.parent
    assert (run_dir / "DONE").exists()
    model_pt = run_dir / "model.pt"
    os.utime(model_pt, (1_000_000, 1_000_000))  # mốc cũ: chạy lại sẽ làm mtime đổi
    p2 = train_and_predict("gru_multi", 0, cfg)
    assert p1 == p2
    assert model_pt.stat().st_mtime == 1_000_000
    assert p1 == tmp_path / "forecast" / "gru_multi" / "seed0" / "predictions.npz"


def test_partial_run_is_rerun(env: dict, tmp_path: Path) -> None:
    cfg = dict(env["cfg"])
    cfg["results_dir"] = tmp_path
    run_dir = tmp_path / "forecast" / "naive" / "seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "stale.txt").write_text("dở dang", encoding="utf-8")  # không có DONE
    p = train_and_predict("naive", 0, cfg)
    assert p.is_file() and not (run_dir / "stale.txt").exists()


def test_seed_changes_weights_and_is_reproducible(env: dict, tmp_path: Path) -> None:
    cfg = dict(env["cfg"])
    out = {}
    for tag, seed in (("a", 0), ("b", 0), ("c", 1)):
        cfg["results_dir"] = tmp_path / tag
        out[tag] = np.load(train_and_predict("rnn_paper", seed, cfg))["y_hat"]
    np.testing.assert_allclose(out["a"], out["b"], atol=1e-4)
    assert not np.allclose(out["a"], out["c"])


def test_delta_scaler_fit_only(env: dict) -> None:
    from wa.train.predict import fit_delta_scaler

    store = env["store"]
    fit_end = split_bounds(N_BINS)["fit"][1]
    hs = env["cfg"]["horizons"]
    s1 = fit_delta_scaler(store.y_raw, store.mask, fit_end, hs)
    y2 = store.y_raw.copy()
    y2[:, fit_end:, :] += 37.0  # đích nằm ngoài đoạn fit: không được ảnh hưởng mu/sigma
    s2 = fit_delta_scaler(y2, store.mask, fit_end, hs)
    np.testing.assert_allclose(s1.mu, s2.mu)
    np.testing.assert_allclose(s1.sigma, s2.sigma)


def test_summary_and_latency(env: dict, runs: dict[str, Path]) -> None:
    cfg = env["cfg"]
    out = build_summary(cfg, ["naive", "rnn_paper", "gru_multi", "gnn_gru", "rnn_paper_mean200"])
    assert out == cfg["results_dir"] / "forecast" / "summary"
    for f in ("per_machine_mae", "pooled", "mase", "mae_new", "overload", "mean200", "tests"):
        df = pd.read_csv(out / f"{f}.csv")
        assert len(df) > 0, f
    pooled = pd.read_csv(out / "pooled.csv")
    assert {"model", "seed", "h", "c", "mae", "rmse", "n"} <= set(pooled.columns)
    assert (pooled["mae"] >= 0).all() and np.isfinite(pooled["mae"]).all()
    ms = pd.read_csv(out / "mase.csv")
    naive = ms[(ms["model"] == "naive") & (ms["seed"].astype(str) == "0")]
    np.testing.assert_allclose(naive["mase"], 1.0)  # naive so với chính nó
    mn = pd.read_csv(out / "mae_new.csv")
    nv = mn[(mn["model"] == "naive") & (mn["seed"].astype(str) == "0")]
    store = env["store"]
    split = split_bounds(N_BINS)
    hs = cfg["horizons"]
    errs = []  # tay: |y_{k+h} - y_k| của naive, CPU, h đầu, các (m, k) test có n_new > 0
    for k in range(split["test"][0], N_BINS - max(hs)):
        for m in range(len(MACHINES)):
            if store.mask[m, k] and store.mask[m, k + hs[0]] and store._new["n_new"][m, k] > 0:
                errs.append(abs(store.y_raw[m, k + hs[0], 0] - store.y_raw[m, k, 0]))
    row = nv[(nv["h"] == 0) & (nv["c"] == 0)].iloc[0]
    assert row["n"] == len(errs) > 0
    np.testing.assert_allclose(row["mae_new"], np.mean(errs), rtol=1e-4)
    tests = pd.read_csv(out / "tests.csv")
    for col in ("family", "a", "b", "wilcoxon_p", "hl_low", "hl_high", "dm_p", "holm_wilcoxon"):
        assert col in tests.columns
    assert "holm_dm" in tests.columns and "conclusion" in tests.columns
    assert set(tests["family"]) <= {"F-A", "F-B"}
    assert (tests["holm_wilcoxon"] >= tests["wilcoxon_p"] - 1e-12).all()
    lat = measure_latency("gnn_gru", 0, cfg)
    assert 0 < lat["p50_ms"] <= lat["p99_ms"]


def test_script_budget_smoke() -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "03_forecast.py"
    spec = importlib.util.spec_from_file_location("forecast_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = load_config()
    mod.apply_budget(cfg, "smoke")
    assert cfg["seeds"]["forecast_main"] == [0] and cfg["train"]["max_epochs"] == 2
    assert seeds_for("gnn_gru_app", cfg) == [0]
    with pytest.raises(ValueError):
        mod.apply_budget(cfg, "Z")


def test_residual_horizons_from_npz(env: dict, tmp_path: Path) -> None:
    # Horizons lấy từ npz (khác config [1, 3, 6]): k + hmax < cal_end với hmax = 3.
    ks = np.arange(0, 20)
    y_raw = np.zeros((1, 20, 2))
    p = tmp_path / "p.npz"
    np.savez(
        p,
        y_hat=np.zeros((20, 1, 2, 2), np.float32),
        origins=ks.astype(np.int32),
        machines=np.array(["a"]),
        horizons=np.array([1, 3], np.int32),
    )
    res = residual_vectors(p, y_raw, np.ones((1, 20)), (4, 16))
    assert res.shape == (9, 2)  # k = 4..12
    p2 = train_and_predict("naive", 0, {**env["cfg"], "results_dir": tmp_path / "r"})
    assert list(np.load(p2)["horizons"]) == env["cfg"]["horizons"]


def test_smoke_budget_does_not_share_results(env: dict, tmp_path: Path) -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "03_forecast.py"
    spec = importlib.util.spec_from_file_location("forecast_script2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = {**env["cfg"], "results_dir": tmp_path}
    smoke = {**base, "seeds": dict(base["seeds"]), "train": dict(base["train"])}
    mod.apply_budget(smoke, "smoke")
    assert smoke["results_dir"] == tmp_path / "smoke"
    assert smoke["cache_dir"] == base["cache_dir"] / "smoke"  # smoke có cache riêng (Task 14)
    # Fixture dùng chung cache nhỏ của `env`: trả cache_dir/n_bins về giá trị fixture để train.
    smoke["cache_dir"], smoke["n_bins"] = base["cache_dir"], base["n_bins"]
    full = dict(base)
    mod.apply_budget(full, "B")
    assert full["results_dir"] == tmp_path / "B"  # mỗi budget một thư mục (row #13)
    p_smoke = train_and_predict("naive", 0, smoke)
    assert (p_smoke.parent / "DONE").exists()
    run_b = tmp_path / "B" / "forecast" / "naive" / "seed0"
    assert not (run_b / "DONE").exists()  # DONE của smoke không làm run B bị bỏ qua
    p_b = train_and_predict("naive", 0, full)
    assert p_b != p_smoke and (run_b / "DONE").exists()


def test_family_uses_common_seeds(env: dict) -> None:
    from wa.eval.forecast_summary import _Eval, _family_rows

    ev = _Eval(env["cfg"], ["naive"])
    base = ev.preds["naive"][0]
    rng = np.random.default_rng(0)
    # a có seed 0, 1, 2; b chỉ có seed 1, 2: chỉ được so trên {1, 2}
    ev.preds["a"] = {s: base + rng.normal(0, 1, base.shape) for s in (0, 1, 2)}
    ev.preds["b"] = {s: base + rng.normal(0, 1, base.shape) for s in (1, 2)}
    rows = _family_rows(ev, "F-B", [("a", "b")])
    assert rows and all(r["seeds"] == "1,2" for r in rows)
    ref = _family_rows(ev, "F-B", [("a", "a")])
    assert all(r["seeds"] == "0,1,2" for r in ref)
    solo = ev.mae_machine_mean("a", [1, 2])
    np.testing.assert_allclose(rows[0]["mae_a"], np.nanmean(solo[:, 0, 0]))


# ------------------------------------------------------------------ checkpoint / resume (Spec §5.2)


class _Stop:
    """Giả `StopCondition`: `should_stop` True từ lần gọi thứ `after`; đếm run mới."""

    def __init__(self, after: int = 10**9) -> None:
        self.after, self.calls, self.runs_done = after, 0, 0

    def should_stop(self) -> bool:
        self.calls += 1
        return self.calls >= self.after

    def note_run(self) -> None:
        self.runs_done += 1


def _resume_cfg(env: dict, results: Path) -> dict:
    cfg = dict(env["cfg"])
    cfg["results_dir"] = results
    cfg["train"] = {**env["cfg"]["train"], "max_epochs": 4, "patience": 10}
    return cfg


def _interrupted_then_resumed(
    env: dict, tmp_path: Path, name: str, after: int
) -> tuple[Path, Path]:
    """Trả (đường dẫn predictions run liền mạch, của run bị dừng rồi resume)."""
    from wa.stop import StopRequested

    ref = train_and_predict(name, 0, _resume_cfg(env, tmp_path / "ref"))
    cfg = _resume_cfg(env, tmp_path / "run")
    with pytest.raises(StopRequested):
        train_and_predict(name, 0, cfg, stop=_Stop(after=after))
    run_dir = tmp_path / "run" / "forecast" / name / "seed0"
    assert not (run_dir / "DONE").exists()
    return ref, train_and_predict(name, 0, cfg)


def test_gru_multi_resume_equals_uninterrupted(env: dict, tmp_path: Path) -> None:
    ref, got = _interrupted_then_resumed(env, tmp_path, "gru_multi", after=2)
    np.testing.assert_allclose(np.load(got)["y_hat"], np.load(ref)["y_hat"], atol=1e-5)
    run_dir = got.parent
    assert (run_dir / "DONE").exists() and not (run_dir / "state.pt").exists()


def test_rnn_resume_skips_finished_channel(env: dict, tmp_path: Path) -> None:
    from wa.stop import StopRequested

    ref = train_and_predict("rnn_paper", 0, _resume_cfg(env, tmp_path / "ref"))
    cfg = _resume_cfg(env, tmp_path / "run")
    run_dir = tmp_path / "run" / "forecast" / "rnn_paper" / "seed0"
    # channel 0 chạy 3 lần kiểm tra (epoch 0-2; epoch cuối không kiểm) rồi dừng ở channel 1.
    with pytest.raises(StopRequested):
        train_and_predict("rnn_paper", 0, cfg, stop=_Stop(after=4))
    done_net = run_dir / "net_c0.pt"
    assert done_net.is_file() and (run_dir / "state_c1.pt").is_file()
    resume_stop = _Stop()
    got = train_and_predict("rnn_paper", 0, cfg, stop=resume_stop)
    # Chỉ channel 1 chạy tiếp: epoch 1, 2 (epoch 3 là cuối nên không kiểm); channel 0 giữ nguyên.
    assert resume_stop.calls == 2
    np.testing.assert_allclose(np.load(got)["y_hat"], np.load(ref)["y_hat"], atol=1e-5)
    assert (run_dir / "DONE").exists() and not list(run_dir.glob("state_c*.pt"))


def test_partial_history_written(env: dict, tmp_path: Path) -> None:
    from wa.stop import StopRequested

    cfg = _resume_cfg(env, tmp_path)
    with pytest.raises(StopRequested):
        train_and_predict("gru_multi", 0, cfg, stop=_Stop(after=2))
    part = json.loads(
        (tmp_path / "forecast" / "gru_multi" / "seed0" / "history_partial.json").read_text(
            encoding="utf-8"
        )
    )
    assert part["c"] is None and len(part["val_mae"]) == 2 and len(part["train_loss"]) == 2


def test_train_and_predict_counts_only_new_runs(env: dict, tmp_path: Path) -> None:
    cfg = _resume_cfg(env, tmp_path)
    stop = _Stop()
    train_and_predict("naive", 0, cfg, stop=stop)
    train_and_predict("naive", 0, cfg, stop=stop)  # đã DONE: không tính
    assert stop.runs_done == 1


# ----------------------------------------------------------------- script 03: chia lượt (Spec §5.1)


def _load_script03():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "03_forecast.py"
    spec = importlib.util.spec_from_file_location("forecast_script_t4", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_jobs_stops_before_next_pending_job(env: dict, tmp_path: Path) -> None:
    from wa.stop import StopCondition

    mod = _load_script03()
    cfg = _resume_cfg(env, tmp_path)
    jobs = [("naive", 0), ("rnn_paper", 0)]
    stop = StopCondition(max_runs=1)
    done, total, stopped = mod.run_jobs(cfg, jobs, stop)
    assert (done, total, stopped) == (1, 2, True)
    assert (tmp_path / "forecast" / "naive" / "seed0" / "DONE").exists()
    assert not (tmp_path / "forecast" / "rnn_paper" / "seed0").exists()


def test_run_jobs_done_jobs_do_not_trigger_stop(env: dict, tmp_path: Path) -> None:
    from wa.stop import StopCondition

    mod = _load_script03()
    cfg = _resume_cfg(env, tmp_path)
    jobs = [("naive", 0)]
    mod.run_jobs(cfg, jobs, StopCondition())
    done, total, stopped = mod.run_jobs(cfg, jobs, StopCondition(max_runs=0))  # đã DONE hết
    assert (done, total, stopped) == (1, 1, False)


def test_script03_max_runs_zero_exits_75_without_summary(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    env_vars = {
        **os.environ,
        "WA_CACHE_DIR": str(tmp_path / "cache"),
        "WA_RESULTS_DIR": str(tmp_path / "results"),
        "PYTHONUTF8": "1",
    }
    script = Path(__file__).resolve().parents[1] / "scripts" / "03_forecast.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--budget", "smoke", "--max-runs", "0"],
        env=env_vars, capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    assert proc.returncode == 75, proc.stdout[-1500:] + proc.stderr[-1500:]
    assert not list((tmp_path / "results").rglob("pooled.csv"))
