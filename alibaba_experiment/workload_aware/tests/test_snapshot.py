"""Test snapshot graph G_k và BlockDataset (Spec §3.2, §4.2, §4.3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wa.data.preprocess import (
    bin_container_usage,
    bin_machine_usage,
    container_assignment,
)
from wa.data.scaling import DeltaScaler
from wa.data.workload import build_instagg, join_tasks
from wa.graph.dataset import BlockDataset, valid_origins
from wa.graph.snapshot import (
    EDGE_SETS,
    FEATURES,
    CacheStore,
    build_snapshot,
    fit_scalers,
    precompute,
    raw_snapshot,
)

N_BINS = 8
BIN_S = 300
TRACE_END_S = N_BINS * BIN_S
MACHINES = ["m_2", "m_1", "m_3"]  # cố ý không sort: thứ tự store phải theo machines.json


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Cache tổng hợp: 3 machine, 2 container, 4 instance, 8 bin."""
    d = tmp_path_factory.mktemp("cache")
    rows = []
    for m, base in (("m_1", 10), ("m_2", 20), ("m_3", 30)):
        for k in range(N_BINS):
            if m == "m_3" and 3 <= k <= 6:  # thiếu 4 bin liên tiếp (> ffill_max) -> mask = 0
                continue
            rows.append((m, k * BIN_S + 5, base + k, 50.0 + k, 1.0, 2.0, 3.0))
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
            "container_id": ["c_1"] * N_BINS + ["c_2"] * 4,
            "time_stamp": [k * BIN_S + 7 for k in range(N_BINS)]
            + [k * BIN_S + 7 for k in range(2, 6)],
            "cpu_util_percent": 5.0,
            "mem_util_percent": 6.0,
        }
    )
    bin_container_usage(cu, N_BINS).reset_index().to_parquet(d / "container_bins.parquet")

    meta = pd.DataFrame(
        {
            "container_id": ["c_1", "c_2"],
            "machine_id": ["m_1", "m_2"],
            "time_stamp": [0, 0],
            "app_du": ["app_1", "app_1"],
            "status": "started",
            "cpu_request": [400, 800],
            "cpu_limit": [400, 800],
            "mem_size": [0.5, 0.25],
        }
    )
    container_assignment(meta, N_BINS, set(MACHINES)).to_parquet(d / "container_assign.parquet")

    inst = pd.DataFrame(
        {
            "job_name": ["j_1", "j_1", "j_2", "j_2"],
            "task_name": ["T1", "T1", "T2", "T2"],
            "task_type": [1, 1, 2, 2],
            "start_time": [100, 700, 50, 1500],
            "end_time": [400, 1000, 0, 1500],  # [0]: chạy qua cuối bin 0; [2]: censored
            "machine_id": ["m_1", "m_1", "m_2", "m_2"],
            "cpu_avg": 99.0,
            "mem_avg": 99.0,
        }
    )
    task = pd.DataFrame(
        {
            "job_name": ["j_1", "j_2"],
            "task_name": ["T1", "T2"],
            "instance_num": [2, 2],
            "plan_cpu": [96.0, 192.0],
            "plan_mem": [0.1, 0.2],
        }
    )
    joined = join_tasks(inst, task, cpu_cores=96, fit_end_s=TRACE_END_S)
    joined.to_parquet(d / "instances_200.parquet")
    build_instagg(joined, N_BINS, TRACE_END_S, BIN_S).to_parquet(d / "instagg.parquet")
    (d / "machines.json").write_text(json.dumps(MACHINES), encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def store(cache_dir: Path) -> CacheStore:
    return CacheStore(cache_dir)


@pytest.fixture(scope="module")
def scalers(store: CacheStore) -> dict:
    return fit_scalers(store, fit_end=5)


def test_no_future_instance(store: CacheStore) -> None:
    # Bin 0 (t_end = 300): chỉ i1 (m_1, start 100) và i3 (m_2, start 50); i2 start 700 chưa tồn tại.
    frames, _ = raw_snapshot(store, 0, "full")
    ig = frames["instagg"]
    assert ig["n_new"].sum() == 2
    assert len(ig) == 2
    mach = frames["machine"].set_index(pd.Index(store.machines))
    assert mach.loc["m_1", "n_new"] == 1
    assert mach.loc["m_1", "sum_r_cpu_new"] == pytest.approx(1.0)  # chỉ r_cpu của i1 = 96/96
    assert mach.loc["m_3", "n_new"] == 0
    # Bin 1: i2 vẫn chưa có (start 700 thuộc bin 2); chỉ còn i3 censored đang chạy.
    frames1, _ = raw_snapshot(store, 1, "full")
    assert frames1["instagg"]["n_new"].sum() == 0
    assert frames1["instagg"]["n_run"].sum() == 1
    assert len(frames1["task"]) == 1


def test_forbidden_features() -> None:
    forbidden = ("cpu_avg", "mem_avg", "cpu_max", "mem_max", "end")
    for nt in ("instagg", "task", "machine", "container", "app"):
        for name in FEATURES[nt]:
            assert not any(f in name for f in forbidden), (nt, name)


def test_running_included(store: CacheStore) -> None:
    # i1: start 100 < 300 < end 400 -> n_run >= 1 ở bin 0
    frames, _ = raw_snapshot(store, 0, "full")
    ig = frames["instagg"]
    assert ig["n_run"].max() >= 1
    assert ig["n_run"].sum() == 2  # i1 và i3 (censored) đều đang chạy ở t = 300
    # i4 (end = start = 1500, bin 5) không tạo tải: n_run = 0 nhưng vẫn là n_new.
    frames5, _ = raw_snapshot(store, 5, "full")
    assert frames5["instagg"]["n_new"].sum() == 1


@pytest.mark.parametrize("edge_set", sorted(EDGE_SETS))
def test_all_types_are_destinations(store: CacheStore, scalers: dict, edge_set: str) -> None:
    g = build_snapshot(store, 2, edge_set, scalers)
    dest = {e[2] for e in g.edge_types}
    assert set(g.node_types) <= dest
    assert {"machine"} <= set(g.node_types)


def test_edge_set_no_inst(store: CacheStore, scalers: dict) -> None:
    g = build_snapshot(store, 2, "no_inst", scalers)
    assert "instagg" not in g.node_types
    assert "task" not in g.node_types
    assert "container" in g.node_types
    g2 = build_snapshot(store, 2, "no_cont", scalers)
    assert "container" not in g2.node_types
    g3 = build_snapshot(store, 2, "app", scalers)
    assert "app" in g3.node_types
    assert "app" not in build_snapshot(store, 2, "full", scalers).node_types


def test_machine_order_stable(store: CacheStore, scalers: dict) -> None:
    assert store.machines == MACHINES
    assert store.y_raw.shape == (3, N_BINS, 2)
    assert store.mask.shape == (3, N_BINS)
    # m_2 đứng đầu: cpu bin 4 = 20 + 4
    assert store.y_raw[0, 4, 0] == 24
    frames, _ = raw_snapshot(store, 4, "full")
    np.testing.assert_allclose(
        frames["machine"]["cpu"], [24, 14, 0]
    )  # m_3 thiếu ở bin 4 -> 0, mask 0
    g = build_snapshot(store, 4, "full", scalers)
    cpu_col = FEATURES["machine"].index("cpu")
    got = scalers["machine"].inverse("cpu", g["machine"].x[:, cpu_col].numpy())
    np.testing.assert_allclose(got, [24, 14, 0.0], atol=1e-3)
    assert g["machine"].x[2, FEATURES["machine"].index("mask")] == 0


def test_graph_edges_and_scaling(store: CacheStore, scalers: dict) -> None:
    g = build_snapshot(store, 0, "app", scalers)
    assert g["container", "on", "machine"].edge_index.shape == (2, 2)
    assert g["machine", "rev_on", "container"].edge_index.shape == (2, 2)
    assert g["instagg", "of", "task"].edge_index.shape[1] == 2
    assert g["container", "in", "app"].edge_index.shape == (2, 2)
    assert g["machine"].x.shape == (3, len(FEATURES["machine"]))
    assert g["instagg"].x.shape[1] == len(FEATURES["instagg"])
    assert not np.isnan(g["machine"].x.numpy()).any()
    # one-hot task_type giữ nguyên 0/1 (không scale)
    oh = [i for i, n in enumerate(FEATURES["task"]) if n.startswith("type_")]
    assert set(np.unique(g["task"].x[:, oh].numpy())) <= {0.0, 1.0}


def test_empty_node_types_keep_schema(store: CacheStore, scalers: dict) -> None:
    # Bin 7: không còn instance nào -> node instagg/task rỗng nhưng edge type vẫn đủ.
    g = build_snapshot(store, 7, "full", scalers)
    ref = build_snapshot(store, 0, "full", scalers)
    assert set(g.edge_types) == set(ref.edge_types)
    assert g["instagg"].x.shape == (0, len(FEATURES["instagg"]))


def test_scaler_fit_only_before_fit_end(store: CacheStore) -> None:
    sc = fit_scalers(store, fit_end=1)
    # chỉ bin 0: cpu của machine ∈ {10, 20, 30}
    assert sc["machine"].min["cpu"] == 10
    assert sc["machine"].max["cpu"] == 30


def test_valid_origins_bounds() -> None:
    o = valid_origins((0, 1612), 12, 6)
    assert o[0] == 11
    assert o[-1] == 1605
    assert o == list(range(11, 1606))
    o2 = valid_origins((1612, 1728), 12, 6)  # chỉ dùng origin có k - T + 1 >= 0 và k + 6 < 1728
    assert o2[0] == 1612 and o2[-1] == 1721


def test_block_valid_mask(store: CacheStore, scalers: dict, tmp_path: Path) -> None:
    snap = tmp_path / "snap"
    precompute(store, "full", snap, range(N_BINS), scalers)
    assert len(list(snap.glob("G_*.pt"))) == N_BINS
    # chạy lại: bỏ qua file đã có (không ghi đè)
    mtime = (snap / "G_0003.pt").stat().st_mtime_ns
    precompute(store, "full", snap, range(N_BINS), scalers)
    assert (snap / "G_0003.pt").stat().st_mtime_ns == mtime

    horizons = [1, 3]
    origins = valid_origins((0, N_BINS), 2, 3)  # k = 1..4
    assert origins == [1, 2, 3, 4]
    ds = BlockDataset(
        snap,
        origins,
        3,
        2,
        horizons,
        store.y_raw,
        store.mask,
        None,
        level_scaler=scalers["machine"],
    )
    assert len(ds) == 2  # block 3 + block cuối ngắn hơn (1 origin)
    item = ds[0]
    assert len(item["graphs"]) == 2 - 1 + 3  # [k0 - T + 1, k0 + block - 1] = [0, 3]
    assert item["target"].shape == (3, 3, 2, 2)
    assert item["valid"].shape == (3, 3, 2)
    assert item["y_k"].shape == (3, 3, 2)
    assert ds[1]["valid"].shape == (1, 3, 2)

    m3 = store.machines.index("m_3")
    v = item["valid"].numpy()
    # origin 1: h=1 -> bin 2 (có), h=3 -> bin 4 (thiếu) ; origin 2: h=1 -> bin 3 (thiếu)
    assert v[0, m3].tolist() == [1, 0]
    assert v[1, m3].tolist() == [0, 0]
    # origin 3: chính y_k bị thiếu (mask = 0) -> valid = 0 cho mọi h
    assert ds[1]["valid"].numpy()[0, m3].tolist() == [0, 0]
    # machine đủ dữ liệu: mọi điểm hợp lệ
    assert v[:, store.machines.index("m_1")].all()
    # không NaN, không Delta giả ở điểm mask = 0
    for part in (item, ds[1]):
        t = part["target"].numpy()
        assert np.isfinite(t).all()
        assert (t[part["valid"].numpy() == 0] == 0).all()
    np.testing.assert_allclose(item["y_k"][0].numpy(), store.y_raw[:, 1, :], atol=1e-4)

    # Delta: mu = 0, sigma = 1 -> target ≈ y[k+h] - y[k] ở điểm hợp lệ
    ds_delta = BlockDataset(snap, origins, 3, 2, horizons, store.y_raw, store.mask, _identity())
    t = ds_delta[0]["target"].numpy()
    m1 = store.machines.index("m_1")
    assert t[0, m1, 0, 0] == pytest.approx(1.0, abs=1e-5)  # cpu(2) - cpu(1) của m_1
    assert t[0, m1, 1, 0] == pytest.approx(3.0, abs=1e-5)


def test_dataset_requires_a_target_scaler(store: CacheStore, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="scaler"):
        BlockDataset(tmp_path, [1], 2, 2, [1], store.y_raw, store.mask, None)


def test_dataset_rejects_bad_origin(store: CacheStore, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="origin"):
        BlockDataset(tmp_path, [0], 2, 2, [1], store.y_raw, store.mask, _identity())
    with pytest.raises(ValueError, match="origin"):
        BlockDataset(tmp_path, [7], 2, 2, [1], store.y_raw, store.mask, _identity())


def _identity() -> DeltaScaler:
    sc = DeltaScaler()
    sc.mu = np.zeros((2, 2))
    sc.sigma = np.ones((2, 2))
    sc.eps = 0.0
    return sc


def test_scaler_ignores_masked_placeholder_zeros(store: CacheStore) -> None:
    # m_3 có mask = 0 ở bin 3..6 (giá trị 0 giả); min cpu thật trên bin < 8 là 10 (m_1, bin 0).
    sc = fit_scalers(store, fit_end=8)
    assert sc["machine"].min["cpu"] == 10
    assert sc["machine"].min["mem"] == 50


def test_precompute_rebuilds_when_scalers_change(store: CacheStore, scalers: dict, tmp_path: Path):
    snap = tmp_path / "snap"
    precompute(store, "full", snap, range(3), scalers)
    assert (snap / "SCALER_HASH").is_file()
    stale = snap / "G_0001.pt"
    m0 = stale.stat().st_mtime_ns
    precompute(store, "full", snap, range(3), scalers)  # cùng scaler: giữ nguyên
    assert stale.stat().st_mtime_ns == m0
    other = fit_scalers(store, fit_end=2)
    precompute(store, "full", snap, range(2), other)  # scaler đổi: xoá và dựng lại
    assert sorted(p.name for p in snap.glob("G_*.pt")) == ["G_0000.pt", "G_0001.pt"]
    assert stale.stat().st_mtime_ns != m0
