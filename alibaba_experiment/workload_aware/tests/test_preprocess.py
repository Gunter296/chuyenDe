"""Test chọn machine và gộp theo bin (Spec §3.1, §4.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wa.data.preprocess import (
    bin_container_usage,
    bin_machine_usage,
    container_assignment,
    coverage_by_machine,
    machines_with_container_usage,
    select_machines,
    subcluster_pool,
)


def _mu(rows: list[tuple[str, int, float]]) -> pd.DataFrame:
    """Dựng machine_usage tổng hợp: (machine, t, cpu); các cột khác là hằng."""
    return pd.DataFrame(
        {
            "machine_id": [r[0] for r in rows],
            "time_stamp": [r[1] for r in rows],
            "cpu_util_percent": [r[2] for r in rows],
            "mem_util_percent": 50.0,
            "net_in": 1.0,
            "net_out": 2.0,
            "disk_io_percent": 3.0,
        }
    )


def _cu(rows: list[tuple[str | None, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "container_id": [r[0] for r in rows],
            "machine_id": "m_1",
            "time_stamp": [r[1] for r in rows],
            "cpu_util_percent": [r[2] for r in rows],
            "mem_util_percent": 10.0,
        }
    )


def test_bin_mean() -> None:
    df = _mu([("m_1", 0, 10.0), ("m_1", 20, 20.0), ("m_1", 299, 30.0), ("m_1", 300, 80.0)])
    out = bin_machine_usage(df, n_bins=2)
    assert out.loc[("m_1", 0), "cpu"] == pytest.approx(20.0)
    assert out.loc[("m_1", 1), "cpu"] == pytest.approx(80.0)
    assert list(out.columns) == ["cpu", "mem", "net_in", "net_out", "disk_io", "mask"]


def test_ffill_two_bins() -> None:
    df = _mu([("m_1", 0, 10.0), ("m_1", 900, 40.0)])  # thiếu bin 1, 2
    out = bin_machine_usage(df, n_bins=4)
    assert out.loc[("m_1", 1), "cpu"] == 10.0
    assert out.loc[("m_1", 2), "cpu"] == 10.0
    assert out["mask"].tolist() == [1, 1, 1, 1]


def test_long_gap_masked() -> None:
    df = _mu([("m_1", 0, 10.0), ("m_1", 1200, 40.0)])  # thiếu bin 1, 2, 3
    out = bin_machine_usage(df, n_bins=5)
    gap = out.loc[("m_1", 1) : ("m_1", 3)]
    assert (gap["cpu"] == 0).all() and (gap["mask"] == 0).all()
    assert out.loc[("m_1", 4), "mask"] == 1
    assert not out.isna().any().any()


def test_leading_and_trailing_gap_masked() -> None:
    df = _mu([("m_1", 300, 10.0)])  # bin 0 chưa có mẫu để ffill (không backfill)
    out = bin_machine_usage(df, n_bins=5)  # đoạn cuối thiếu 3 bin > 2: masked cả đoạn
    assert out["mask"].tolist() == [0, 1, 0, 0, 0]
    assert out.loc[("m_1", 0), "cpu"] == 0
    assert bin_machine_usage(df, n_bins=4)["mask"].tolist() == [0, 1, 1, 1]  # thiếu 2: ffill


def test_container_no_backfill() -> None:
    df = _cu([("c_1", 600, 5.0), ("c_1", 900, 7.0)])  # mẫu thật ở bin 2, 3
    out = bin_container_usage(df, n_bins=7)
    c = out.loc["c_1"]
    assert c["mask"].tolist() == [0, 0, 1, 1, 1, 1, 1]
    assert c["cpu"].tolist() == [0, 0, 5.0, 7.0, 7.0, 7.0, 7.0]
    assert c["staleness"].tolist() == [0, 0, 0, 0, 1, 2, 3]
    assert list(out.columns) == ["cpu", "mem", "staleness", "mask"]


def test_drop_empty_container_id() -> None:
    df = _cu([("", 0, 1.0), (None, 0, 2.0), ("c_1", 0, 3.0)])
    out = bin_container_usage(df, n_bins=2)
    assert set(out.index.get_level_values(0)) == {"c_1"}


def test_container_assignment_latest_record() -> None:
    meta = pd.DataFrame(
        {
            "container_id": ["c_1", "c_1", "c_2"],
            "machine_id": ["m_1", "m_2", "m_1"],
            "time_stamp": [0, 650, 0],
            "app_du": ["a", "a", "b"],
            "status": "started",
            "cpu_request": [400, 400, 200],
            "cpu_limit": [400, 400, 200],
            "mem_size": [1.5, 1.5, 0.5],
        }
    )
    out = container_assignment(meta, n_bins=10).sort_values(["container_id", "k_from"])
    # bản ghi t=650 có hiệu lực từ bin đầu tiên có 300k >= 650, tức bin 3.
    rows = out[["container_id", "machine_id", "k_from", "k_to"]].values.tolist()
    assert rows == [["c_1", "m_1", 0, 3], ["c_1", "m_2", 3, 10], ["c_2", "m_1", 0, 10]]
    assert list(out.columns) == [
        "container_id", "machine_id", "k_from", "k_to", "app_du", "cpu_request", "mem_size",
    ]  # fmt: skip


def test_select_deterministic_sorted() -> None:
    cov = pd.Series({f"m_{i}": 1.0 for i in range(50)} | {"m_low": 0.5, "m_noc": 1.0})
    eligible = {f"m_{i}" for i in range(50)} | {"m_low"}
    a = select_machines(cov, eligible, n=10, seed=0, min_cov=0.95)
    b = select_machines(cov.sample(frac=1, random_state=3), eligible, n=10, seed=0, min_cov=0.95)
    assert a == b == sorted(a)
    assert len(a) == 10 and "m_low" not in a and "m_noc" not in a
    assert a != select_machines(cov, eligible, n=10, seed=1, min_cov=0.95)


def test_select_too_few_raises() -> None:
    with pytest.raises(ValueError, match="machine"):
        select_machines(pd.Series({"m_1": 1.0}), {"m_1"}, n=2, seed=0, min_cov=0.95)


def test_subcluster_pool() -> None:
    mask = np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 0]])
    assert subcluster_pool(mask, 1, 3).tolist() == [True, False, True]
    assert subcluster_pool(mask, 0, 4).tolist() == [True, False, False]
    with pytest.raises(ValueError):
        subcluster_pool(mask, 3, 3)


def test_coverage_and_container_machines(tmp_path: Path) -> None:
    (tmp_path / "machine_usage_bigger.csv").write_text(
        "machine_id,time_stamp,cpu_util_percent,mem_util_percent,mem_gps,mkpi,net_in,net_out,"
        "disk_io_percent\n"
        "m_1,0,1,1,,,1,1,1\nm_1,10,1,1,,,1,1,1\nm_1,300,1,1,,,1,1,1\nm_2,0,1,1,,,1,1,1\n",
        encoding="utf-8",
    )
    (tmp_path / "container_usage.csv").write_text(
        "container_id,machine_id,time_stamp,cpu_util_percent,mem_util_percent,cpi,mem_gps,mpki,"
        "net_in,net_out,disk_io_percent\nc_1,m_1,0,1,1,,,,1,1,1\nc_2,m_1,0,1,1,,,,1,1,1\n",
        encoding="utf-8",
    )
    cov = coverage_by_machine(tmp_path, n_bins=2)
    assert cov["m_1"] == 1.0 and cov["m_2"] == 0.5
    assert machines_with_container_usage(tmp_path) == {"m_1"}


def test_assignment_migration_to_unselected_machine() -> None:
    meta = pd.DataFrame(
        {
            "container_id": ["c_1", "c_1"],
            "machine_id": ["m_sel", "m_other"],
            "time_stamp": [0, 900],
            "app_du": "a",
            "status": "started",
            "cpu_request": 400,
            "cpu_limit": 400,
            "mem_size": 1.5,
        }
    )
    out = container_assignment(meta, n_bins=10, machines={"m_sel"})
    # chỉ còn đoạn [0, 3) trên m_sel; sau khi chuyển đi không được còn cạnh giả
    assert out[["machine_id", "k_from", "k_to"]].values.tolist() == [["m_sel", 0, 3]]
