"""Test đọc CSV theo chunk (Spec §2)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from wa.data.loaders import iter_csv
from wa.data.schema import HAS_HEADER, SCHEMAS

META_LINES = [
    "c_1,m_2556,0,app_5052,started,400,400,1.56",
    "c_2,m_962,0,app_8125,started,800,800,3.13",
    "c_3,m_2556,10,app_66,started,400,400,1.56",
    "c_4,m_7,20,app_1,started,200,200,0.78",
    "c_5,m_962,30,app_2,started,100,100,0.39",
]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Ghi container_meta.csv (không header) vào thư mục tạm."""
    (tmp_path / "container_meta.csv").write_text("\n".join(META_LINES) + "\n", encoding="utf-8")
    (tmp_path / "machine_usage_bigger.csv").write_text(
        "machine_id,time_stamp,cpu_util_percent,mem_util_percent,mem_gps,mkpi,net_in,net_out,"
        "disk_io_percent\nm_1,0,10.0,50,,,1.0,1.0,2\nm_2,30,20.0,60,,,1.0,1.0,2\n",
        encoding="utf-8",
    )
    return tmp_path


def test_headerless_names(data_dir: Path) -> None:
    df = next(iter_csv("container_meta", data_dir))
    assert list(df.columns) == SCHEMAS["container_meta"]
    assert not HAS_HEADER["container_meta"]
    assert df.loc[0, "cpu_request"] == 400
    assert df.loc[0, "app_du"] == "app_5052"


def test_machine_filter(data_dir: Path) -> None:
    df = pd.concat(iter_csv("container_meta", data_dir, machines={"m_962", "m_7"}))
    assert set(df["machine_id"]) == {"m_962", "m_7"}
    assert len(df) == 3
    df2 = pd.concat(iter_csv("machine_usage_bigger", data_dir, machines={"m_2"}))
    assert df2["machine_id"].tolist() == ["m_2"]


def test_usecols(data_dir: Path) -> None:
    df = next(iter_csv("container_meta", data_dir, usecols=["container_id", "cpu_request"]))
    assert list(df.columns) == ["container_id", "cpu_request"]


def test_chunk_concat_equals_full(data_dir: Path) -> None:
    full = pd.concat(iter_csv("container_meta", data_dir, chunksize=1000), ignore_index=True)
    parts = list(iter_csv("container_meta", data_dir, chunksize=2))
    assert len(parts) == 3
    pd.testing.assert_frame_equal(pd.concat(parts, ignore_index=True), full)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="batch_task"):
        next(iter_csv("batch_task", tmp_path))


def test_unknown_name_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="foo"):
        next(iter_csv("foo", tmp_path))
