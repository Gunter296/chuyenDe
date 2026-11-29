"""Test join instance–task, overlap và InstAgg (Spec §4.1, §4.2, §6.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wa.data.workload import build_instagg, join_tasks, overlap_seconds


def _inst(rows: list[tuple[str, str, int, int, int]], machine: str = "m_1") -> pd.DataFrame:
    """Dựng batch_instance tổng hợp: (job, task, task_type, start, end)."""
    return pd.DataFrame(
        {
            "job_name": [r[0] for r in rows],
            "task_name": [r[1] for r in rows],
            "task_type": [r[2] for r in rows],
            "start_time": [r[3] for r in rows],
            "end_time": [r[4] for r in rows],
            "machine_id": machine,
            "cpu_avg": 50.0,
            "mem_avg": 0.1,
        }
    )


def _task(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """Dựng batch_task tổng hợp: (job, task, plan_cpu, plan_mem)."""
    return pd.DataFrame(
        {
            "job_name": [r[0] for r in rows],
            "task_name": [r[1] for r in rows],
            "instance_num": 1,
            "plan_cpu": [r[2] for r in rows],
            "plan_mem": [r[3] for r in rows],
        }
    )


@pytest.mark.parametrize(("k", "expected"), [(0, 50), (1, 300), (2, 10), (3, 0)])
def test_overlap_seconds(k: int, expected: int) -> None:
    out = overlap_seconds(np.array([250]), np.array([610]), k)
    np.testing.assert_array_equal(out, [expected])


def test_overlap_zero_duration() -> None:
    out = overlap_seconds(np.array([400, 400]), np.array([400, 400]), 1)
    np.testing.assert_array_equal(out, [0, 0])


def test_join_units() -> None:
    inst = _inst(
        [
            ("j_1", "M1", 1, 0, 10),
            ("j_1", "M2", 1, 0, 10),
            ("j_2", "M1", 1, 0, 10),
            ("j_3", "R1", 1, 0, 10),
        ]
    )
    task = _task(
        [
            ("j_1", "M1", 96.0, 0.5),
            ("j_1", "M2", 192.0, 0.3),
            ("j_2", "M1", 288.0, 0.7),
            ("j_3", "R1", np.nan, np.nan),
        ]
    )
    out = join_tasks(inst, task)
    assert len(out) == 4
    assert out.loc[0, "r_cpu"] == pytest.approx(1.0)
    assert out.loc[0, "r_mem"] == pytest.approx(0.5)
    # plan rỗng -> median theo task_type 1 trên các instance có plan: median(96, 192, 288) = 192
    assert out.loc[3, "r_cpu"] == pytest.approx(192.0 / 96)
    assert out.loc[3, "r_mem"] == pytest.approx(0.5)


def test_join_missing_task_filled() -> None:
    inst = _inst([("j_1", "M1", 2, 0, 10), ("j_9", "X", 2, 0, 10)])
    task = _task([("j_1", "M1", 96.0, 0.4)])
    out = join_tasks(inst, task)
    assert out.loc[1, "r_cpu"] == pytest.approx(1.0)
    assert out.loc[1, "r_mem"] == pytest.approx(0.4)


def test_join_negative_duration_raises() -> None:
    inst = _inst([("j_1", "M1", 1, 100, 50)])
    task = _task([("j_1", "M1", 96.0, 0.4)])
    with pytest.raises(ValueError, match="end_time"):
        join_tasks(inst, task)


def test_censored_and_zero_duration() -> None:
    inst = _inst([("j_1", "M1", 1, 100, 0), ("j_1", "M1", 1, 400, 400), ("j_1", "M1", 1, 0, 50)])
    task = _task([("j_1", "M1", 96.0, 0.4)])
    out = join_tasks(inst, task)
    assert out["censored"].tolist() == [True, False, False]
    assert np.isnan(out.loc[0, "duration"])
    assert out.loc[1, "duration"] == 0
    assert out.loc[2, "duration"] == 50

    agg = build_instagg(out, n_bins=4, trace_end_s=1200)
    assert (agg[["n_run", "n_new", "sum_r_cpu", "sum_r_mem", "mean_elapsed"]] >= 0).all().all()
    # Censored coi như chạy tới trace_end_s = 1200: đang chạy ở cuối bin 0, 1, 2; cuối bin 3
    # (t = 1200) không còn chạy nên không có ở bin 3.
    assert set(agg["k"]) == {0, 1, 2}
    b1 = agg[agg["k"] == 1].iloc[0]
    # Bin 1 [300, 600): instance end = start = 400 là n_new nhưng không chạy ở cuối bin.
    assert b1["n_new"] == 1
    assert b1["n_run"] == 1  # chỉ instance censored
    # Instance end = start không làm tăng n_run ở đâu cả.
    assert agg["n_run"].max() == 1


def test_instagg_no_future() -> None:
    inst = _inst([("j_1", "M1", 1, 250, 610), ("j_1", "M1", 1, 600, 700)])
    task = _task([("j_1", "M1", 96.0, 0.4)])
    agg = build_instagg(join_tasks(inst, task), n_bins=4, trace_end_s=1200)
    b0 = agg[agg["k"] == 0].iloc[0]
    assert b0["n_new"] == 1 and b0["n_run"] == 1  # start 600 >= 300 không xuất hiện ở bin 0
    assert b0["sum_r_cpu"] == pytest.approx(1.0)
    assert b0["mean_elapsed"] == pytest.approx(300 - 250)
    b1 = agg[agg["k"] == 1].iloc[0]
    assert b1["n_new"] == 0 and b1["n_run"] == 1  # 250–610 vẫn chạy ở cuối bin 1 (600)
    b2 = agg[agg["k"] == 2].iloc[0]
    assert b2["n_new"] == 1 and b2["n_run"] == 0  # 250–610 đã xong trước 900; 600–700 mới
    assert set(agg["k"]) == {0, 1, 2}


def test_instagg_columns_and_groups() -> None:
    inst = pd.concat(
        [_inst([("j_1", "M1", 3, 10, 20)], "m_1"), _inst([("j_1", "M1", 3, 30, 40)], "m_2")],
        ignore_index=True,
    )
    task = _task([("j_1", "M1", 96.0, 0.4)])
    agg = build_instagg(join_tasks(inst, task), n_bins=2, trace_end_s=600)
    expected = [
        "k", "machine_id", "job_name", "task_name",
        "n_run", "n_new", "sum_r_cpu", "sum_r_mem", "mean_elapsed", "task_type",
    ]  # fmt: skip
    assert list(agg.columns) == expected
    assert len(agg) == 2
    assert set(agg["task_type"]) == {3}


def test_join_median_fit_only() -> None:
    # M1: median điền plan rỗng chỉ tính trên instance có start < fit_end_s.
    fit_end_s = 1000
    inst = _inst(
        [
            ("j_1", "M1", 1, 0, 10),  # type 1, trong fit, plan 96
            ("j_2", "M1", 1, 5000, 5010),  # type 1, sau fit, plan 960 -> không được dùng
            ("j_3", "M1", 1, 20, 30),  # type 1, plan rỗng
            ("j_4", "M1", 2, 6000, 6010),  # type 2: plan duy nhất ở sau fit
            ("j_5", "M1", 2, 40, 50),  # type 2, plan rỗng -> median chung của fit
            ("j_6", "M1", 3, 60, 70),  # type 3, trong fit, plan 288
        ]
    )
    task = _task(
        [
            ("j_1", "M1", 96.0, 0.2),
            ("j_2", "M1", 960.0, 0.9),
            ("j_3", "M1", np.nan, np.nan),
            ("j_4", "M1", 9600.0, 0.99),
            ("j_5", "M1", np.nan, np.nan),
            ("j_6", "M1", 288.0, 0.4),
        ]
    )
    out = join_tasks(inst, task, fit_end_s=fit_end_s)
    assert out.loc[2, "r_cpu"] == pytest.approx(96.0 / 96)
    assert out.loc[2, "r_mem"] == pytest.approx(0.2)
    # Type 2 không có plan nào trong fit -> median chung của fit: median(96, 288) = 192.
    assert out.loc[4, "r_cpu"] == pytest.approx(192.0 / 96)
    assert out.loc[4, "r_mem"] == pytest.approx(0.3)
    # Plan thật sau fit giữ nguyên, chỉ không tham gia median.
    assert out.loc[1, "r_cpu"] == pytest.approx(10.0)
