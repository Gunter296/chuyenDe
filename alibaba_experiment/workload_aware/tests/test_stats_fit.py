"""Test các bảng fit: rho_tau, GammaTable, q_cpu và file fit_tables.npz (Spec §5.2b, §5.3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wa.data.stats_fit import (
    GammaTable,
    fit_rho,
    load_fit_tables,
    q_cpu,
    save_fit_tables,
    select_fit,
)
from wa.data.survival import KaplanMeier


def _fit_df(rows: list[tuple[int, float, float]]) -> pd.DataFrame:
    """(task_type, r_cpu [%], cpu_avg [1/100 core])."""
    return pd.DataFrame(
        {
            "task_type": [r[0] for r in rows],
            "r_cpu": [r[1] for r in rows],
            "cpu_avg": [r[2] for r in rows],
        }
    )


def test_rho_pooled_fallback() -> None:
    # Type 1: 3 mẫu, tỉ số cpu_avg/plan_cpu = 0.5; type 2: 1 mẫu, tỉ số 2.0.
    # plan_cpu = r_cpu * 96 = 96 -> cpu_avg 48 cho tỉ số 0.5.
    df = _fit_df([(1, 1.0, 48.0), (1, 1.0, 48.0), (1, 1.0, 48.0), (2, 1.0, 192.0)])
    rho = fit_rho(df, min_count=3)
    assert rho[1] == pytest.approx(0.5)
    assert rho[-1] == pytest.approx(0.5)  # median(0.5, 0.5, 0.5, 2.0)
    assert rho[2] == pytest.approx(rho[-1])  # type thiếu mẫu -> pooled


def test_rho_ignores_invalid() -> None:
    df = _fit_df([(1, 1.0, 48.0), (1, 0.0, 10.0), (1, 1.0, np.nan)])
    rho = fit_rho(df, min_count=1)
    assert rho[1] == pytest.approx(0.5)


def test_gamma() -> None:
    g = GammaTable.from_requests(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(g.gamma(np.array([1.5])), [1.5 * 2 / 3])
    np.testing.assert_allclose(g.gamma(np.array([-1.0])), [0.0])
    np.testing.assert_allclose(g.gamma(np.array([0.0, 0.5, 2.0, 3.0])), [0.0, 0.5, 2 / 3, 0.0])


def test_gamma_arrays_ties() -> None:
    g = GammaTable.from_requests(np.array([1.0, 1.0, 2.0, 4.0]))
    gx, gp = g.arrays()
    np.testing.assert_array_equal(gx, [1.0, 2.0, 4.0])
    np.testing.assert_allclose(gp, [0.5, 0.25, 0.0])  # P(r > x) tại từng mốc
    np.testing.assert_allclose(g.gamma(np.array([1.0])), [0.5])


def test_q_cpu() -> None:
    assert q_cpu(_fit_df([(1, 0.5, 1.0), (1, 1.04, 1.0), (2, 1.04, 1.0)])) == pytest.approx(1.04)


def test_select_fit_no_future() -> None:
    inst = pd.DataFrame(
        {
            "start_time": [0, 100, 200, 900, 1000],
            "end_time": [50, 1200, 0, 950, 1100],
            "censored": [False, False, True, False, False],
        }
    )
    started = select_fit(inst, fit_end_s=1000, completed=False)
    assert started["start_time"].tolist() == [0, 100, 200, 900]
    done = select_fit(inst, fit_end_s=1000, completed=True)
    # cpu_avg chỉ biết khi instance đã xong trong fit -> bỏ instance kết thúc sau ranh giới
    # và instance censored.
    assert done["start_time"].tolist() == [0, 900]


def test_fit_tables_roundtrip(tmp_path: Path) -> None:
    km = KaplanMeier().fit(
        np.array([10.0, 20.0]), np.array([True, True]), np.array([1, 1]), min_count=1
    )
    gam = GammaTable.from_requests(np.array([1.0, 2.0]))
    path = tmp_path / "fit_tables.npz"
    save_fit_tables(path, km, {1: 0.5, -1: 0.8}, gam, 1.04, fit_end_s=1000)
    ft = load_fit_tables(path)
    np.testing.assert_array_equal(ft["km_times"], km.arrays()[0])
    np.testing.assert_array_equal(ft["km_lens"], km.arrays()[2])
    assert ft["rho"] == {1: 0.5, -1: 0.8}
    np.testing.assert_array_equal(ft["gamma_x"], gam.arrays()[0])
    assert ft["q_cpu"] == pytest.approx(1.04)
    assert ft["fit_end_s"] == 1000
