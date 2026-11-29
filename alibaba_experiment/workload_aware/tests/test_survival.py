"""Test Kaplan–Meier có censoring và overlap kỳ vọng c_{i,b} (Spec §5.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wa.data.survival import KaplanMeier, expected_overlap_ref, fit_survival_inputs


def _km(durations: list[float], observed: list[bool], groups: list[int] | None = None, **kw):
    g = np.zeros(len(durations), dtype=np.int64) if groups is None else np.asarray(groups)
    return KaplanMeier().fit(
        np.asarray(durations, dtype=float), np.asarray(observed), g, min_count=kw.get("mc", 1)
    )


def test_km_no_censor() -> None:
    km = _km([10, 20, 30], [True, True, True])
    assert km.S(0, 15) == pytest.approx(2 / 3)
    assert km.S(0, 5) == pytest.approx(1.0)
    assert km.S(0, 10) == pytest.approx(2 / 3)  # S(x) = P(D > x): bước tại x = 10
    assert km.S(0, 30) == pytest.approx(0.0)


def test_km_censoring() -> None:
    km = _km([10, 20, 30], [True, False, True])
    assert km.S(0, 25) == pytest.approx(2 / 3)
    assert km.S(0, 30) == pytest.approx(0.0)


def test_km_zero_duration() -> None:
    km = _km([0, 10], [True, True])
    assert km.S(0, 0) == pytest.approx(0.5)


def test_km_pooled_fallback() -> None:
    # Group 1 có 3 mẫu (đủ min_count=3), group 2 chỉ 1 mẫu -> dùng bảng pooled.
    km = KaplanMeier().fit(
        np.array([10.0, 10.0, 10.0, 40.0]),
        np.array([True, True, True, True]),
        np.array([1, 1, 1, 2]),
        min_count=3,
    )
    times, surv, lens = km.arrays()
    g = times.shape[0]
    assert surv.shape == times.shape and lens.shape == (g,)
    assert km.row(2) == g - 1
    assert km.row(1) == 1
    assert km.row(99) == g - 1  # type chưa thấy -> pooled
    assert km.S(1, 20) == pytest.approx(0.0)
    assert km.S(2, 20) == pytest.approx(0.25)  # pooled: 1 trong 4 còn chạy sau 20 s
    # Hàng của group thiếu mẫu là bản sao pooled, để numba tra trực tiếp theo task_type.
    np.testing.assert_array_equal(surv[2], surv[g - 1])
    np.testing.assert_array_equal(times[2], times[g - 1])


def test_censor_at_fit_end() -> None:
    fit_end_s = 1000
    inst = pd.DataFrame(
        {
            "start_time": [100, 200, 300, 2000],
            "end_time": [fit_end_s + 50, 0, 400, 2100],
            "task_type": [1, 2, 3, 4],
        }
    )
    d, obs, grp = fit_survival_inputs(inst, fit_end_s)
    assert len(d) == 3  # instance bắt đầu sau fit_end bị bỏ
    assert d[0] == fit_end_s - 100 and not obs[0]
    assert d[1] == fit_end_s - 200 and not obs[1]  # end = 0 -> censored tại ranh giới fit
    assert d[2] == 100 and obs[2]
    np.testing.assert_array_equal(grp, [1, 2, 3])


def test_expected_overlap_full_bin() -> None:
    times, surv = np.array([], dtype=float), np.array([], dtype=float)  # S ≡ 1
    assert expected_overlap_ref(times, surv, 0.0, 0.0, 300.0, 600.0) == pytest.approx(1.0)
    assert expected_overlap_ref(times, surv, 50.0, 300.0, 300.0, 600.0) == pytest.approx(1.0)
    # t giữa bin: chỉ phần còn lại của bin.
    assert expected_overlap_ref(times, surv, 0.0, 450.0, 300.0, 600.0) == pytest.approx(0.5)


def test_expected_overlap_short() -> None:
    km = _km([10.0] * 5, [True] * 5)
    times, surv, lens = km.arrays()
    r = km.row(0)
    c = expected_overlap_ref(times[r], surv[r], 0.0, 300.0, 300.0, 600.0)
    assert c == pytest.approx(10 / 300)


def test_expected_overlap_conditional() -> None:
    # Duration 100 hoặc 400 (đều nhau). Đã chạy 200 s -> chắc chắn là loại 400, còn 200 s.
    km = _km([100.0, 400.0], [True, True])
    times, surv, _ = km.arrays()
    r = km.row(0)
    assert expected_overlap_ref(times[r], surv[r], 200.0, 300.0, 300.0, 600.0) == pytest.approx(
        200 / 300
    )
    # Bin sau: không còn chạy.
    assert expected_overlap_ref(times[r], surv[r], 200.0, 300.0, 600.0, 900.0) == 0.0


def test_expected_overlap_s_zero() -> None:
    km = _km([10.0, 20.0], [True, True])
    times, surv, _ = km.arrays()
    r = km.row(0)
    # elapsed > duration lớn nhất -> S(e) = 0 -> tỉ số đặt bằng 1 (coi như còn chạy cả bin).
    assert expected_overlap_ref(times[r], surv[r], 50.0, 300.0, 300.0, 600.0) == pytest.approx(1.0)
    assert expected_overlap_ref(times[r], surv[r], 50.0, 300.0, 600.0, 900.0) == pytest.approx(1.0)


def test_expected_overlap_padded_row_matches() -> None:
    # Hàng được pad (inf) cho group ngắn phải cho cùng kết quả như hàng không pad.
    km = KaplanMeier().fit(
        np.array([10.0, 20.0, 30.0, 5.0]),
        np.array([True, True, True, True]),
        np.array([1, 1, 1, 2]),
        min_count=1,
    )
    times, surv, lens = km.arrays()
    r = km.row(2)
    padded = expected_overlap_ref(times[r], surv[r], 0.0, 0.0, 0.0, 300.0)
    exact = expected_overlap_ref(times[r, : lens[r]], surv[r, : lens[r]], 0.0, 0.0, 0.0, 300.0)
    assert padded == pytest.approx(exact) == pytest.approx(5 / 300)


def test_expected_overlap_zero_atom_new_arrival() -> None:
    # M2: instance mới (e = 0) dùng mẫu số 1 = S(0⁻), không điều kiện D > 0.
    # durations {0, 0, 10, 10}: E[ov]/300 = (0 + 0 + 10 + 10) / 4 / 300 = 5/300 ≈ 0.0167.
    km = _km([0.0, 0.0, 10.0, 10.0], [True] * 4)
    times, surv, _ = km.arrays()
    r = km.row(0)
    c = expected_overlap_ref(times[r], surv[r], 0.0, 0.0, 0.0, 300.0)
    assert c == pytest.approx(5 / 300)
    # Instance đang chạy (e > 0) vẫn điều kiện theo S(e): đã chạy 5 s -> chắc là loại 10 s.
    c_run = expected_overlap_ref(times[r], surv[r], 5.0, 0.0, 0.0, 300.0)
    assert c_run == pytest.approx(5 / 300)
