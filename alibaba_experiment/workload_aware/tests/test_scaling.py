"""Test scaler (Spec §3.3, §4.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wa.data.scaling import DeltaScaler, FeatureScaler


def _df() -> pd.DataFrame:
    return pd.DataFrame({"a": [0.0, 5.0, 10.0, 1000.0], "n": [0, 1, 3, 7], "oh": [0, 1, 0, 1]})


def test_scaler_fit_only_on_rows() -> None:
    df = _df()
    rows = np.array([True, True, True, False])  # giá trị 1000 nằm ngoài fit
    sc = FeatureScaler().fit(df, ["a"], [], rows)
    ref = FeatureScaler().fit(df.iloc[:3], ["a"], [], np.ones(3, dtype=bool))
    assert sc.to_json() == ref.to_json()
    out = sc.transform(df)
    assert out.loc[1, "a"] == pytest.approx(0.5)
    assert out.loc[3, "a"] > 1  # không clip
    assert sc.inverse("a", out["a"].to_numpy())[3] == pytest.approx(1000.0, rel=1e-6)


def test_scaler_log1p_and_untouched_cols() -> None:
    df = _df()
    sc = FeatureScaler().fit(df, ["n"], ["n"], np.ones(len(df), dtype=bool))
    out = sc.transform(df)
    assert out.loc[0, "n"] == 0.0
    assert out.loc[3, "n"] == pytest.approx(1.0, abs=1e-6)
    assert out["oh"].tolist() == df["oh"].tolist()  # one-hot/mask không scale
    assert sc.inverse("n", out["n"].to_numpy()) == pytest.approx(df["n"].to_numpy(), abs=1e-6)


def test_scaler_constant_feature() -> None:
    df = pd.DataFrame({"c": [4.0, 4.0, 4.0]})
    sc = FeatureScaler().fit(df, ["c"], [], np.ones(3, dtype=bool))
    out = sc.transform(df)
    assert np.isfinite(out["c"]).all() and (out["c"] == 0).all()
    assert sc.inverse("c", out["c"].to_numpy()) == pytest.approx([4.0] * 3)


def test_scaler_json_roundtrip() -> None:
    df = _df()
    sc = FeatureScaler().fit(df, ["a", "n"], ["n"], np.ones(len(df), dtype=bool))
    sc2 = FeatureScaler.from_json(sc.to_json())
    pd.testing.assert_frame_equal(sc.transform(df), sc2.transform(df))


def test_scaler_errors() -> None:
    df = _df()
    with pytest.raises(ValueError):
        FeatureScaler().fit(df, ["zzz"], [], np.ones(len(df), dtype=bool))
    with pytest.raises(ValueError):
        FeatureScaler().fit(df, ["a"], [], np.zeros(len(df), dtype=bool))
    with pytest.raises(ValueError):
        FeatureScaler().transform(df)


def test_delta_scaler_roundtrip() -> None:
    rng = np.random.default_rng(0)
    delta = rng.normal(2.0, 5.0, size=(200, 3, 2))
    valid = rng.random((200, 3)) > 0.2
    delta[~valid] = 1e6  # mẫu không hợp lệ không được ảnh hưởng mu/sigma
    sc = DeltaScaler().fit(delta, valid)
    assert sc.mu.shape == (3, 2) and sc.sigma.shape == (3, 2)
    assert abs(sc.mu[0, 0] - 2.0) < 1.5 and abs(sc.sigma[0, 0] - 5.0) < 1.5
    z = sc.transform(delta[valid[:, 0]])
    assert np.allclose(sc.inverse(z), delta[valid[:, 0]], atol=1e-6)
    sc2 = DeltaScaler.from_json(sc.to_json())
    assert np.allclose(sc2.mu, sc.mu) and np.allclose(sc2.sigma, sc.sigma)


def test_delta_scaler_no_valid_raises() -> None:
    with pytest.raises(ValueError):
        DeltaScaler().fit(np.zeros((4, 3, 2)), np.zeros((4, 3), dtype=bool))
