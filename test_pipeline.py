"""Runs on synthetic data, so CI needs no downloads: python -m pytest -q"""
import numpy as np
import pandas as pd

from data import build
from study import FWD, TARGETS, HistMean, clark_west, forecast, r2_oos, train_rows, variants

from sklearn.linear_model import LinearRegression


def flat_curve(level=4.0, months=60):
    idx = pd.period_range("2000-01", periods=months, freq="M")
    return pd.DataFrame(level, index=idx, columns=[float(m) for m in range(1, 21)])


def test_flat_constant_curve_has_zero_excess_return():
    p = build(flat_curve())
    assert np.allclose(p[[f"f{n}" for n in range(1, 11)]], 4.0)  # flat spot curve -> flat forwards
    assert np.allclose(p["rx10"].dropna(), 0.0, atol=1e-10)  # nothing to earn over the 1y rate
    assert p["rx10"].tail(12).isna().all()  # last year's returns are not realised yet


def test_rising_yields_give_negative_excess_returns():
    y = flat_curve()
    y.iloc[12:] += 1.0  # every yield jumps 1pp after a year
    rx10 = build(y)["rx10"]
    assert rx10.iloc[0] < -8  # ~9-year duration x 1pp
    assert abs(rx10.iloc[12]) < 1e-10


def synthetic_panel(n=360, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1971-01-31", periods=n, freq="ME")
    p = pd.DataFrame(rng.normal(size=(n, len(FWD))), index=idx, columns=FWD)
    for t in TARGETS:
        p[t] = p["f1"] - p["f5"] + rng.normal(size=n)
    return p


def test_training_rows_stop_12_months_before_the_refit():
    p = synthetic_panel()
    refit = pd.Timestamp("1990-12-31")
    X, _ = train_rows(p, refit, FWD)
    assert len(X) == len(p.loc[:"1989-12-31"])


def test_no_look_ahead_future_targets_do_not_change_forecasts():
    """Scramble every return that was not yet realised when the 1990 models were fitted.
    The 1990 forecasts must not move."""
    p = synthetic_panel()
    specs = {"ols": (FWD, LinearRegression), "mean": (FWD, HistMean)}
    a = forecast(p, specs, 1990, 1990)
    q = p.copy()
    q.loc["1990-01-01":, TARGETS] = 999.0
    b = forecast(q, specs, 1990, 1990)
    for k in specs:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_metrics():
    y = pd.Series(np.arange(10.0))
    assert r2_oos(y, y, y * 0 + y.mean()) == 1.0
    noise = np.random.default_rng(1).normal(size=200)
    y = pd.Series(noise + np.linspace(0, 5, 200))
    good, bench = pd.Series(np.linspace(0, 5, 200)), pd.Series(np.full(200, y.mean()))
    assert clark_west(y, good, bench) > 1.645


def test_regime_window_and_remedies():
    p = synthetic_panel()
    X, _ = train_rows(p, pd.Timestamp("1990-12-31"), FWD, "1985-01")
    assert len(X) == len(p.loc["1985-01":"1989-12-31"])
    f = pd.DataFrame({"a": [-2.0, 4.0]})
    v = variants({"mean": f * 0 + 2, "m": f})
    assert v["ct"]["m"]["a"].tolist() == [0, 4]
    assert v["shrink"]["m"]["a"].tolist() == [0, 3]
    assert v["ct+shrink"]["m"]["a"].tolist() == [1, 3]


def test_every_model_trains_on_the_same_months():
    p = synthetic_panel()
    p["m_rpi"] = 1.0
    p.loc[:"1972-12-31", "m_rpi"] = np.nan  # a macro series that starts later
    refit = pd.Timestamp("1990-12-31")
    assert len(train_rows(p, refit, FWD)[0]) == len(train_rows(p, refit, FWD + ["m_rpi"])[0])
