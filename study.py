"""Out-of-sample forecasts of one-year gilt excess returns, tests and economic value.
Reads data/panel.parquet (run data.py first). Writes reports/.

Design
- Models are refitted every December and used for the next 12 months, with three training
  windows: expanding (all data since 1971), rolling (the last 15 years) and inflation
  targeting only (rows from October 1992). The last two are there because the forward-rate
  relationship changed with the monetary regime.
- A return from month t is only realised at t+12, so a model fitted at the end of month T
  only trains on rows t <= T-12. `train_rows` enforces this and test_pipeline.py checks it.
- Every model sees exactly the same training rows (months where every feature in every set
  exists) and is scored on the same forecast months.
- Choices are judged on forecasts made up to 2013; forecasts made from 2014 are a holdout.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from joblib import Parallel, delayed
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import MATS, H

REP = Path("reports")
TARGETS = [f"rx{n}" for n in MATS] + ["rx_avg"]
FWD = [f"f{n}" for n in range(1, 11)]
MACRO = ["m_rpi", "m_unemp", "m_ip"]
US = ["us_gs1", "us_gs3", "us_gs5", "us_gs7", "us_gs10", "us_slope"]
ALL = FWD + MACRO + US
SETS = {"curve": FWD, "curve+macro": FWD + MACRO, "curve+macro+us": FWD + MACRO + US}
FIRST_YEAR = 1990  # first forecast year; the training window starts in 1971
GAMMA = 5  # risk aversion of the mean-variance investor
COST = 0.05  # % of position, each way (gilt futures/cash bid-ask is a few bp; this is conservative)
NW_LAGS = H  # overlapping 12-month returns -> autocorrelated errors up to lag 11
# training window: None = expanding, int = last N months, str = only rows from that date (one regime)
WINDOWS = {"expanding": None, "rolling15": 180, "post1992": "1992-10"}
FIRST = {"post1992": 2000}  # the inflation-targeting window needs a few years of data first
DESIGN_END, HOLDOUT = "2013-12-31", "2014-01"  # forecasts made from 2014 (realised 2015-25) are scored once
VAL = 60  # months held out (after a 12-month gap) to pick the neural net's penalty


class HistMean:
    def fit(self, X, Y):
        self.mu = Y.mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mu, (len(X), 1))


def scaled(model):
    """Standardise inputs and targets (rx15 is ten times as volatile as rx2)."""
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), model), transformer=StandardScaler())


def mlp(alpha, seed):
    return scaled(MLPRegressor((8,), alpha=alpha, solver="lbfgs", max_iter=1000, random_state=seed))


class NNEnsemble:
    """Average of small MLPs with different seeds (Bianchi, Buchner and Tamoni 2021 also average
    over seeds). The L2 penalty is picked on the last VAL months of the training rows, separated
    from the fitting rows by a 12-month gap so overlapping returns do not leak."""

    ALPHAS = (0.3, 3.0, 30.0)

    def __init__(self, seeds=3):
        self.seeds = seeds

    def fit(self, X, Y):
        fit_end = len(X) - VAL - H
        if fit_end > 60:
            err = {a: ((mlp(a, 0).fit(X[:fit_end], Y[:fit_end]).predict(X[-VAL:]) - Y[-VAL:]) / Y.std(0)) ** 2
                   for a in self.ALPHAS}
            self.alpha = min(err, key=lambda a: err[a].mean())
        else:
            self.alpha = self.ALPHAS[1]
        self.ms = [mlp(self.alpha, s).fit(X, Y) for s in range(self.seeds)]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.ms], axis=0)


def models():
    """name -> (feature list, factory). The first three are the classic benchmarks."""
    out = {
        "mean": (FWD, HistMean),
        "cp": (FWD[:5], lambda: LinearRegression()),  # Cochrane-Piazzesi (2005): f1..f5
        "pc3": (FWD, lambda: make_pipeline(StandardScaler(), PCA(3), LinearRegression())),  # level, slope, curvature
    }
    for tag, cols in SETS.items():
        out[f"lasso[{tag}]"] = (cols, lambda: scaled(MultiOutputRegressor(
            LassoCV(cv=TimeSeriesSplit(5, gap=H), n_alphas=30, max_iter=20000))))
        out[f"rf[{tag}]"] = (cols, lambda: scaled(RandomForestRegressor(
            300, min_samples_leaf=10, max_features=0.33, random_state=0, n_jobs=1)))
        out[f"nn[{tag}]"] = (cols, lambda: NNEnsemble())
    return out


def train_rows(panel, refit_end, cols, window=None):
    """Rows usable for a model fitted at the end of month `refit_end`: the target has to be
    realised by then, i.e. t + 12 months <= refit_end. `window` keeps only the last N months,
    or only rows from a date when it is a string."""
    cutoff = refit_end - pd.DateOffset(months=H)
    need = [c for c in ALL if c in panel] + TARGETS  # same rows for every model
    d = panel.loc[:cutoff, need].dropna()
    if isinstance(window, str):
        d = d.loc[window:]
    elif window:
        d = d.loc[cutoff - pd.DateOffset(months=window - 1):]
    return d[cols].values, d[TARGETS].values


def run_one(panel, cols, make, first_year, last_year, window):
    rows = []
    for year in range(first_year, last_year + 1):
        X, Y = train_rows(panel, pd.Timestamp(f"{year - 1}-12-31"), cols, window)
        m = make().fit(X, Y)
        test = panel.loc[str(year), [c for c in ALL if c in panel]].dropna()[cols]
        if len(test):
            rows.append(pd.DataFrame(m.predict(test.values), index=test.index, columns=TARGETS))
    return pd.concat(rows)


def cached_run(cache, name, *args):
    """run_one, saved per model so a crash or kill only loses the model in progress."""
    if cache is None:
        return run_one(*args)
    f = cache / (name.replace("[", "_").replace("]", "").replace("+", "_") + ".parquet")
    if f.exists():
        return pd.read_parquet(f)
    out = run_one(*args)
    out.to_parquet(f)
    print(f"  done {name}", flush=True)
    return out


def forecast(panel, specs, first_year=FIRST_YEAR, last_year=None, window=None, n_jobs=1, cache=None):
    last_year = last_year or panel.index.max().year
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=n_jobs)(delayed(cached_run)(cache, name, panel, cols, make, first_year, last_year, window)
                                  for name, (cols, make) in specs.items())
    out = dict(zip(specs, res))
    # forecast combination (Rapach, Strauss and Zhou 2010): equal-weight average of the
    # linear and tree models, the simplest guard against picking the wrong model
    parts = [k for k in out if k != "mean" and not k.startswith("nn")]
    if len(parts) > 1:
        out["combo"] = sum(out[k] for k in parts) / len(parts)
    return out


def nw_tstat(x, lags=NW_LAGS):
    r = sm.OLS(np.asarray(x, float), np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params[0], r.tvalues[0]


def r2_oos(y, f, f0):
    return 1 - ((y - f) ** 2).sum() / ((y - f0) ** 2).sum()


def clark_west(y, f, f0):
    """Clark and West (2007): is the larger model's MSPE significantly below the benchmark's?
    One-sided, HAC errors. Returns the t-statistic (>1.645 = significant at 5%)."""
    adj = (y - f0) ** 2 - ((y - f) ** 2 - (f0 - f) ** 2)
    return nw_tstat(adj)[1]


def diebold_mariano(y, fa, fb):
    """t-stat of mean(loss_b - loss_a); positive = model a has the lower squared error."""
    return nw_tstat((y - fb) ** 2 - (y - fa) ** 2)[1]


def evaluate(panel, fc, start=None, end=None):
    rows = []
    idx = fc["mean"].index
    for name, f in fc.items():
        idx = idx.intersection(f.index)
    idx = idx[panel.loc[idx, TARGETS].notna().all(axis=1)]
    idx = idx[(idx >= pd.Timestamp(start or idx.min())) & (idx <= pd.Timestamp(end or idx.max()))]
    for name, f in fc.items():
        if name == "mean":
            continue
        for t in TARGETS:
            y, a, b = panel.loc[idx, t], f.loc[idx, t], fc["mean"].loc[idx, t]
            rows.append({"model": name, "target": t, "r2_oos": 100 * r2_oos(y, a, b),
                         "cw_t": clark_west(y, a, b), "n": len(idx)})
    return pd.DataFrame(rows), idx


def economic_value(panel, fc, idx, target="rx_avg"):
    """A mean-variance investor in the equal-weight gilt portfolio (2-15 years) sets
    w = forecast / (gamma * variance), with the variance taken from the last 10 years
    of realised returns that were known at the time. Weights capped to [-1, 2].
    Each month opens a 12-month position that closes a year later, so the new position nets
    against the one maturing: cost is paid on |w_t - w_t-12|, not twice the full position."""
    rx = panel[target]
    known_var = pd.Series({t: rx.loc[:t - pd.DateOffset(months=H)].tail(120).var() for t in idx})
    res = []
    for name, f in fc.items():
        w = (100 * f.loc[idx, target] / (GAMMA * known_var)).clip(-1, 2)  # returns in %, so x100
        gross = w * rx.loc[idx]
        net = gross - COST * (w - w.shift(H)).abs().fillna(w.abs())
        cer = lambda r: r.mean() - GAMMA / 2 * r.var() / 100  # returns in %, so var in %^2 -> /100
        res.append({"model": name, "mean_w": w.mean(), "ret": gross.mean(), "vol": gross.std(),
                    "sharpe": gross.mean() / gross.std(), "cer": cer(gross), "cer_net": cer(net)})
    out = pd.DataFrame(res).set_index("model")
    out["dcer_net_bp"] = 100 * (out["cer_net"] - out.loc["mean", "cer_net"])
    return out


def in_sample_cp(panel):
    """Full-sample Cochrane-Piazzesi regression of the average excess return on f1..f5."""
    d = panel[FWD[:5] + ["rx_avg"]].dropna()
    r = sm.OLS(d["rx_avg"], sm.add_constant(d[FWD[:5]])).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
    return r


def plots(panel, fc, best, tag):
    REP.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    idx = fc["mean"].index
    ax.plot(panel.loc[idx, "rx_avg"], color="#999", lw=1, label="realised")
    for name, c in [("mean", "#444"), ("cp", "#1f77b4"), (best, "#d62728")]:
        ax.plot(fc[name]["rx_avg"], color=c, lw=1.4, label=name)
    ax.axvspan(pd.Timestamp("2021-12-31"), pd.Timestamp("2022-12-31"), color="#f2c14e", alpha=0.3,
               label="2022 (forecast made a year before the realised return)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("one-year excess return, %")
    ax.set_title(f"Average gilt excess return (2-15y), {tag} window: forecast at t vs next 12 months")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(REP / f"forecasts_{tag}.png", dpi=150)

    r = in_sample_cp(panel)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(range(1, 6), r.params[FWD[:5]], yerr=1.96 * r.bse[FWD[:5]], color="#1f77b4", capsize=3)
    ax.set_xlabel("forward rate maturity (years)")
    ax.set_ylabel("coefficient")
    ax.set_title("Cochrane-Piazzesi forward-rate factor, UK 1971-2025")
    ax.axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig.savefig(REP / "cp_coefficients.png", dpi=150)


def table(df, floatfmt=2):
    return df.round(floatfmt).to_markdown()


def regime_table(panel):
    """In-sample R² of the forward-rate regression within each UK monetary regime."""
    regimes = {"1971-2025 (pooled)": ("1971", "2025"), "1971-1992 (pre inflation targeting)": ("1971", "1992-09"),
               "1992-2025 (inflation targeting)": ("1992-10", "2025"),
               "1997-2025 (BoE independence)": ("1997-05", "2025")}
    rows = {}
    for k, (a, b) in regimes.items():
        d = panel.loc[a:b, FWD[:5] + ["rx_avg"]].dropna()
        r = sm.OLS(d["rx_avg"], sm.add_constant(d[FWD[:5]])).fit()
        rows[k] = {"r2_%": 100 * r.rsquared, "n_months": int(r.nobs),
                   **{f"b_{c}": r.params[c] for c in FWD[:5]}}
    return pd.DataFrame(rows).T


def rolling_r2_plot(panel, window=180):
    d = panel[FWD[:5] + ["rx_avg"]].dropna()
    r2 = pd.Series({d.index[i]: sm.OLS(d["rx_avg"].iloc[i - window:i],
                                       sm.add_constant(d[FWD[:5]].iloc[i - window:i])).fit().rsquared
                    for i in range(window, len(d))})
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(100 * r2, color="#1f77b4")
    ax.axhline(100 * sm.OLS(d["rx_avg"], sm.add_constant(d[FWD[:5]])).fit().rsquared, color="#d62728", ls="--",
               label="one regression on all years")
    for x, lab in [("1992-10-08", "inflation targeting"), ("1997-05-06", "BoE independence")]:
        ax.axvline(pd.Timestamp(x), color="#999", lw=0.8)
        ax.text(pd.Timestamp(x), 2, " " + lab, fontsize=7, rotation=90, va="bottom")
    ax.set_ylabel("R², %")
    ax.set_title("Forward rates explain a lot within any 15-year window, little when the regimes are pooled")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REP / "rolling_r2.png", dpi=150)


def report_window(panel, fc, tag):
    full, idx = evaluate(panel, fc)
    r2 = full.pivot(index="model", columns="target", values="r2_oos")[TARGETS]
    cw = full.pivot(index="model", columns="target", values="cw_t")[TARGETS]
    order = r2["rx_avg"].sort_values(ascending=False).index
    periods = {"1990-2007": ("1990", "2007-12-31"), "2008-2021 (QE, low rates)": ("2008", "2021-12-31"),
               "2022-2025 (inflation, LDI)": ("2022", None)}
    sub = pd.DataFrame({k: evaluate(panel, fc, *v)[0].query("target=='rx_avg'").set_index("model")["r2_oos"]
                        for k, v in periods.items()})
    dm = pd.Series({m: diebold_mariano(panel.loc[idx, "rx_avg"], fc[m].loc[idx, "rx_avg"],
                                       fc["cp"].loc[idx, "rx_avg"]) for m in fc if m not in ("mean", "cp")})
    ev = economic_value(panel, fc, idx)
    plots(panel, fc, order[0], tag)
    md = [f"## {tag} training window\n\nForecast months: {idx.min():%b %Y} to {idx.max():%b %Y} "
          f"({len(idx)} months, overlapping one-year returns). Benchmark: the historical mean over the same window.\n",
          "### Out-of-sample R² (%), by maturity\n\nPositive = beats the historical mean.\n", table(r2.loc[order]),
          "\n### Clark-West t-statistics (one-sided, Newey-West 12 lags)\n\nAbove 1.645 = significantly "
          "better than the historical mean at 5%.\n", table(cw.loc[order]),
          "\n### Out-of-sample R² (%) for the average return, by period\n", table(sub.loc[order]),
          "\n### Diebold-Mariano vs Cochrane-Piazzesi (average return)\n\nPositive = lower squared error than "
          "the linear forward-rate model; |t| > 1.96 is significant.\n",
          table(dm.loc[[m for m in order if m in dm.index]].to_frame("dm_t")),
          f"\n### Economic value (mean-variance investor, gamma = {GAMMA}, cost {COST}% each way)\n\n"
          "Returns, volatility and certainty-equivalent return (CER) in % per year. `dcer_net_bp` = gain over "
          "the historical-mean investor after costs, in basis points per year.\n",
          table(ev.loc[["mean"] + [m for m in order]])]
    return "\n".join(md)


def variants(fc):
    """Two standard remedies for noisy return forecasts, applied to every model:
    ct = Campbell and Thompson (2008): a risk premium forecast below zero is set to zero.
    shrink = half the model, half the historical mean (Rapach, Strauss and Zhou 2010)."""
    mu = fc["mean"]
    return {"raw": fc,
            "ct": {k: f.clip(lower=0) for k, f in fc.items()},
            "shrink": {k: (f + mu) / 2 for k, f in fc.items()},
            "ct+shrink": {k: (f.clip(lower=0) + mu) / 2 for k, f in fc.items()}}


def remedies_table(panel, fc):
    """Average-return R², Clark-West t and economic value for each remedy, in the design period
    and in the holdout (forecasts made from 2014, scored once)."""
    out = {}
    for v, vfc in variants(fc).items():
        for part, (a, b) in {"design": (None, DESIGN_END), "holdout": (HOLDOUT, None)}.items():
            ev, idx = evaluate(panel, vfc, a, b)
            ev = ev.query("target=='rx_avg'").set_index("model")
            econ = economic_value(panel, vfc, idx)["dcer_net_bp"]
            out[(part, v, "r2")] = ev["r2_oos"]
            out[(part, v, "cw_t")] = ev["cw_t"]
            out[(part, v, "dcer_bp")] = econ.drop("mean")
    return pd.DataFrame(out)


LABELS = {**{f"f{n}": f"{n}y forward rate" if n > 1 else "1y yield" for n in range(1, 11)},
          "m_rpi": "RPI inflation", "m_unemp": "unemployment rate", "m_ip": "industrial production growth"}


def importance_plot(panel, name="rf[curve+macro]", window="1992-10", refit=DESIGN_END):
    """Which inputs the design-period winner relies on: drop in in-sample R² when one input is
    shuffled (permutation importance), for the model as fitted at the end of the design period.
    In-sample by construction: it describes what the model learned, not what forecasts well."""
    from sklearn.inspection import permutation_importance
    cols, make = models()[name]
    X, Y = train_rows(panel, pd.Timestamp(refit), cols, window)
    m = make().fit(X, Y)
    imp = permutation_importance(m, X, Y, scoring="r2", n_repeats=20, random_state=0)
    s = pd.Series(imp.importances_mean, index=cols).sort_values()
    s.index = [LABELS.get(c, c) for c in s.index]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh(s.index, s.values, height=0.6, color="#1f77b4")
    ax.set_xlabel("fall in R² when the input is shuffled")
    ax.set_title(f"What the random forest (curve + macro) relies on\ntrained on {window[:4]}-{int(refit[:4]) - 1} returns",
                 fontsize=10, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#ddd", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(REP / "importance.png", dpi=150)
    return s


def main():
    panel = pd.read_parquet("data/panel.parquet")
    REP.mkdir(exist_ok=True)
    md = ["# Results\n", "## Regime check (in-sample)\n\nCochrane-Piazzesi regression of the average excess "
          "return on f1..f5, fitted separately in each monetary regime.\n", table(regime_table(panel))]
    rolling_r2_plot(panel)
    imp = importance_plot(panel)
    md.append("\n## Input importance, post-1992 random forest (design period, in-sample)\n\n"
              + table(imp.sort_values(ascending=False).to_frame("r2_drop"), 3))
    allfc = {}
    for tag, window in WINDOWS.items():
        print(f"forecasting, {tag} window...", flush=True)
        fc = forecast(panel, models(), first_year=FIRST.get(tag, FIRST_YEAR), window=window, n_jobs=4, cache=REP / "cache" / tag)  # ponytail: 4 workers fits RAM
        allfc[tag] = pd.concat(fc, names=["model"])
        md.append(report_window(panel, fc, tag))
        rt = remedies_table(panel, fc)
        rt.to_csv(REP / f"remedies_{tag}.csv")
        for part in ("design", "holdout"):
            md.append(f"\n### Remedies, {part} period ({tag} window), average return\n\n`r2` = OOS R² %, `cw_t` = "
                      "Clark-West t, `dcer_bp` = net CER gain over the mean investor, bp/year.\n")
            t = rt[part]
            t.columns = [f"{v} {m}" for v, m in t.columns]
            md.append(table(t.sort_values("ct+shrink r2", ascending=False)))
    pd.concat(allfc, names=["window"]).to_parquet(REP / "forecasts.parquet")
    (REP / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print((REP / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
