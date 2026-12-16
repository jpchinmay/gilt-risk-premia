---
title: "Can machine learning predict UK gilt excess returns?"
subtitle: "Bond risk premia across three monetary regimes, 1971–2025"
author: "Chinmay Jwala Prasad"
date: "December 2026"
---

## Abstract

I test whether the shape of the UK gilt curve, UK macro data and US Treasury yields forecast one-year excess returns on gilts of 2 to 15 years' maturity. The data are the Bank of England's month-end zero-coupon curve from 1970, so the sample covers the 1970s inflation, inflation targeting from 1992, Bank of England independence from 1997, QE and the 2022 inflation shock. Inside each monetary regime, five forward rates explain 21–35% of next-year returns. Pooled over 1971–2025 they explain 5%, and their coefficients change sign between regimes. Out of sample, no model — the Cochrane-Piazzesi forward-rate regression, principal components, Lasso, random forests or neural network ensembles — beats the historical mean over 1990–2025. Two standard remedies, setting negative premium forecasts to zero and shrinking forecasts halfway to the mean, combined with training only on inflation-targeting data, produce a random forest with a 15.4% out-of-sample R² over 2000–2013 (Clark-West t = 2.6). Scored once on a held-out 2014–2025 period, the same model returns −1.2%. Predictability in UK bond risk premia is real within a regime but has not been stable enough across regimes to trade on.

## 1. The question

A bond's excess return is what it earns over one year above the one-year rate. If that excess return is predictable, the term premium moves over time and a bond investor can time duration. Cochrane and Piazzesi (2005) found that one combination of forward rates predicts US Treasury excess returns with an R² of around 35%. Bianchi, Büchner and Tamoni (2021) found that neural networks raise US out-of-sample predictability further. Most of this evidence comes from US data after 1964.

The UK is a harder test. The gilt market went through three distinct monetary regimes in this sample, and the 2022 LDI crisis was one of the largest bond selloffs on record. If the forward-rate relationship is a stable feature of bond pricing, it should survive these breaks. If it depends on the regime, a model trained across them should fail out of sample.

## 2. Data

- **Gilt curve.** Bank of England nominal government liability curve, month-end zero-coupon spot rates, 1970–2025, maturities 1–20 years (treated as continuously compounded). From it I build one-year forward rates f1…f10 and log one-year excess returns for 2, 3, 5, 7, 10 and 15-year bonds, plus their equal-weight average `rx_avg`.
- **UK macro.** ONS RPI inflation (CZBH), unemployment rate (MGSX) and industrial production (K222). Each is lagged two months to reflect publication delays, so a forecast only uses data that had been released.
- **US yields.** FRED constant-maturity Treasury yields at 1, 3, 5, 7 and 10 years, and the 10y–1y slope.

The panel has 682 months. Returns are log returns throughout. The 1973–74 gilt crash shows up as a −88% log excess return on the 15-year bond (−59% as a simple return), as its zero-coupon yield rose from 11.8% to 18.6% in a year. That is the real event, not a data error.

## 3. Method

**Models.** Historical mean (benchmark); Cochrane-Piazzesi OLS on f1–f5; OLS on the first three principal components of the curve (level, slope, curvature); and, for three feature sets (curve; curve + macro; curve + macro + US), a multi-output Lasso, a random forest and an ensemble of three small neural networks whose L2 penalty is picked on a separate validation block. All six maturities are forecast jointly. An equal-weight combination of the linear and tree models is also reported.

**Same data for every model.** All models train on the same months: those where every feature in every set exists (from April 1971, when the unemployment series starts). The Lasso picks its penalty by time-series cross-validation with a 12-month gap between folds, so overlapping returns do not leak into the validation fold.

**No look-ahead.** Models are refitted every December and used for the following twelve months. A return that starts in month t is only known at t+12, so a model fitted at the end of month T trains only on rows up to T−12. A unit test scrambles every unrealised return and checks that the forecasts do not move.

**Training windows.** Expanding (all data since 1971); rolling 15 years; and inflation-targeting only (rows from October 1992, forecasting from 2000).

**Remedies.** Two standard fixes for noisy return forecasts, applied to every model: the Campbell and Thompson (2008) restriction, which sets a negative risk premium forecast to zero, and a 50/50 combination with the historical mean (Rapach, Strauss and Zhou 2010).

**Holdout.** Design choices are judged on forecasts made 1990–2013, whose returns were all realised by the end of 2014. Forecasts made from January 2014 (returns realised 2015–2025) are a holdout, and the model that wins the design period is scored there once.

**Tests.** Campbell-Thompson out-of-sample R² against the historical mean; Clark-West (2007) t-statistics, one-sided; Diebold-Mariano against the forward-rate regression. All t-statistics use Newey-West errors with 12 lags because the one-year returns overlap.

**Economic value.** A mean-variance investor with risk aversion 5 holds the equal-weight gilt portfolio with weight w = forecast / (5 × variance). The variance comes from the last ten years of returns known at the time, and the weight is capped between −1 and 2. Each month opens a one-year position, which nets against the one expiring, and pays 5 bp per unit traded. I report the gain in certainty-equivalent return (CER) over the investor who uses the historical mean.

## 4. Results

### 4.1 The relationship depends on the regime

![Rolling 15-year in-sample R² of the forward-rate regression](reports/rolling_r2.png)

| Sample | In-sample R², % | Months |
|---|---:|---:|
| 1971–2025, pooled | 5.3 | 658 |
| 1971–1992, before inflation targeting | 22.4 | 261 |
| 1992–2025, inflation targeting | 21.3 | 397 |
| 1997–2025, Bank of England independence | 35.5 | 342 |

Within each regime the forward rates carry a strong signal, but the coefficients on f3–f5 flip sign between the pre-1992 and post-1992 samples. A regression on all years averages two different relationships into a weak one.

These in-sample R² figures flatter the signal. Monthly observations of one-year returns overlap, and forward rates move slowly, so a regression fitted and scored on the same window finds more predictability than exists; in small samples this bias is well documented (Stambaugh 1999). That is one reason the out-of-sample results below are much weaker.

### 4.2 Out of sample, nothing beats the mean

Over forecasts made 1990–2025 with an expanding window, every model has a negative out-of-sample R² for the average excess return, from −53% (random forest, curve + macro + US) to −92% (the forward-rate regression itself). No Clark-West statistic is significant. The rolling 15-year window is no better.

The ML models are better than the forward-rate regression, though. Against it, the forecast combination (Diebold-Mariano t = 3.39), the Lasso on the curve (t = 2.48) and both random forests with macro data (t = 2.25 and 2.01) have significantly lower squared errors. They lose to the historical mean by less.

The damage is concentrated in 1990–2007, when the models still reflected the 1970s and 80s relationship. The forward-rate regression forecast a negative premium in 98% of those months, −4.5% a year on average, while gilts actually earned +2.5% a year over the one-year rate. In 2022–2025 most models beat the mean, with out-of-sample R² as high as 58%, but that is about four years of overlapping returns.

### 4.3 The remedies work in the design period

Average excess return, forecasts made 1990–2013 (2000–2013 for the inflation-targeting window), after both remedies:

| Window | Best model | OOS R², % | Clark-West t |
|---|---|---:|---:|
| Expanding | NN, curve + macro + US | 6.0 | 1.0 |
| Expanding | Random forest, curve | 2.1 | 1.2 |
| Rolling 15y | NN, curve + macro + US | 10.0 | 1.6 |
| Inflation targeting | Random forest, curve + macro | 15.4 | 2.6 |
| Inflation targeting | Random forest, curve | 13.2 | 2.5 |

Without the remedies the same models score between −22% and −146%. Most of the gain comes from the zero floor: in the design period the raw models often forecast negative premia when gilts went on to rally. Training only on inflation-targeting data helps the tree models most, which fits the regime evidence in 4.1. The forward-rate regression stays negative in every window, so the gain is specific to the non-linear models.

![Permutation importance of the post-1992 random forest, trained on returns starting October 1992 to December 2012 (all realised by the end of 2013)](reports/importance.png)

What did the winning forest learn? Shuffling one input at a time and measuring the fall in in-sample R² shows it leans on the long end of the curve (the 10-year forward) and on all three macro series, with RPI inflation close to the top. That fits an inflation-targeting market, where the premium on long gilts moves with inflation risk. Two caveats: the forward rates are highly correlated, so their importance is split between them and any single forward looks smaller than the curve as a whole; and this is in-sample, so it describes what the model learned, not what forecasts well.

### 4.4 The design winner does not survive the holdout

| Window | Design winner | Holdout OOS R², % | Clark-West t | CER gain, bp/yr |
|---|---|---:|---:|---:|
| Expanding | NN, curve + macro + US | 6.2 | 1.65 | +120 |
| Rolling 15y | NN, curve + macro + US | −3.0 | 0.0 | −76 |
| Inflation targeting | RF, curve + macro | −1.2 | 0.3 | −5 |

The best design-period model loses to the mean in the holdout. Only the expanding-window neural network keeps a positive and borderline significant result. In the holdout the simple linear models do best: the forward-rate regression reaches 11% (expanding window, Clark-West t = 1.95), and 23% with the zero floor on a rolling window. Choosing them now, after seeing the holdout, would be exactly the data snooping this design is meant to avoid, so I report them but do not treat them as the result.

### 4.5 Economic value

Over the design period, almost no strategy beats the mean investor after costs. The best, the expanding-window neural network, only matches it (0 bp a year). Over the holdout, with the expanding window, many strategies gain 1–3 percentage points a year (with the rolling and post-1992 windows most still lose). That mostly reflects 2022: the mean investor held a large long gilt position into the selloff, and any model that held less did better. One bad year for one benchmark is not evidence of a durable timing skill.

## 5. What this means

1. **UK bond risk premia are predictable within a monetary regime.** In-sample fit of 10–55% in every 15-year window, and a significant out-of-sample result inside the inflation-targeting era, both say the signal is real.
2. **The predictive relationship moves when the regime changes,** and a model has no way to know in advance that it has. This is why pooled training fails and why the holdout breaks the design winner.
3. **ML beats the linear forward-rate model but not the naive benchmark** unless it is restricted and shrunk. The non-linear models gain most from the remedies, consistent with them fitting noise that the zero floor and shrinkage remove.
4. **For an investor,** the forward-rate signal can inform a view on duration but should not drive position size without a regime check and heavy shrinkage toward a neutral position.

## 6. Limitations

- Overlapping one-year returns mean the effective number of independent observations is about 36 in the full out-of-sample period and about 12 in the holdout. Every test here has low power.
- The Bank of England curve is a fitted spline, so short-end forward rates contain smoothing error, which can bias regressions on forwards (Cochrane-Piazzesi discuss the same issue for US data).
- The remedies were chosen from the literature before running them, but I had already seen the raw full-sample results, including the strong 2022–2025 period. The holdout is clean for model selection, not for the choice of research question.
- Costs of 5 bp per unit traded fit gilt futures; a cash bond portfolio would cost more.
- Macro data are the latest vintages with a two-month lag, not the figures available at the time (real-time vintages).

## 7. Reproducing

`python data.py` downloads and builds the panel. `python study.py` runs all models and writes `reports/results.md` with every table, including all maturities. `python -m pytest` runs the six pipeline tests, including the look-ahead check. Each model's forecasts are cached, so a rerun only refits what changed.

## References

- Bianchi, D., Büchner, M. and Tamoni, A. (2021). Bond risk premiums with machine learning. *Review of Financial Studies* 34(2).
- Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample: can anything beat the historical average? *Review of Financial Studies* 21(4).
- Clark, T. E. and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics* 138(1).
- Cochrane, J. H. and Piazzesi, M. (2005). Bond risk premia. *American Economic Review* 95(1).
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics* 13(3).
- Rapach, D. E., Strauss, J. K. and Zhou, G. (2010). Out-of-sample equity premium prediction: combination forecasts and links to the real economy. *Review of Financial Studies* 23(2).
- Stambaugh, R. F. (1999). Predictive regressions. *Journal of Financial Economics* 54(3).
