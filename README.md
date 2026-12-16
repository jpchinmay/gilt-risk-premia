# Can machine learning predict UK gilt excess returns?

Out-of-sample forecasts of one-year excess returns on UK government bonds (2–15 years), 1971–2025, using the Bank of England yield curve, UK macro data and US Treasury yields. It compares the classic Cochrane-Piazzesi forward-rate regression with Lasso, random forests and neural network ensembles, with tests and a trading check after costs.

**Paper:** [paper.pdf](paper.pdf) · **All tables:** [reports/results.md](reports/results.md)

![Rolling R²](reports/rolling_r2.png)

## Findings

- **The signal is real inside a monetary regime.** Five forward rates explain 21–35% of next-year gilt returns within each regime (pre-1992, inflation targeting, Bank of England independence), but only 5% pooled over 1971–2025, because the coefficients flip sign between regimes.
- **Out of sample, nothing beats the historical mean over 1990–2025.** Every model, linear or ML, has a negative out-of-sample R². ML does beat the forward-rate regression (Diebold-Mariano t = 3.4 for the forecast combination).
- **Standard remedies plus regime-aware training work in the design period.** With negative forecasts floored at zero, forecasts shrunk halfway to the mean, and training on post-1992 data only, a random forest reaches +15.4% out-of-sample R² over 2000–2013 (Clark-West t = 2.6).
- **What it learned:** the 10-year forward rate and inflation matter most to that forest (permutation importance, [chart](reports/importance.png)).
- **That model fails the 2014–2025 holdout (−1.2%).** The predictability has not been stable enough across regimes to trade on.

## How it works

| Step | Detail |
|---|---|
| Data | BoE zero-coupon curve (month end, 1970–), ONS RPI / unemployment / industrial production (lagged 2 months), FRED Treasury yields |
| Targets | Log one-year excess returns for 2, 3, 5, 7, 10, 15-year gilts and their average |
| Models | Historical mean, Cochrane-Piazzesi OLS, PCA(3) regression, multi-output Lasso, random forest, 3-seed MLP ensemble, forecast combination |
| Features | Curve; curve + macro; curve + macro + US |
| Training | Refit every December; expanding, rolling 15-year and post-1992 windows; a model fitted at month T only sees returns realised by T |
| Holdout | Choices judged on forecasts made 1990–2013; forecasts made from 2014 scored once |
| Tests | OOS R² vs historical mean, Clark-West, Diebold-Mariano, all with Newey-West (12 lags) |
| Economic value | Mean-variance investor (γ = 5), weights capped to [−1, 2], 5 bp per unit traded, CER gain in bp/year |

## Run it

```bash
pip install -r requirements.txt
python data.py      # downloads and builds data/panel.parquet
python study.py     # fits every model, writes reports/
python -m pytest    # 6 tests, including a look-ahead check
```

Each model's forecasts are cached in `reports/cache/`, so a rerun only refits what changed. The full first run takes a while on a laptop; the neural networks are the slow part.

## Files

- `data.py`: downloads, forward rates, excess returns, macro and US blocks
- `study.py`: models, walk-forward forecasting, tests, economic value, plots, report
- `test_pipeline.py`: synthetic-data tests (flat curve gives zero excess return, rising yields give losses, no look-ahead, metrics, remedies)
- `paper.md` / `paper.pdf`: the write-up
