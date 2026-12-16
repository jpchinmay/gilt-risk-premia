"""Build the monthly dataset: gilt zero-coupon curve, forward rates, excess returns,
UK macro and US Treasury yields. Writes data/panel.parquet.

Sources (all free, cached in data/raw/):
  Bank of England nominal government liability curve (month end, 1970 onwards)
  ONS: RPI inflation (CZBH), unemployment rate (MGSX), industrial production (K222)
  FRED: US constant-maturity Treasury yields GS1..GS10 (monthly averages)
"""
import glob
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAW = Path("data/raw")
BOE = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/{}.zip"
ONS = "https://www.ons.gov.uk/generator?format=csv&uri=/{}"
ONS_SERIES = {  # name: (path, publication lag in months)
    "rpi": ("economy/inflationandpriceindices/timeseries/czbh/mm23", 2),  # RPI inflation, yearly %, back to 1948
    "unemp": ("employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms", 2),
    "ip": ("economy/economicoutputandproductivity/output/timeseries/k222/diop", 2),
}
US = ["GS1", "GS3", "GS5", "GS7", "GS10"]  # GS2 only starts in 1976
MATS = [2, 3, 5, 7, 10, 15]  # bond maturities (years) whose 1-year excess return we forecast
H = 12  # holding period in months


def fetch(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def boe_curve():
    """Month-end zero-coupon spot yields in %, columns = maturity in years."""
    z = fetch(BOE.format("glcnominalmonthedata"), RAW / "glcnominalmonthedata.zip")
    zipfile.ZipFile(z).extractall(RAW / "month")
    parts = []
    for f in sorted(glob.glob(str(RAW / "month" / "*.xlsx"))):
        v = pd.read_excel(f, sheet_name="4. spot curve", header=None)
        d = v.iloc[5:].set_index(0)
        d.columns = v.iloc[3, 1:].astype(float).tolist()
        d.index = pd.to_datetime(d.index)
        parts.append(d.astype(float))
    y = pd.concat(parts).sort_index()
    y = y[~y.index.duplicated(keep="last")]
    y.index = y.index.to_period("M")
    return y[[float(m) for m in range(1, 21)]].interpolate(limit=2, limit_area="inside")


def ons(name, path):
    raw = fetch(ONS.format(path), RAW / f"ons_{name}.csv").read_text(encoding="utf-8", errors="ignore")
    rows = [l.split(",", 1) for l in raw.splitlines()]
    rows = [(a.strip('"'), b.strip('"')) for a, b in (r for r in rows if len(r) == 2)]
    s = pd.Series({a: b for a, b in rows if len(a) == 8 and a[4] == " "})  # monthly rows look like "1989 JAN"
    s.index = pd.to_datetime(s.index, format="%Y %b").to_period("M")
    return pd.to_numeric(s, errors="coerce").sort_index()


def fred():
    """FRED blocks some scripted clients; if this fetch hangs, open the URL in a browser
    and save the file as data/raw/fred_us.csv."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(US)
    us = pd.read_csv(fetch(url, RAW / "fred_us.csv"), index_col=0, parse_dates=True)
    us.index = us.index.to_period("M")
    return us[US].apply(pd.to_numeric, errors="coerce")


def build(y, macro=None, us=None):
    """Everything here is known at the end of month t, except the rx_* targets,
    which are realised at t+12 and must never be used as features."""
    lp = -(y / 100) * np.array(y.columns)  # log zero-coupon price, continuous compounding
    out = pd.DataFrame(index=y.index)
    for n in range(1, 11):  # one-year forward rate from n-1 to n years
        out[f"f{n}"] = -lp[float(n)] * 100 if n == 1 else (lp[float(n - 1)] - lp[float(n)]) * 100
    for n in (1, 2, 5, 10, 20):
        out[f"y{n}"] = y[float(n)]
    for n in MATS:  # log excess return of an n-year bond held for one year, in %
        out[f"rx{n}"] = (lp[float(n - 1)].shift(-H) - lp[float(n)]) * 100 - y[1.0]
    out["rx_avg"] = out[[f"rx{n}" for n in MATS]].mean(axis=1, skipna=False)
    if macro is not None:
        out = out.join(macro)
    if us is not None:
        out = out.join(us)
    return out


def macro_block():
    m = {}
    for name, (path, lag) in ONS_SERIES.items():
        s = ons(name, path)
        s = s.pct_change(12) * 100 if name == "ip" else s  # yearly growth; unemployment as a level
        m[f"m_{name}"] = s.shift(lag)  # only data that had been published by month end
    return pd.DataFrame(m)


def us_block():
    us = fred().rename(columns=lambda c: f"us_{c.lower()}")
    us["us_slope"] = us["us_gs10"] - us["us_gs1"]
    return us


def load(path="data/panel.parquet"):
    return pd.read_parquet(path)


if __name__ == "__main__":
    y = boe_curve()
    panel = build(y, macro_block(), us_block())
    panel.index = panel.index.to_timestamp("M")
    panel.to_parquet("data/panel.parquet")
    print(panel.shape, panel.index.min().date(), panel.index.max().date())
    print(panel.notna().sum().to_string())
