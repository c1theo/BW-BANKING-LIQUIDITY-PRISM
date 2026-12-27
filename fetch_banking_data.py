"""
BW-BANKING-LIQUIDITY-PRISM: Official Verbatim FRED + Yahoo Data Fetcher & SHA-256 Pinner
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

FRED_SERIES = [
    "NFCI",            # Chicago Fed National Financial Conditions Index (weekly)
    "ANFCI",           # Chicago Fed Adjusted NFCI (weekly)
    "DRTSCILM",        # Fed SLOOS: Net % Banks Tightening C&I Loans Large/Med (quarterly, +1m lag)
    "TOTBKCR",         # Bank Credit, All Commercial Banks (weekly, +1m lag)
    "DPSACBW027SBOG",  # Deposits, All Commercial Banks (weekly, +1m lag)
    "BUSLOANS",        # Commercial & Industrial Loans, All Commercial Banks (monthly, +1m lag)
    "BAA",             # Moody's Baa Corporate Bond Yield (monthly, 0m)
    "AAA",             # Moody's Aaa Corporate Bond Yield (monthly, 0m)
    "GS10",            # 10-Year US Treasury Constant Maturity (monthly, 0m)
    "GS2",             # 2-Year US Treasury Constant Maturity (monthly, 0m)
    "TB3MS",           # 3-Month T-Bill Secondary Market Rate (monthly, 0m)
    "FEDFUNDS",        # Effective Federal Funds Rate (monthly, 0m)
    "VIXCLS",          # CBOE VIX (daily, 0m)
    "CPIAUCSL",        # US Headline CPI (monthly, +1m lag)
    "UNRATE",          # US Unemployment Rate (monthly, +1m lag)
    "INDPRO",          # US Industrial Production (monthly, +1m lag)
]

YAHOO_TICKERS = [
    # Core 34-Year Banking & Safe-Haven Mutual Funds (1991..2025)
    "FSRBX",  # Fidelity Select Banking Portfolio (since 1986)
    "FIDSX",  # Fidelity Select Financial Services Portfolio (since 1981)
    "VFINX",  # Vanguard 500 Index Fund (since 1976)
    "VUSTX",  # Vanguard Long-Term US Treasury Fund (since 1986)
    "VFISX",  # Vanguard Short-Term Treasury Fund (since 1991-10)
    # Separated Zero-Backfill Modern Bank/Financial ETFs (2006..2025)
    "KRE",    # SPDR S&P Regional Banking ETF (since 2006-06)
    "XLF",    # Financial Select Sector SPDR ETF (since 1998-12)
    "TLT",    # iShares 20+ Year Treasury ETF (since 2002-07)
    "SHY",    # iShares 1-3 Year Treasury ETF (since 2002-07)
    "SPY",    # SPDR S&P 500 ETF (since 1993-01)
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch_all() -> None:
    import time
    manifest = {"benchmark": "BW-BANKING-LIQUIDITY-PRISM", "files": {}}

    for sid in FRED_SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        out = DATA_DIR / f"FRED_{sid}.csv"
        if not (out.exists() and out.stat().st_size > 200):
            last_err = None
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        raw = resp.read()
                    out.write_bytes(raw)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(2.0 * (attempt + 1))
            if last_err is not None:
                raise last_err
        df = pd.read_csv(out)
        c_date, c_val = df.columns[0], df.columns[1]
        vals = pd.to_numeric(df[c_val], errors="coerce").dropna()
        d0 = df.loc[vals.index[0], c_date]
        d1 = df.loc[vals.index[-1], c_date]
        print(f"FRED {sid:16s} | rows={len(vals):6d} | {d0} .. {d1} | {out.stat().st_size:8d} B", flush=True)
        manifest["files"][out.name] = {
            "source": "FRED",
            "series_id": sid,
            "url": url,
            "bytes": out.stat().st_size,
            "sha256": sha256_file(out),
            "first_valid": str(d0),
            "last_valid": str(d1),
        }

    for tk in YAHOO_TICKERS:
        out = DATA_DIR / f"YAHOO_{tk}.csv"
        if not (out.exists() and out.stat().st_size > 200):
            df = yf.download(tk, start="1989-01-01", end="2026-01-05", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            df.index.name = "Date"
            df.to_csv(out)
        else:
            df = pd.read_csv(out, index_col=0, parse_dates=True)
        d0 = df.index[0].strftime("%Y-%m-%d")
        d1 = df.index[-1].strftime("%Y-%m-%d")
        print(f"YF   {tk:16s} | rows={len(df):6d} | {d0} .. {d1} | {out.stat().st_size:8d} B", flush=True)
        manifest["files"][out.name] = {
            "source": "YahooFinance_AutoAdjusted",
            "ticker": tk,
            "bytes": out.stat().st_size,
            "sha256": sha256_file(out),
            "first_valid": d0,
            "last_valid": d1,
        }

    mpath = DATA_DIR / "manifest_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nPinned {len(manifest['files'])} official files -> {mpath}", flush=True)


if __name__ == "__main__":
    fetch_all()
