"""
BW-BANKING-LIQUIDITY-PRISM: Official 26-File FRED + Yahoo Banking & Liquidity Data Loader
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
Strictly causal publication lags (+1m on SLOOS/Deposits/BankCredit/Loans/CPI/Unemp/IndPro),
zero synthetic data, zero pre-inception backfill, dual-cutoff hostile corruption support.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

START_DATE = "1992-01-31"
END_DATE = "2025-12-31"
ETF_START_DATE = "2006-07-31"

# Strict +1m institutional / BLS / Federal Reserve H.8 & SLOOS publication lags
LAGGED_1M_FRED = [
    "DRTSCILM",
    "TOTBKCR",
    "DPSACBW027SBOG",
    "BUSLOANS",
    "CPIAUCSL",
    "UNRATE",
    "INDPRO",
]

MARKET_0M_FRED = [
    "NFCI",
    "ANFCI",
    "BAA",
    "AAA",
    "GS10",
    "GS2",
    "TB3MS",
    "FEDFUNDS",
    "VIXCLS",
]


def _load_fred_monthly(series_id: str, corrupt_after: Optional[str] = None) -> pd.Series:
    p = DATA_DIR / f"FRED_{series_id}.csv"
    df = pd.read_csv(p)
    c_date, c_val = df.columns[0], df.columns[1]
    s = pd.Series(pd.to_numeric(df[c_val], errors="coerce").values, index=pd.to_datetime(df[c_date]))
    s = s.dropna().sort_index()
    if corrupt_after is not None:
        cut = pd.Timestamp(corrupt_after)
        s = s.copy()
        s.loc[s.index > cut] = 1e9
    m = s.resample("ME").last().ffill()
    return m.astype(np.float64)


def _load_yahoo_monthly_ret(ticker: str, corrupt_after: Optional[str] = None) -> pd.Series:
    p = DATA_DIR / f"YAHOO_{ticker}.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    px = pd.to_numeric(df["Close"], errors="coerce").dropna().sort_index()
    if corrupt_after is not None:
        cut = pd.Timestamp(corrupt_after)
        px = px.copy()
        px.loc[px.index > cut] = 1e9
    m_px = px.resample("ME").last().ffill()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ret = m_px.pct_change()
    ret = ret.replace([np.inf, -np.inf], np.nan)
    return ret.astype(np.float64)


def load_banking_panel(corrupt_after: Optional[str] = None) -> Dict[str, object]:
    """Build strictly causal 34-year banking-stress & funding-liquidity panel + zero-backfill ETF panel."""
    idx_full = pd.date_range("1989-12-31", END_DATE, freq="ME")

    raw_fred = {}
    for sid in MARKET_0M_FRED + LAGGED_1M_FRED:
        s = _load_fred_monthly(sid, corrupt_after=corrupt_after)
        raw_fred[sid] = s.reindex(idx_full).ffill()

    # Apply strict +1m publication lag BEFORE computing any differences or growth rates
    obs = {}
    for sid in MARKET_0M_FRED:
        obs[sid] = raw_fred[sid].copy()
    for sid in LAGGED_1M_FRED:
        obs[sid] = raw_fred[sid].shift(1)

    core_tickers = ["FSRBX", "FIDSX", "VFINX", "VUSTX", "VFISX"]
    etf_tickers = ["KRE", "XLF", "SPY", "TLT", "SHY"]
    rets_core_full = pd.DataFrame({t: _load_yahoo_monthly_ret(t, corrupt_after=corrupt_after).reindex(idx_full) for t in core_tickers}, index=idx_full)
    rets_etf_full = pd.DataFrame({t: _load_yahoo_monthly_ret(t, corrupt_after=corrupt_after).reindex(idx_full) for t in etf_tickers}, index=idx_full)

    rf_full = (obs["TB3MS"].shift(1) / 100.0 / 12.0).clip(-0.02, 0.05)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        nfci_lvl = obs["NFCI"]
        nfci_chg3 = obs["NFCI"] - obs["NFCI"].shift(3)
        anfci_lvl = obs["ANFCI"]

        sloos_tight = obs["DRTSCILM"]
        sloos_chg3 = obs["DRTSCILM"] - obs["DRTSCILM"].shift(3)

        dep_yoy = (obs["DPSACBW027SBOG"] / obs["DPSACBW027SBOG"].shift(12) - 1.0) * 100.0
        dep_chg3 = (obs["DPSACBW027SBOG"] / obs["DPSACBW027SBOG"].shift(3) - 1.0) * 400.0
        bkcr_yoy = (obs["TOTBKCR"] / obs["TOTBKCR"].shift(12) - 1.0) * 100.0
        busloans_yoy = (obs["BUSLOANS"] / obs["BUSLOANS"].shift(12) - 1.0) * 100.0

        credit_spread = obs["BAA"] - obs["AAA"]
        credit_chg3 = credit_spread - credit_spread.shift(3)
        term_10_3m = obs["GS10"] - obs["TB3MS"]
        term_10_2 = obs["GS10"] - obs["GS2"]
        gs10_chg12 = obs["GS10"] - obs["GS10"].shift(12)
        gs10_above_ma12 = obs["GS10"] - obs["GS10"].rolling(12).mean()
        ff_chg12 = obs["FEDFUNDS"] - obs["FEDFUNDS"].shift(12)
        vix_log = np.log(np.clip(obs["VIXCLS"], 5.0, 1e12))

        # Trailing bank-equity signals (strictly <= t)
        r_bk = rets_core_full["FSRBX"].clip(-0.95, 5.0)
        r_sp = rets_core_full["VFINX"].clip(-0.95, 5.0)
        bank_tr12 = (1.0 + r_bk).rolling(12).apply(np.prod, raw=True) - 1.0
        sp_tr12 = (1.0 + r_sp).rolling(12).apply(np.prod, raw=True) - 1.0
        bank_rel_sp12 = bank_tr12 - sp_tr12
        bank_vol6 = r_bk.rolling(6).std(ddof=1) * np.sqrt(12.0)

        cpi_yoy = (obs["CPIAUCSL"] / obs["CPIAUCSL"].shift(12) - 1.0) * 100.0
        unrate_chg12 = obs["UNRATE"] - obs["UNRATE"].shift(12)
        indpro_yoy = (obs["INDPRO"] / obs["INDPRO"].shift(12) - 1.0) * 100.0

    feats_full = pd.DataFrame(
        {
            "nfci_lvl": nfci_lvl,
            "nfci_chg3": nfci_chg3,
            "anfci_lvl": anfci_lvl,
            "sloos_tight": sloos_tight,
            "sloos_chg3": sloos_chg3,
            "dep_yoy": dep_yoy,
            "dep_chg3": dep_chg3,
            "bkcr_yoy": bkcr_yoy,
            "busloans_yoy": busloans_yoy,
            "credit_spread": credit_spread,
            "credit_chg3": credit_chg3,
            "term_10_3m": term_10_3m,
            "term_10_2": term_10_2,
            "gs10_chg12": gs10_chg12,
            "gs10_above_ma12": gs10_above_ma12,
            "ff_chg12": ff_chg12,
            "vix_log": vix_log,
            "bank_tr12": bank_tr12,
            "bank_rel_sp12": bank_rel_sp12,
            "bank_vol6": bank_vol6,
            "cpi_yoy": cpi_yoy,
            "unrate_chg12": unrate_chg12,
            "indpro_yoy": indpro_yoy,
        },
        index=idx_full,
    )

    # Track A causal binary banking-stress & liquidity-crunch targets
    # A1 (h=3m) & A2 (h=6m): Systemic Bank Credit Crunch / Liquidity Tightening
    # Defined using unlagged true realized state at t+h: SLOOS > 10% OR NFCI > -0.20
    real_sloos = raw_fred["DRTSCILM"]
    real_nfci = raw_fred["NFCI"]
    stress_state = ((real_sloos > 10.0) | (real_nfci > -0.20)).astype(np.float64)
    y_a1_full = stress_state.shift(-3)
    y_a2_full = stress_state.shift(-6)

    # A3 (h=3m): Acute Commercial-Bank Equity Drawdown Shock (3m forward FSRBX <= -5.0%)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        fwd3_bk = (1.0 + r_bk.shift(-1)) * (1.0 + r_bk.shift(-2)) * (1.0 + r_bk.shift(-3)) - 1.0
    y_a3_full = (fwd3_bk <= -0.05).astype(np.float64)
    y_a3_full[fwd3_bk.isna()] = np.nan

    # Slice to strict zero-NaN core panel (1992-01-31 .. 2025-12-31, 408 months)
    sl = slice(START_DATE, END_DATE)
    feats = feats_full.loc[sl].copy()
    rets_core = rets_core_full.loc[sl].copy()
    rf = rf_full.loc[sl].copy()
    y_a1 = y_a1_full.loc[sl].copy()
    y_a2 = y_a2_full.loc[sl].copy()
    y_a3 = y_a3_full.loc[sl].copy()

    if corrupt_after is None:
        assert int(feats.isna().sum().sum()) == 0, f"Core features contain NaNs: {feats.isna().sum().to_dict()}"
        assert int(rets_core.isna().sum().sum()) == 0, "Core returns contain NaNs!"
        assert int(rf.isna().sum()) == 0, "RF contains NaNs!"

    # Separated zero-backfill Modern Bank/Financial ETF panel (2006-07-31 .. 2025-12-31)
    sl_etf = slice(ETF_START_DATE, END_DATE)
    rets_etf = rets_etf_full.loc[sl_etf].copy()
    feats_etf = feats_full.loc[sl_etf].copy()
    rf_etf = rf_full.loc[sl_etf].copy()
    if corrupt_after is None:
        assert int(rets_etf.isna().sum().sum()) == 0, f"Modern ETF panel has NaNs: {rets_etf.isna().sum().to_dict()}"

    # Track C monthly NFCI change series (in raw NFCI units * 100 bps-scale)
    nfci_chg1_core = (obs["NFCI"] - obs["NFCI"].shift(1)).loc[sl].copy()

    return {
        "feats": feats,
        "rets_core": rets_core,
        "rf": rf,
        "y_a1": y_a1,
        "y_a2": y_a2,
        "y_a3": y_a3,
        "rets_etf": rets_etf,
        "feats_etf": feats_etf,
        "rf_etf": rf_etf,
        "nfci_chg1": nfci_chg1_core,
        "panel_span": [feats.index[0].strftime("%Y-%m-%d"), feats.index[-1].strftime("%Y-%m-%d")],
        "panel_months": int(len(feats)),
    }


def load_manifest_count() -> int:
    m = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    return len(m["files"])


if __name__ == "__main__":
    tbl = load_banking_panel()
    print(f"Panel: {tbl['panel_span']} ({tbl['panel_months']} mos), 0 NaNs")
    for k in ["y_a1", "y_a2", "y_a3"]:
        s = tbl[k].dropna()
        print(f"  {k}: n={len(s)}, pos_rate={s.mean():.3f}")
    print(f"Modern ETF panel: {tbl['rets_etf'].index[0].strftime('%Y-%m-%d')}..{tbl['rets_etf'].index[-1].strftime('%Y-%m-%d')} ({len(tbl['rets_etf'])} mos)")
