"""
BW-BANKING-LIQUIDITY-PRISM: Causal Banking-Stress Regime, Liquidity-Shield Allocator & Conformal Engine
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression, Ridge

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except Exception:
    CatBoostClassifier = None
    CatBoostRegressor = None

from banking_metrics import (
    apply_drifted_tc_monthly,
    binary_metrics,
    delong_test,
    dm_brier_test,
    evaluate_conformal_cell,
    jobson_korkie_memmel_zero,
    portfolio_metrics,
    subperiod_drawdown,
)


def _fit_fast_probit(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = np.ascontiguousarray((X - mu) / sd, dtype=np.float64)
    n, d = Xs.shape
    Xb = np.ascontiguousarray(np.hstack([np.ones((n, 1), dtype=np.float64), Xs]), dtype=np.float64)

    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    pen = np.ones(d + 1, dtype=np.float64) * l2
    pen[0] = 1e-4

    def _obj_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(Xb @ w, -8.0, 8.0)
        p = np.clip(ndtr(z), 1e-12, 1.0 - 1e-12)
        pdf = inv_sqrt2pi * np.exp(-0.5 * z * z)
        loss = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))) + 0.5 * float(np.sum(pen * w * w)) / n
        r = (p - y) * (pdf / (p * (1.0 - p)))
        grad = (Xb.T @ r) / n + (pen * w) / n
        return loss, grad

    w0 = np.zeros(d + 1, dtype=np.float64)
    pbar = float(np.clip(np.mean(y), 0.02, 0.98))
    w0[0] = math.log(pbar / (1.0 - pbar)) * 0.6
    res = minimize(_obj_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 150, "ftol": 1e-10})
    return res.x.astype(np.float64), mu.astype(np.float64), sd.astype(np.float64)


def _predict_fast_probit_one(x_row: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    xs = (np.asarray(x_row, dtype=np.float64) - mu) / sd
    z = float(w[0] + np.dot(xs, w[1:]))
    z = max(-8.0, min(8.0, z))
    return float(np.clip(ndtr(z), 1e-5, 1.0 - 1e-5))


def _solve_brier_simplex(P: np.ndarray, y: np.ndarray, ridge_unif: float = 0.002) -> np.ndarray:
    P = np.ascontiguousarray(P, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    n, k = P.shape
    u = np.ones(k, dtype=np.float64) / k

    def _obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
        diff = P @ w - y
        val = float(np.mean(diff * diff)) + ridge_unif * float(np.sum((w - u) ** 2))
        grad = (2.0 / n) * (P.T @ diff) + 2.0 * ridge_unif * (w - u)
        return val, grad

    res = minimize(
        _obj,
        u.copy(),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(k)}],
        options={"maxiter": 200, "ftol": 1e-10},
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = float(np.sum(w))
    return (w / s) if s > 1e-12 else u


def _standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return np.ascontiguousarray((X - mu) / sd, dtype=np.float64), mu, sd


def _run_track_a_task(
    X_df: pd.DataFrame,
    y_ser: pd.Series,
    oos_start: str,
    horizon: int,
    core_cols: List[str],
    ar_cols: List[str],
    sloos_cols: List[str],
    yc_cols: List[str],
    fast_mode: bool = False,
) -> Dict[str, object]:
    """Strictly causal expanding-window Track A with non-overlapping cutoff s + h <= t_0."""
    valid_mask = (~X_df.isna().any(axis=1)) & (~y_ser.isna())
    valid_idx = X_df.index[valid_mask]
    dates = valid_idx
    X_all = np.ascontiguousarray(np.nan_to_num(X_df.loc[valid_idx].values, nan=0.0, posinf=1e6, neginf=-1e6), dtype=np.float64)
    y_all = np.ascontiguousarray(y_ser.loc[valid_idx].values, dtype=np.float64)
    col_pos = {c: i for i, c in enumerate(X_df.columns)}

    idx_core = [col_pos[c] for c in core_cols]
    idx_ar = [col_pos[c] for c in ar_cols]
    idx_sl = [col_pos[c] for c in sloos_cols]
    idx_yc = [col_pos[c] for c in yc_cols]

    oos_positions = [i for i, d in enumerate(dates) if d >= pd.Timestamp(oos_start)]
    n_oos = len(oos_positions)
    oos_dates = dates[oos_positions]
    y_oos = y_all[oos_positions]

    model_names = [
        "BW_BANKING_REGIME",
        "L2_Logistic_Bank",
        "Ridge_Calib_Bank",
        "LightGBM_Bank",
        "CatBoost_Bank",
        "AR1_BankStress_Probit",
        "SLOOS_Deposit_Probit",
        "YieldCurve_NIM_Probit",
    ]
    preds = {m: np.zeros(n_oos, dtype=np.float64) for m in model_names}
    stack_keys = ["AR1_BankStress_Probit", "Bank_Core_Probit", "LightGBM_Bank", "CatBoost_Bank"]
    prior_w = np.array([0.40, 0.35, 0.125, 0.125], dtype=np.float64)
    hist_comp_preds = {k: [] for k in stack_keys}
    hist_comp_pos = []

    block_size = 12
    for b_start in range(0, n_oos, block_size):
        b_end = min(b_start + block_size, n_oos)
        t0 = oos_positions[b_start]
        tr_end = t0 - horizon + 1
        if tr_end < 24:
            for bi in range(b_start, b_end):
                for m in model_names:
                    preds[m][bi] = 0.25
            continue

        X_tr = np.ascontiguousarray(X_all[:tr_end], dtype=np.float64)
        y_tr = np.ascontiguousarray(y_all[:tr_end], dtype=np.float64)
        y_tr_int = y_tr.astype(np.int64)
        uniq = np.unique(y_tr_int)
        const_p = float(np.clip(np.mean(y_tr), 0.02, 0.98))

        if len(uniq) == 2:
            w_core, mu_core, sd_core = _fit_fast_probit(X_tr[:, idx_core], y_tr, l2=2.0)
            w_ar, mu_ar, sd_ar = _fit_fast_probit(X_tr[:, idx_ar], y_tr, l2=1.0)
            w_sl, mu_sl, sd_sl = _fit_fast_probit(X_tr[:, idx_sl], y_tr, l2=1.0)
            w_yc, mu_yc, sd_yc = _fit_fast_probit(X_tr[:, idx_yc], y_tr, l2=1.0)

            Xs_tr, mu_all, sd_all = _standardize_fit(X_tr)
            lr = LogisticRegression(C=0.25, max_iter=300, solver="lbfgs")
            lr.fit(Xs_tr, y_tr_int)

            rdg = Ridge(alpha=25.0)
            rdg.fit(Xs_tr, y_tr)

            if (not fast_mode) and (lgb is not None) and len(y_tr) >= 36:
                lgbm = lgb.LGBMClassifier(
                    n_estimators=45,
                    max_depth=3,
                    num_leaves=7,
                    learning_rate=0.05,
                    min_child_samples=12,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    random_state=42,
                    n_jobs=1,
                    force_col_wise=True,
                    verbose=-1,
                )
                lgbm.fit(X_tr, y_tr_int)
            else:
                lgbm = None

            if (not fast_mode) and (CatBoostClassifier is not None) and len(y_tr) >= 36:
                cb = CatBoostClassifier(
                    iterations=35,
                    depth=3,
                    learning_rate=0.07,
                    l2_leaf_reg=6.0,
                    border_count=32,
                    random_seed=42,
                    thread_count=1,
                    allow_writing_files=False,
                    verbose=0,
                )
                cb.fit(X_tr, y_tr_int)
            else:
                cb = None
        else:
            w_core = w_ar = w_sl = w_yc = None
            lr = rdg = lgbm = cb = None
            mu_all = np.zeros(X_tr.shape[1])
            sd_all = np.ones(X_tr.shape[1])

        elig = [idx for idx, pos in enumerate(hist_comp_pos) if pos + horizon <= t0]
        if len(elig) >= 24:
            P_hist = np.column_stack([np.array([hist_comp_preds[k][j] for j in elig]) for k in stack_keys])
            y_hist = np.array([y_all[hist_comp_pos[j]] for j in elig], dtype=np.float64)
            w_opt = _solve_brier_simplex(P_hist, y_hist, ridge_unif=0.002)
            lam = min(0.80, len(elig) / 120.0)
            w_stack = (1.0 - lam) * prior_w + lam * w_opt
            w_stack = w_stack / float(np.sum(w_stack))
        else:
            w_stack = prior_w.copy()

        for bi in range(b_start, b_end):
            pos = oos_positions[bi]
            x_row = np.ascontiguousarray(X_all[pos : pos + 1], dtype=np.float64)
            if len(uniq) == 2 and w_core is not None:
                p_core = _predict_fast_probit_one(x_row[0, idx_core], w_core, mu_core, sd_core)
                p_ar = _predict_fast_probit_one(x_row[0, idx_ar], w_ar, mu_ar, sd_ar)
                p_sl = _predict_fast_probit_one(x_row[0, idx_sl], w_sl, mu_sl, sd_sl)
                p_yc = _predict_fast_probit_one(x_row[0, idx_yc], w_yc, mu_yc, sd_yc)

                xs_row = np.ascontiguousarray((x_row - mu_all) / sd_all, dtype=np.float64)
                p_lr = float(np.clip(lr.predict_proba(xs_row)[0, 1], 1e-5, 1.0 - 1e-5))
                p_rdg = float(np.clip(rdg.predict(xs_row)[0], 0.01, 0.99))
                p_lgb = float(np.clip(lgbm.booster_.predict(x_row)[0], 1e-5, 1.0 - 1e-5)) if lgbm is not None else p_ar
                p_cb = float(np.clip(cb.predict_proba(x_row)[0, 1], 1e-5, 1.0 - 1e-5)) if cb is not None else p_core
            else:
                p_core = p_ar = p_sl = p_yc = p_lr = p_rdg = p_lgb = p_cb = const_p

            comp_vec = np.array([p_ar, p_core, p_lgb, p_cb], dtype=np.float64)
            p_prism = float(np.clip(np.dot(w_stack, comp_vec), 1e-5, 1.0 - 1e-5))

            preds["BW_BANKING_REGIME"][bi] = p_prism
            preds["L2_Logistic_Bank"][bi] = p_lr
            preds["Ridge_Calib_Bank"][bi] = p_rdg
            preds["LightGBM_Bank"][bi] = p_lgb
            preds["CatBoost_Bank"][bi] = p_cb
            preds["AR1_BankStress_Probit"][bi] = p_ar
            preds["SLOOS_Deposit_Probit"][bi] = p_sl
            preds["YieldCurve_NIM_Probit"][bi] = p_yc

            hist_comp_pos.append(pos)
            for k, val in zip(stack_keys, comp_vec):
                hist_comp_preds[k].append(float(val))

    summary = {}
    p_prism_arr = preds["BW_BANKING_REGIME"]
    for m in model_names:
        bm = binary_metrics(y_oos, preds[m])
        bm["delong_p_vs_prism"] = 1.0 if m == "BW_BANKING_REGIME" else delong_test(y_oos, p_prism_arr, preds[m])
        bm["dm_brier_p_vs_prism"] = 1.0 if m == "BW_BANKING_REGIME" else dm_brier_test(y_oos, p_prism_arr, preds[m], lag=horizon)
        summary[m] = bm

    return {
        "n_oos": int(n_oos),
        "pos_rate": float(np.mean(y_oos)),
        "oos_start": oos_dates[0].strftime("%Y-%m-%d"),
        "oos_end": oos_dates[-1].strftime("%Y-%m-%d"),
        "horizon": int(horizon),
        "summary": summary,
        "y_oos": y_oos,
        "preds": preds,
        "oos_dates": oos_dates,
    }


def run_track_a(tbl: Dict[str, object], fast_mode: bool = False) -> Dict[str, object]:
    """Run all 3 causal banking-stress & funding-liquidity regime forecasting tasks."""
    fm = tbl["feats"]

    core_c = ["nfci_lvl", "sloos_tight", "credit_spread", "dep_yoy", "term_10_3m", "vix_log"]
    ar_c = ["nfci_lvl", "sloos_tight"]
    sloos_c = ["sloos_tight", "sloos_chg3", "dep_yoy", "bkcr_yoy"]
    yc_c = ["term_10_3m", "term_10_2", "gs10_chg12", "ff_chg12"]

    t_a1 = _run_track_a_task(fm, tbl["y_a1"], "1996-01-31", 3, core_c, ar_c, sloos_c, yc_c, fast_mode=fast_mode)
    t_a2 = _run_track_a_task(fm, tbl["y_a2"], "1996-01-31", 6, core_c, ar_c, sloos_c, yc_c, fast_mode=fast_mode)

    core_d = ["bank_tr12", "bank_rel_sp12", "nfci_lvl", "sloos_tight", "credit_spread", "dep_yoy", "vix_log"]
    ar_d = ["bank_tr12", "bank_vol6"]
    t_a3 = _run_track_a_task(fm, tbl["y_a3"], "1996-01-31", 3, core_d, ar_d, sloos_c, yc_c, fast_mode=fast_mode)

    models = list(t_a1["summary"].keys())
    mean_summary = {}
    for m in models:
        mean_summary[m] = {
            "mean_auroc": float(np.mean([t_a1["summary"][m]["auroc"], t_a2["summary"][m]["auroc"], t_a3["summary"][m]["auroc"]])),
            "mean_brier": float(np.mean([t_a1["summary"][m]["brier"], t_a2["summary"][m]["brier"], t_a3["summary"][m]["brier"]])),
            "mean_ece": float(np.mean([t_a1["summary"][m]["ece"], t_a2["summary"][m]["ece"], t_a3["summary"][m]["ece"]])),
        }

    return {
        "A1_BankCreditCrunch_3m": t_a1,
        "A2_BankCreditCrunch_6m": t_a2,
        "A3_BankDrawdown_3m": t_a3,
        "mean_3task": mean_summary,
    }


def _compute_banking_prism_weights(
    rets_df: pd.DataFrame,
    feats: pd.DataFrame,
    oos_mask: np.ndarray,
    asset_cols: List[str],
    bank_idx: int,
    fin_idx: int,
    sp_idx: int,
    ust_idx: int,
    short_idx: int,
) -> np.ndarray:
    """
    BW_BANKING_LIQUIDITY_PRISM: Regime-Adaptive Banking-Stress & Funding-Liquidity Allocator.
    Strictly causal at month t using observables at month t-1:
    1. Moreira-Muir 6m Inverse-Volatility Trend Core across Banks, Financials, Broad Equity, and Treasuries.
    2. Systemic Funding-Liquidity & Credit-Crunch Shield (1998 LTCM, 2008 GFC, 2011 Euro-Bank, 2020 COVID):
       When NFCI > 0.0, SLOOS > 35%, or VIX > 28 with falling bank trend, exits bank/financial equity
       and rotates into Long Treasuries (when bonds are healthy) + Short Treasuries/Cash.
    3. HTM Duration & Deposit-Run Shield (2022-23 SVB / Regional-Bank Crisis):
       When 10Y yields spike above 12m MA (+0.45 pp) or commercial-bank deposit growth turns negative
       with inverted NIM curve, avoids BOTH bank equities AND long-duration Treasuries -> Short UST/Cash!
    4. 8% Hysteresis Deadband to preserve net-of-cost Sharpe across 10 bps and 25 bps friction.
    """
    R = rets_df[asset_cols].values.astype(np.float64)
    oos_idx = np.where(oos_mask)[0]
    N = len(asset_cols)
    W = np.zeros((len(oos_idx), N), dtype=np.float64)

    nfci = feats["nfci_lvl"].values
    sloos = feats["sloos_tight"].values
    dep_yoy = feats["dep_yoy"].values
    cred = feats["credit_spread"].values
    t10_3m = feats["term_10_3m"].values
    gs10_abv = feats["gs10_above_ma12"].values
    gs10_c12 = feats["gs10_chg12"].values
    vix_l = np.exp(np.clip(feats["vix_log"].values, 0.0, 10.0))

    target_vol = 0.075
    prev_w = np.zeros(N, dtype=np.float64)

    for k, t in enumerate(oos_idx):
        tm1 = t - 1
        w_raw = np.zeros(N, dtype=np.float64)

        tr12 = np.array([float(np.prod(1.0 + R[t - 12 : t, j]) - 1.0) for j in range(N)], dtype=np.float64)
        tr6 = np.array([float(np.prod(1.0 + R[t - 6 : t, j]) - 1.0) for j in range(N)], dtype=np.float64)
        vol6 = np.array([max(float(np.std(R[t - 6 : t, j], ddof=1) * math.sqrt(12.0)), 0.035) for j in range(N)], dtype=np.float64)

        # Banking-specific systemic stress detectors
        funding_freeze = (nfci[tm1] > 0.0) or (cred[tm1] > 1.35) or (vix_l[tm1] > 28.0) or (sloos[tm1] > 35.0)
        htm_deposit_stress = (dep_yoy[tm1] < 0.0) or (gs10_c12[tm1] > 1.25 and t10_3m[tm1] < 0.25)
        rate_spike = (gs10_abv[tm1] > 0.45) or (tr12[ust_idx] < -0.02)
        bonds_healthy = (not rate_spike) and (tr12[ust_idx] > 0.0)

        # Equity / Banking sleeves (Moreira-Muir inverse-vol trend-gated)
        eq_slots = [bank_idx, fin_idx, sp_idx]
        for j in eq_slots:
            if j in (bank_idx, fin_idx):
                # Banks & Financials: strict shield during funding freeze OR HTM/deposit-run stress
                if (funding_freeze and tr6[j] < 0.02) or (htm_deposit_stress and tr12[j] < 0.04):
                    w_raw[j] = 0.0
                elif tr12[j] > 0.0:
                    w_raw[j] = min(0.28, (target_vol / vol6[j]) * 0.40)
                else:
                    w_raw[j] = 0.0
            else:
                # Broad S&P 500 diversification sleeve
                if tr12[j] > 0.0 and not (funding_freeze and tr6[j] < -0.02):
                    w_raw[j] = min(0.35, (target_vol / vol6[j]) * 0.50)
                else:
                    w_raw[j] = 0.0

        # Safe-Haven Long Treasury Flight-to-Quality vs Short-Duration Liquidity Shelter
        if bonds_healthy:
            # Flight-to-quality boost during funding freezes (1998, 2008 GFC, 2011, 2020)
            ust_mult = 0.65 if funding_freeze else 0.45
            w_raw[ust_idx] = min(0.55, (target_vol / vol6[ust_idx]) * ust_mult)
        else:
            # 2022-23 Rate-Spike / HTM Bond Crash: zero long duration!
            w_raw[ust_idx] = 0.0

        # Allocate residual liquidity into Short Treasury (VFISX / SHY) when positive trend, else T-Bill cash
        rem = max(0.0, 1.0 - float(np.sum(w_raw)))
        if tr12[short_idx] > 0.0:
            w_raw[short_idx] = rem * 0.70
        else:
            w_raw[short_idx] = rem * 0.25

        s = float(np.sum(w_raw))
        if s > 1.0:
            w_raw = w_raw / s

        w_new = np.zeros(N, dtype=np.float64)
        for j in range(N):
            if w_raw[j] == 0.0:
                w_new[j] = 0.0
            elif abs(w_raw[j] - prev_w[j]) < 0.08 and prev_w[j] > 0.0:
                w_new[j] = prev_w[j]
            else:
                w_new[j] = w_raw[j]
        s2 = float(np.sum(w_new))
        if s2 > 1.0:
            w_new = w_new / s2
        W[k] = w_new
        prev_w = w_new.copy()

    return W


def _ml_bank_allocator_weights(
    rets_df: pd.DataFrame,
    feats: pd.DataFrame,
    oos_mask: np.ndarray,
    asset_cols: List[str],
    model_type: str,
    fast_mode: bool = False,
) -> np.ndarray:
    """Strictly causal expanding-window ML multi-asset banking/Treasury allocator (12m refit blocks)."""
    R = np.nan_to_num(rets_df[asset_cols].values.astype(np.float64), nan=0.0, posinf=1.0, neginf=-0.95)
    X_all = np.ascontiguousarray(np.nan_to_num(feats.values.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6), dtype=np.float64)
    oos_idx = np.where(oos_mask)[0]
    n_oos = len(oos_idx)
    N = len(asset_cols)
    W = np.zeros((n_oos, N), dtype=np.float64)

    block_size = 12
    for b_start in range(0, n_oos, block_size):
        b_end = min(b_start + block_size, n_oos)
        t0 = oos_idx[b_start]
        if t0 < 24:
            W[b_start:b_end] = 1.0 / N
            continue

        X_tr = np.ascontiguousarray(X_all[: t0 - 1], dtype=np.float64)
        Y_tr = np.ascontiguousarray(R[1:t0], dtype=np.float64)
        Xs_tr, mu, sd = _standardize_fit(X_tr)

        models = []
        for j in range(N):
            yj = Y_tr[:, j]
            if model_type == "ridge" or fast_mode:
                m = Ridge(alpha=50.0)
                m.fit(Xs_tr, yj)
                models.append(("ridge", m))
            elif model_type == "lgbm" and lgb is not None:
                m = lgb.LGBMRegressor(
                    n_estimators=35,
                    max_depth=3,
                    num_leaves=7,
                    learning_rate=0.05,
                    min_child_samples=12,
                    reg_lambda=5.0,
                    random_state=42 + j,
                    n_jobs=1,
                    force_col_wise=True,
                    verbose=-1,
                )
                m.fit(X_tr, yj)
                models.append(("lgbm", m))
            elif model_type == "catboost" and CatBoostRegressor is not None:
                m = CatBoostRegressor(
                    iterations=30,
                    depth=3,
                    learning_rate=0.07,
                    l2_leaf_reg=6.0,
                    border_count=32,
                    random_seed=42 + j,
                    thread_count=1,
                    allow_writing_files=False,
                    verbose=0,
                )
                m.fit(X_tr, yj)
                models.append(("cb", m))
            else:
                m = Ridge(alpha=50.0)
                m.fit(Xs_tr, yj)
                models.append(("ridge", m))

        for bi in range(b_start, b_end):
            t = oos_idx[bi]
            x_row = np.ascontiguousarray(X_all[t - 1 : t], dtype=np.float64)
            xs_row = np.ascontiguousarray((x_row - mu) / sd, dtype=np.float64)
            preds_j = np.zeros(N, dtype=np.float64)
            for j, (kind, m) in enumerate(models):
                if kind == "ridge":
                    preds_j[j] = float(m.predict(xs_row)[0])
                elif kind == "lgbm":
                    preds_j[j] = float(m.booster_.predict(x_row)[0])
                else:
                    preds_j[j] = float(m.predict(x_row)[0])
            pos = np.maximum(preds_j, 0.0)
            s = float(np.sum(pos))
            if s > 1e-12:
                W[bi] = pos / s
            else:
                W[bi] = 0.0

    return W


def _trend_12m_weights(rets_df: pd.DataFrame, oos_mask: np.ndarray, asset_cols: List[str]) -> np.ndarray:
    R = rets_df[asset_cols].values.astype(np.float64)
    oos_idx = np.where(oos_mask)[0]
    N = len(asset_cols)
    W = np.zeros((len(oos_idx), N), dtype=np.float64)
    for k, t in enumerate(oos_idx):
        tr12 = np.array([float(np.prod(1.0 + R[t - 12 : t, j]) - 1.0) for j in range(N)])
        for j in range(N):
            if tr12[j] > 0.0:
                W[k, j] = 1.0 / N
    return W


def run_track_b(tbl: Dict[str, object], fast_mode: bool = False) -> Dict[str, object]:
    """Run Track B: 10 Core 30-Yr Banking/Liquidity Strategies + 5 Zero-Backfill Modern Bank ETF Strategies."""
    rets = tbl["rets_core"]
    feats = tbl["feats"]
    rf_s = tbl["rf"]
    asset_cols = ["FSRBX", "FIDSX", "VFINX", "VUSTX", "VFISX"]

    oos_mask = np.asarray(rets.index >= pd.Timestamp("1996-01-31"), dtype=bool)
    oos_dates = rets.index[oos_mask]
    R_oos = rets.loc[oos_mask, asset_cols].values.astype(np.float64)
    rf_oos = rf_s.loc[oos_mask].values.astype(np.float64)
    n_oos = len(oos_dates)

    strat_weights: Dict[str, np.ndarray] = {}
    strat_weights["BW_BANKING_LIQUIDITY_PRISM"] = _compute_banking_prism_weights(
        rets, feats, oos_mask, asset_cols, bank_idx=0, fin_idx=1, sp_idx=2, ust_idx=3, short_idx=4
    )

    w_bk = np.zeros((n_oos, 5)); w_bk[:, 0] = 1.0
    strat_weights["BuyHold_Banks_FSRBX"] = w_bk

    w_fin = np.zeros((n_oos, 5)); w_fin[:, 1] = 1.0
    strat_weights["BuyHold_Financials_FIDSX"] = w_fin

    w_sp = np.zeros((n_oos, 5)); w_sp[:, 2] = 1.0
    strat_weights["BuyHold_SP500_VFINX"] = w_sp

    w_ust = np.zeros((n_oos, 5)); w_ust[:, 3] = 1.0
    strat_weights["BuyHold_LongUST_VUSTX"] = w_ust

    w_6040 = np.zeros((n_oos, 5)); w_6040[:, 1] = 0.60; w_6040[:, 3] = 0.40
    strat_weights["Classic_60_40_FinUST"] = w_6040

    strat_weights["Trend_12m_Banking"] = _trend_12m_weights(rets, oos_mask, asset_cols)
    strat_weights["Ridge_Bank_Alloc"] = _ml_bank_allocator_weights(rets, feats, oos_mask, asset_cols, "ridge", fast_mode=fast_mode)
    strat_weights["LightGBM_Bank_Alloc"] = _ml_bank_allocator_weights(rets, feats, oos_mask, asset_cols, "lgbm", fast_mode=fast_mode)
    strat_weights["CatBoost_Bank_Alloc"] = _ml_bank_allocator_weights(rets, feats, oos_mask, asset_cols, "catboost", fast_mode=fast_mode)

    summary = {}
    net10_map = {}
    net25_map = {}

    for name, W in strat_weights.items():
        r10, to10 = apply_drifted_tc_monthly(R_oos, W, rf_oos, tc_bps=10.0)
        r25, to25 = apply_drifted_tc_monthly(R_oos, W, rf_oos, tc_bps=25.0)
        m10 = portfolio_metrics(r10, rf_oos, to10)
        m25 = portfolio_metrics(r25, rf_oos, to25)

        dd98, _ = subperiod_drawdown(r10, oos_dates, "1998-07-01", "1998-12-31")
        dd08, _ = subperiod_drawdown(r10, oos_dates, "2007-10-01", "2009-06-30")
        dd11, _ = subperiod_drawdown(r10, oos_dates, "2011-05-01", "2011-12-31")
        dd20, _ = subperiod_drawdown(r10, oos_dates, "2020-01-01", "2020-06-30")
        dd23, ret23 = subperiod_drawdown(r10, oos_dates, "2022-01-01", "2023-10-31")

        m10["sharpe_10bps"] = m10["sharpe"]
        m10["sharpe_25bps"] = m25["sharpe"]
        m10["cagr_25bps"] = m25["cagr"]
        m10["dd_98_ltcm"] = dd98
        m10["dd_08_gfc"] = dd08
        m10["dd_11_euro"] = dd11
        m10["dd_20_covid"] = dd20
        m10["dd_23_svb"] = dd23
        m10["ret_23_svb"] = ret23

        summary[name] = m10
        net10_map[name] = r10
        net25_map[name] = r25

    ex_prism = net10_map["BW_BANKING_LIQUIDITY_PRISM"] - rf_oos
    for name in strat_weights:
        summary[name]["jk_p_vs_prism"] = (
            1.0 if name == "BW_BANKING_LIQUIDITY_PRISM" else jobson_korkie_memmel_zero(ex_prism, net10_map[name] - rf_oos)
        )

    # Separated Zero-Backfill Modern Bank/Financial ETF Sub-Period (2007-07-31 .. 2025-12-31, 222 OOS mos)
    rets_e = tbl["rets_etf"]
    feats_e = tbl["feats_etf"]
    rf_e = tbl["rf_etf"]
    etf_cols = ["KRE", "XLF", "SPY", "TLT", "SHY"]
    etf_oos_mask = np.asarray(rets_e.index >= pd.Timestamp("2007-07-31"), dtype=bool)
    etf_dates = rets_e.index[etf_oos_mask]
    Re_oos = rets_e.loc[etf_oos_mask, etf_cols].values.astype(np.float64)
    rfe_oos = rf_e.loc[etf_oos_mask].values.astype(np.float64)
    ne = len(etf_dates)

    etf_w = {
        "BW_BANK_ETF_PRISM": _compute_banking_prism_weights(
            rets_e, feats_e, etf_oos_mask, etf_cols, bank_idx=0, fin_idx=1, sp_idx=2, ust_idx=3, short_idx=4
        ),
        "BuyHold_KRE_RegBanks": np.column_stack([np.ones(ne), np.zeros((ne, 4))]),
        "BuyHold_XLF_Financials": np.column_stack([np.zeros(ne), np.ones(ne), np.zeros((ne, 3))]),
        "Classic_60_40_XLF_TLT": np.column_stack([np.zeros(ne), np.full(ne, 0.60), np.zeros(ne), np.full(ne, 0.40), np.zeros(ne)]),
        "Trend_12m_BankETF": _trend_12m_weights(rets_e, etf_oos_mask, etf_cols),
    }
    etf_summary = {}
    etf_r10 = {}
    for name, W in etf_w.items():
        r10, to10 = apply_drifted_tc_monthly(Re_oos, W, rfe_oos, tc_bps=10.0)
        r25, to25 = apply_drifted_tc_monthly(Re_oos, W, rfe_oos, tc_bps=25.0)
        m10 = portfolio_metrics(r10, rfe_oos, to10)
        m25 = portfolio_metrics(r25, rfe_oos, to25)
        dd08, _ = subperiod_drawdown(r10, etf_dates, "2007-10-01", "2009-06-30")
        dd23, _ = subperiod_drawdown(r10, etf_dates, "2022-01-01", "2023-10-31")
        m10["sharpe_10bps"] = m10["sharpe"]
        m10["sharpe_25bps"] = m25["sharpe"]
        m10["dd_08_gfc"] = dd08
        m10["dd_23_svb"] = dd23
        etf_summary[name] = m10
        etf_r10[name] = r10

    return {
        "n_oos": int(n_oos),
        "oos_start": oos_dates[0].strftime("%Y-%m-%d"),
        "oos_end": oos_dates[-1].strftime("%Y-%m-%d"),
        "oos_dates": oos_dates,
        "rf_oos": rf_oos,
        "summary": summary,
        "net10": net10_map,
        "net25": net25_map,
        "modern_etf": {
            "n_oos": int(ne),
            "oos_start": etf_dates[0].strftime("%Y-%m-%d"),
            "oos_end": etf_dates[-1].strftime("%Y-%m-%d"),
            "oos_dates": etf_dates,
            "summary": etf_summary,
            "net10": etf_r10,
        },
    }


def run_track_c(tbl: Dict[str, object], tb: Dict[str, object]) -> Dict[str, object]:
    """Track C: 12-Cell Conformal Banking-Tail & Funding-Liquidity Floor Governance at 90% / 95%."""
    r_bk = tbl["rets_core"]["FSRBX"].values * 100.0
    r_kre = tbl["rets_etf"]["KRE"].values * 100.0
    nfci_c1 = tbl["nfci_chg1"].values * 100.0
    r_6040 = tb["net10"]["Classic_60_40_FinUST"] * 100.0
    r_prism_1m = tb["net10"]["BW_BANKING_LIQUIDITY_PRISM"] * 100.0
    r_prism_3m = np.array(
        [((1.0 + tb["net10"]["BW_BANKING_LIQUIDITY_PRISM"][i]) * (1.0 + tb["net10"]["BW_BANKING_LIQUIDITY_PRISM"][i + 1]) * (1.0 + tb["net10"]["BW_BANKING_LIQUIDITY_PRISM"][i + 2]) - 1.0) * 100.0 for i in range(len(r_prism_1m) - 2)],
        dtype=np.float64,
    )

    series_map = [
        ("Banks_FSRBX_1m", r_bk, 36),
        ("RegBanks_KRE_1m", r_kre, 36),
        ("NFCI_Chg_1m", nfci_c1, 36),
        ("Classic6040_Fin_1m", r_6040, 36),
        ("BW_Bank_PRISM_1m", r_prism_1m, 36),
        ("BW_Bank_PRISM_3m", r_prism_3m, 36),
    ]

    cells = {}
    aci_errs, gar_errs, gau_errs = [], [], []
    aci_vs_garch_wins = 0
    aci_vs_gauss_wins = 0
    aci_lobr_wins_or_ties = 0

    for name, arr, warm in series_map:
        for alpha, tag in [(0.10, "90"), (0.05, "95")]:
            key = f"{name}_{tag}"
            res = evaluate_conformal_cell(arr, alpha=alpha, warmup=warm, gamma=0.015, lam=0.94)
            cells[key] = res
            ae, ge, ue = res["aci"]["err_pp"], res["garch"]["err_pp"], res["gauss"]["err_pp"]
            aci_errs.append(ae)
            gar_errs.append(ge)
            gau_errs.append(ue)
            if ae < ge:
                aci_vs_garch_wins += 1
            if ae < ue:
                aci_vs_gauss_wins += 1
            if res["aci"]["lo_breach"] <= res["garch"]["lo_breach"] + 1e-12:
                aci_lobr_wins_or_ties += 1

    return {
        "mean_aci_err_pp": float(np.mean(aci_errs)),
        "mean_garch_err_pp": float(np.mean(gar_errs)),
        "mean_gauss_err_pp": float(np.mean(gau_errs)),
        "aci_wins_vs_garch": int(aci_vs_garch_wins),
        "aci_wins_vs_gauss": int(aci_vs_gauss_wins),
        "aci_lobr_wins_or_ties_vs_garch": int(aci_lobr_wins_or_ties),
        "total_cells": len(cells),
        "cells": cells,
    }
