"""
BW-BANKING-LIQUIDITY-PRISM: Full 3-Track + Dual-Cutoff Hostile Corruption Benchmark Runner
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from banking_data import load_banking_panel, load_manifest_count
from banking_engine import run_track_a, run_track_b, run_track_c

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_dual_cutoff_hostile_corruption(
    ta_clean: Dict[str, object],
    tb_clean: Dict[str, object],
    tc_clean: Dict[str, object],
    cutoffs=("2008-12-31", "2019-12-31"),
    fast_mode: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Overwrite ALL raw FRED/Yahoo inputs after each cutoff with +1e9 and verify 0.000000e+00 pre-cutoff drift."""
    out = {}
    for cut in cutoffs:
        cut_ts = pd.Timestamp(cut)
        tbl_c = load_banking_panel(corrupt_after=cut)
        ta_c = run_track_a(tbl_c, fast_mode=fast_mode)
        tb_c = run_track_b(tbl_c, fast_mode=fast_mode)
        tc_c = run_track_c(tbl_c, tb_c)

        # Track A pre-cutoff drift (strictly non-overlapping: feature date <= cut_ts AND target date <= cut_ts)
        max_a = 0.0
        for tk in ["A1_BankCreditCrunch_3m", "A2_BankCreditCrunch_6m", "A3_BankDrawdown_3m"]:
            h = ta_clean[tk]["horizon"]
            dts = ta_clean[tk]["oos_dates"]
            # A target at date d uses realized state at d + h months; keep strictly <= cut_ts - h months
            safe_cut = cut_ts - pd.DateOffset(months=h + 1)
            mask = np.asarray(dts <= safe_cut, dtype=bool)
            for m in ta_clean[tk]["preds"]:
                diff = float(np.max(np.abs(ta_clean[tk]["preds"][m][mask] - ta_c[tk]["preds"][m][mask])))
                if diff > max_a:
                    max_a = diff

        # Track B pre-cutoff drift (all months <= cut_ts)
        max_b = 0.0
        mask_b = np.asarray(tb_clean["oos_dates"] <= cut_ts, dtype=bool)
        for name in tb_clean["net10"]:
            diff = float(np.max(np.abs(tb_clean["net10"][name][mask_b] - tb_c["net10"][name][mask_b])))
            if diff > max_b:
                max_b = diff
        mask_e = np.asarray(tb_clean["modern_etf"]["oos_dates"] <= cut_ts, dtype=bool)
        if np.any(mask_e):
            for name in tb_clean["modern_etf"]["net10"]:
                diff = float(np.max(np.abs(tb_clean["modern_etf"]["net10"][name][mask_e] - tb_c["modern_etf"]["net10"][name][mask_e])))
                if diff > max_b:
                    max_b = diff

        # Track C pre-cutoff drift
        max_c = 0.0
        core_dates = load_banking_panel()["feats"].index
        etf_dates = load_banking_panel()["rets_etf"].index
        oos_dates = tb_clean["oos_dates"]
        cell_dates_map = {
            "Banks_FSRBX_1m": core_dates[36:],
            "RegBanks_KRE_1m": etf_dates[36:],
            "NFCI_Chg_1m": core_dates[36:],
            "Classic6040_Fin_1m": oos_dates[36:],
            "BW_Bank_PRISM_1m": oos_dates[36:],
            "BW_Bank_PRISM_3m": oos_dates[36:-2],
        }
        for key in tc_clean["cells"]:
            base = key.rsplit("_", 1)[0]
            dts_c = cell_dates_map[base]
            safe_c = cut_ts - pd.DateOffset(months=3) if base.endswith("_3m") else cut_ts
            mc = np.asarray(dts_c <= safe_c, dtype=bool)
            if np.any(mc):
                d_lo = float(np.max(np.abs(tc_clean["cells"][key]["aci_lo"][mc] - tc_c["cells"][key]["aci_lo"][mc])))
                d_hi = float(np.max(np.abs(tc_clean["cells"][key]["aci_hi"][mc] - tc_c["cells"][key]["aci_hi"][mc])))
                max_c = max(max_c, d_lo, d_hi)

        out[cut] = {
            "track_a_max_drift": max_a,
            "track_b_max_drift": max_b,
            "track_c_max_drift": max_c,
            "overall_max_drift": max(max_a, max_b, max_c),
        }
    return out


def main() -> None:
    t0 = time.time()
    tbl = load_banking_panel()
    print("Running Track A (3 banking-stress & liquidity tasks x 8 models, full ML)...", flush=True)
    ta = run_track_a(tbl, fast_mode=False)
    print("Running Track B (10 banking/liquidity strategies + 5 zero-backfill Modern ETF strategies)...", flush=True)
    tb = run_track_b(tbl, fast_mode=False)
    print("Running Track C (12-cell conformal banking-tail & liquidity-floor governance)...", flush=True)
    tc = run_track_c(tbl, tb)
    print("Running Dual-Cutoff (2008-12-31, 2019-12-31) Full-ML Hostile Corruption Audit...", flush=True)
    hc = run_dual_cutoff_hostile_corruption(ta, tb, tc, fast_mode=False)

    # Persist float64 NPZ for independent zero-shared-code OP-16 replay
    npz_dict = {
        "track_b_dates": np.array([d.strftime("%Y-%m-%d") for d in tb["oos_dates"]]),
        "track_b_rf": tb["rf_oos"],
        "etf_dates": np.array([d.strftime("%Y-%m-%d") for d in tb["modern_etf"]["oos_dates"]]),
    }
    for tk in ["A1_BankCreditCrunch_3m", "A2_BankCreditCrunch_6m", "A3_BankDrawdown_3m"]:
        npz_dict[f"ta_{tk}_y"] = ta[tk]["y_oos"]
        for m, arr in ta[tk]["preds"].items():
            npz_dict[f"ta_{tk}_p_{m}"] = arr
    for m, arr in tb["net10"].items():
        npz_dict[f"tb_r10_{m}"] = arr
        npz_dict[f"tb_r25_{m}"] = tb["net25"][m]
    for m, arr in tb["modern_etf"]["net10"].items():
        npz_dict[f"etf_r10_{m}"] = arr
    for k, cell in tc["cells"].items():
        npz_dict[f"tc_{k}_y"] = cell["y_eval"]
        npz_dict[f"tc_{k}_lo"] = cell["aci_lo"]
        npz_dict[f"tc_{k}_hi"] = cell["aci_hi"]

    np.savez(RES_DIR / "banking_oos.npz", **npz_dict)

    summary = {
        "benchmark": "BW-BANKING-LIQUIDITY-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "official_files_count": load_manifest_count(),
        "panel_span": tbl["panel_span"],
        "panel_months": tbl["panel_months"],
        "runtime_sec": round(time.time() - t0, 2),
        "hostile_corruption": hc,
        "track_a": {
            "mean_3task": ta["mean_3task"],
            "tasks": {
                tk: {
                    "n_oos": ta[tk]["n_oos"],
                    "pos_rate": ta[tk]["pos_rate"],
                    "oos_start": ta[tk]["oos_start"],
                    "oos_end": ta[tk]["oos_end"],
                    "horizon": ta[tk]["horizon"],
                    "summary": ta[tk]["summary"],
                }
                for tk in ["A1_BankCreditCrunch_3m", "A2_BankCreditCrunch_6m", "A3_BankDrawdown_3m"]
            },
        },
        "track_b": {
            "n_oos": tb["n_oos"],
            "oos_start": tb["oos_start"],
            "oos_end": tb["oos_end"],
            "summary": tb["summary"],
            "modern_etf": {
                "n_oos": tb["modern_etf"]["n_oos"],
                "oos_start": tb["modern_etf"]["oos_start"],
                "oos_end": tb["modern_etf"]["oos_end"],
                "summary": tb["modern_etf"]["summary"],
            },
        },
        "track_c": {
            "mean_aci_err_pp": tc["mean_aci_err_pp"],
            "mean_garch_err_pp": tc["mean_garch_err_pp"],
            "mean_gauss_err_pp": tc["mean_gauss_err_pp"],
            "aci_wins_vs_garch": tc["aci_wins_vs_garch"],
            "aci_wins_vs_gauss": tc["aci_wins_vs_gauss"],
            "aci_lobr_wins_or_ties_vs_garch": tc["aci_lobr_wins_or_ties_vs_garch"],
            "total_cells": tc["total_cells"],
            "cells": {
                k: {
                    "n_eval": v["n_eval"],
                    "nominal": v["nominal"],
                    "aci": v["aci"],
                    "garch": v["garch"],
                    "gauss": v["gauss"],
                }
                for k, v in tc["cells"].items()
            },
        },
    }
    (RES_DIR / "bw_banking_prism_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print crisp leaderboard summary
    print("\n=== TRACK A: 3-TASK MEAN AUROC & BRIER ===")
    for m, d in sorted(ta["mean_3task"].items(), key=lambda kv: -kv[1]["mean_auroc"]):
        a1 = ta["A1_BankCreditCrunch_3m"]["summary"][m]["auroc"]
        a2 = ta["A2_BankCreditCrunch_6m"]["summary"][m]["auroc"]
        a3 = ta["A3_BankDrawdown_3m"]["summary"][m]["auroc"]
        print(f"  {m:24s} | MeanAUC={d['mean_auroc']:.4f} ({a1:.4f}/{a2:.4f}/{a3:.4f}) | MeanBr={d['mean_brier']:.5f}")

    print("\n=== TRACK B: 30-YR BANKING & LIQUIDITY ALLOCATION (10 bps / 25 bps) ===")
    for m, d in sorted(tb["summary"].items(), key=lambda kv: -kv[1]["sharpe_10bps"]):
        print(
            f"  {m:26s} | CAGR={d['cagr']*100:+6.2f}% | Vol={d['vol']*100:4.1f}% | "
            f"SR10={d['sharpe_10bps']:+.3f} | SR25={d['sharpe_25bps']:+.3f} | "
            f"Cal={d['calmar']:+.2f} | MaxDD={d['max_dd']*100:+5.1f}% | "
            f"08GFC={d['dd_08_gfc']*100:+5.1f}% | 23SVB={d['dd_23_svb']*100:+5.1f}% | JK={d['jk_p_vs_prism']:.4f}"
        )

    print("\n=== TRACK B MODERN BANK ETF SUB-PERIOD (2007-07..2025-12, ZERO BACKFILL) ===")
    for m, d in sorted(tb["modern_etf"]["summary"].items(), key=lambda kv: -kv[1]["sharpe_10bps"]):
        print(
            f"  {m:24s} | CAGR={d['cagr']*100:+6.2f}% | SR10={d['sharpe_10bps']:+.3f} | "
            f"Cal={d['calmar']:+.2f} | MaxDD={d['max_dd']*100:+5.1f}% | 08GFC={d['dd_08_gfc']*100:+5.1f}% | 23SVB={d['dd_23_svb']*100:+5.1f}%"
        )

    print("\n=== TRACK C: 12-CELL CONFORMAL BANKING-TAIL GOVERNANCE ===")
    print(
        f"  ACI Mean Err = {tc['mean_aci_err_pp']:.2f} pp vs GARCH {tc['mean_garch_err_pp']:.2f} pp "
        f"({tc['aci_wins_vs_garch']}/12 wins) vs Gauss {tc['mean_gauss_err_pp']:.2f} pp ({tc['aci_wins_vs_gauss']}/12 wins)"
    )

    print("\n=== DUAL-CUTOFF HOSTILE CORRUPTION ===")
    for cut, d in hc.items():
        print(f"  {cut}: max_drift = {d['overall_max_drift']:.6e}")
    print(f"DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
