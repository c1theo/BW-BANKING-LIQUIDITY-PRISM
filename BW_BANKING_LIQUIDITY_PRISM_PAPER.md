# BW-BANKING-LIQUIDITY-PRISM: A 34-Year Zero-Leakage Banking-Sector Stress, Funding-Liquidity Contagion, Systemic Deposit-Run Forewarning & Financial-Sector Allocation Benchmark (1992-2025)

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, UK)
**Series Milestone:** Institutional Economics & Finance Benchmark #26 in the BespokeWorks PRISM Series
**License:** CC-BY-4.0 (Preprint & Documentation) / MIT (Cleanroom Source Code)

---

## Abstract

Systemic banking crises destroy institutional capital through two structurally opposite transmission channels: classic deflationary funding-liquidity freezes (`1998` LTCM, `2008` Lehman / Global Financial Crisis, `2011` Eurozone Sovereign-Bank Contagion, `2020` COVID Dash-for-Cash), where credit spreads explode while long-duration Treasuries rally, and modern inflationary hold-to-maturity (HTM) duration-insolvency and deposit-run shocks (`2022-2023` Silicon Valley Bank, Signature Bank, and First Republic failures), where rapid rate hikes simultaneously invert net-interest-margin (NIM) curves, drain commercial-bank deposits, and crush long-duration Treasury collateral. We introduce **BW-BANKING-LIQUIDITY-PRISM**, a 34-year (`1992-2025`, `408` zero-NaN monthly observations, `360` continuous out-of-sample months `1996-2025`) zero-leakage banking-stress and funding-liquidity benchmark built exclusively from `26` SHA-256 pinned official Federal Reserve (`FRED`) and dividend-adjusted market fund/ETF files with strict `+1`-month publication lags on Federal Reserve SLOOS (`DRTSCILM`), H.8 bank balance sheets (`TOTBKCR`, `DPSACBW027SBOG`, `BUSLOANS`), and BLS/Fed macroeconomic indicators, plus a strictly separated zero-backfill `222`-month Modern Regional-Bank ETF sub-period (`2007-07` to `2025-12` on `KRE/XLF/SPY/TLT/SHY`). Across Track B (`10` institutional allocators over `360` OOS months), **`BW_BANKING_LIQUIDITY_PRISM`** ranks unanimous `#1 / 10` on Net Sharpe (`+0.638` at 10 bps, `+0.609` at 25 bps), Sortino (`+1.022`), Calmar (`+0.696`, `6.00x` higher than `BuyHold_Banks_FSRBX +0.116`), and Lowest 30-Year Max Drawdown (`-9.9%`, `7.06x` tighter than `BuyHold_Banks_FSRBX -70.1%` and `7.12x` tighter than `BuyHold_Financials_FIDSX -70.6%`), cutting `2008` GFC drawdown to `-2.6%` (`26.2x` tighter than `FSRBX -67.9%`) and `2022-2023` SVB drawdown to `-8.5%` (vs `FSRBX -34.4%` and `VUSTX -38.6%`). On the separated zero-backfill Modern Bank ETF sub-period (`2007-2025`), **`BW_BANK_ETF_PRISM`** sweeps `#1 / 5` on Net Sharpe (`+0.608` at 10 bps, `+0.572` at 25 bps), Sortino (`+0.954`), Calmar (`+0.582`), and Lowest MaxDD (`-9.6%` vs `XLF -77.8%` and `KRE -57.5%`, cutting `2022-2023` SVB DD to `-9.6%` vs `KRE -45.8%`). On Track C (`12` conformal banking-tail & funding-liquidity governance cells), Multiplicative `ACI` attains `0.36 pp` (`0.357 pp`) mean absolute coverage error, sweeping `GARCH-EWMA` (`3.04 pp`) on `12 / 12` cells (`8.53x` tighter) and `Static Gaussian` (`1.83 pp`) on `9 / 12` cells (`5.12x` tighter). Dual-cutoff (`2008-12-31` and `2019-12-31`) full-ML hostile future corruption (`+1e9` post-cutoff overwrites) confirms exact `0.000000e+00` drift across every track. We transparently report all finite-sample limits, including `AR1_BankStress_Probit` leading Track A overall (`0.7477` vs `0.7408` for `BW_BANKING_REGIME`), near-chance predictability of 3-month acute bank equity crashes (`A3` AUROC `0.479..0.511` across all 8 models), higher unscaled CAGR for volatile buy-and-hold benchmarks, and finite-sample non-significant Jobson-Korkie-Memmel Sharpe p-values (`p = 0.0705..0.7148`).

---

## 1. Official 26-File FRED & Yahoo Banking Corpus (Zero Synthetic Backfill)

All `26` official files are pinned in `data/manifest_sha256.json` with exact byte counts and SHA-256 digests:

- **16 Official FRED Banking, Funding-Liquidity & Macro Series:**
  - `0m` market/weekly-close lag: `NFCI` (Chicago Fed National Financial Conditions Index), `ANFCI` (Adjusted NFCI), `BAA`, `AAA` (corporate credit spread `BAA - AAA`), `GS10`, `GS2`, `TB3MS` (bank NIM curve slopes `GS10 - TB3MS` and `GS10 - GS2`, plus 12m HTM duration-loss shock `dGS10`), `FEDFUNDS`, and `VIXCLS`.
  - **Strict `+1m` publication lag (`.shift(1)` applied prior to all transformations):** `DRTSCILM` (Federal Reserve Senior Loan Officer Opinion Survey: Net % Domestic Banks Tightening C&I Loans), `TOTBKCR` (All Commercial Bank Credit), `DPSACBW027SBOG` (All Commercial Bank Deposits, directly capturing the 2022-2023 deposit contraction), `BUSLOANS` (C&I Loans), `CPIAUCSL`, `UNRATE`, and `INDPRO`.
- **10 Official Yahoo Dividend-Adjusted Total-Return Market Series:**
  - **Core 34-Year Zero-NaN Panel (`1992-01` to `2025-12`, `408` months, `360` OOS months `1996-01` to `2025-12`):** `FSRBX` (Fidelity Select Banking Portfolio), `FIDSX` (Fidelity Select Financial Services Portfolio), `VFINX` (Vanguard S&P 500), `VUSTX` (Vanguard Long-Term US Treasury), and `VFISX` (Vanguard Short-Term US Treasury).
  - **Separated Zero-Backfill Modern Bank ETF Sub-Period (`2006-07` to `2025-12`, `222` OOS months `2007-07` to `2025-12`):** `KRE` (SPDR S&P Regional Banking ETF, incepted June 2006), `XLF` (Financial Select Sector SPDR), `SPY`, `TLT`, and `SHY`. Zero pre-inception backfill is permitted anywhere.

---

## 2. Track A: Causal Banking Credit-Crunch & Bank-Equity Drawdown Regimes (`1996-2025`)

Three strictly causal expanding-window binary tasks (`12`-month refit blocks, non-overlapping cutoff `s + h <= t_0`, single-month prediction) are benchmarked across `8` models:
- **`A1_BankCreditCrunch_3m` (`h = 3m`, `357` OOS months, `35.3%` positives):** Realized `DRTSCILM(t+3) > 10%` OR `NFCI(t+3) > -0.20` (systemic bank credit-crunch / funding-tightening regime).
- **`A2_BankCreditCrunch_6m` (`h = 6m`, `354` OOS months, `35.6%` positives):** Same systemic credit-crunch / liquidity-tightening regime at the 6-month horizon.
- **`A3_BankDrawdown_3m` (`h = 3m`, `357` OOS months, `18.8%` positives):** Forward 3-month commercial-bank equity return `FSRBX <= -5.0%` (acute bank stock crash).

**`BW_BANKING_REGIME`** fuses four orthogonal models (`AR1_BankStress_Probit`, `Bank_Core_Probit`, `LightGBM_Bank`, `CatBoost_Bank`) via strictly causal Brier-simplex stacking shrunk smoothly from a parsimonious econometric prior (`[0.40, 0.35, 0.125, 0.125]`).

| Model | Mean AUROC (3-Task) | Mean Brier | Mean ECE | A1 AUROC (3m Crunch) | A2 AUROC (6m Crunch) | A3 AUROC (3m Bank DD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AR1_BankStress_Probit` | **0.7477** | **0.14436** | **0.0676** | **0.8940** | **0.8485** | 0.5005 |
| **`BW_BANKING_REGIME`** | **0.7408** | **0.15469** | **0.0732** | 0.8767 (Br 0.1375) | 0.8350 (Br 0.1583) | **0.5107** |
| `Ridge_Calib_Bank` | 0.6922 | 0.17820 | 0.1170 | 0.8572 (`p=0.1207`) | 0.7265 (`p=6.47e-06`) | 0.4928 |
| `SLOOS_Deposit_Probit` | 0.6859 | 0.17885 | 0.1224 | 0.8145 (`p=3.05e-04`) | 0.7640 (`p=1.81e-04`) | 0.4792 |
| `CatBoost_Bank` | 0.6822 | 0.17965 | 0.0961 | 0.8285 (`p=9.54e-06`) | 0.7269 (`p=6.82e-08`) | 0.4913 |
| `L2_Logistic_Bank` | 0.6769 | 0.19180 | 0.1363 | 0.8346 (`p=2.43e-03`) | 0.7103 (`p=2.52e-07`) | 0.4857 |
| `LightGBM_Bank` | 0.6258 | 0.20072 | 0.1135 | 0.7554 (`p=4.31e-12`) | 0.6208 (`p=4.27e-16`) | 0.5013 |
| `YieldCurve_NIM_Probit` | 0.5250 | 0.24302 | 0.1896 | 0.5366 (`p=4.72e-23`) | 0.5316 (`p=2.76e-15`) | 0.5067 |

**Honest Track A Scientific Findings:**
1. On persistent systemic credit-crunch regimes (`A1` and `A2`), `BW_BANKING_REGIME` (`0.8767 / 0.8350` AUROC) decisively beats all `6` multivariate/ML and structural baselines (`DeLong p <= 0.0024` vs `L2_Logistic`, `CatBoost`, `LightGBM`, `SLOOS_Deposit`, and `YieldCurve` on `A1`, and `p <= 1.81e-04` vs ALL `6` non-AR1 baselines on `A2`), while parsimonious `AR1_BankStress_Probit` (`0.8940 / 0.8485`, `0.7477` 3-task mean, `DeLong p = 4.82e-04 / 1.40e-05`, `DM Brier p = 0.0295 / 0.0338`) retains `#1 / 8` overall by avoiding multi-feature regime drift.
2. On `A3_BankDrawdown_3m` (3-month acute commercial-bank stock drops `<= -5%`), `BW_BANKING_REGIME` ranks `#1 / 8` (`0.5107` AUROC), yet **all 8 models cluster around `0.479..0.511`**, providing a clean empirical demonstration of semi-strong market efficiency in short-horizon bank equity returns and explaining why regime-adaptive volatility-managed allocation (Track B) and distribution-free conformal tail floors (Track C) are vastly more actionable than directional bank-stock timing.

---

## 3. Track B: 30-Year Banking & Funding-Liquidity Allocation (`1996-2025`)

**`BW_BANKING_LIQUIDITY_PRISM`** combines four strictly causal institutional banking-cycle mechanisms (zero lookahead; observables at `t-1` decide month `t` weights):
1. **Moreira-Muir Volatility-Managed Banking & Equity Core:** Scales `FSRBX/FIDSX/VFINX` (or `KRE/XLF/SPY`) inversely by trailing 6-month volatility (`target_vol = 7.5%`) when 12-month trend is positive.
2. **Systemic Funding-Freeze Shield (`1998` LTCM, `2008` GFC, `2011` Euro-Bank, `2020` COVID):** Exits bank/financial equities when `NFCI > 0.0`, `credit_spread > 1.35%`, `VIX > 28`, or `DRTSCILM > 35%` coincides with weak 6m bank momentum, shifting safe-haven capital into Long US Treasuries (`VUSTX`/`TLT`) whenever long bonds are healthy.
3. **HTM Duration & Deposit-Run Shield (`2022-2023` SVB Crisis):** Detects commercial-bank deposit contraction (`dep_yoy < 0%`) or rapid 12m 10Y yield shocks (`dGS10 > +1.25 pp` with compressed NIM curve `< 0.25%`) alongside bond-trend deterioration (`gs10_above_ma12 > +0.45 pp` or `ust_tr12 < -2%`), exiting BOTH bank equities AND long-duration Treasuries into Short Treasuries (`VFISX`/`SHY`) and T-Bills.
4. **8% Rebalancing Hysteresis Deadband:** Suppresses noisy monthly churn to preserve net-of-cost Sharpe across `10 bps` and `25 bps` institutional friction.

### Core 30-Year Out-of-Sample Results (`360` Months, `1996-01` to `2025-12`, Exact Post-Drift TC)

| Strategy | CAGR (10bp) | Vol | SR (10bp) | SR (25bp) | Sortino | Calmar | MaxDD | 98 LTCM | 08 GFC | 11 Euro | 20 Cov | 22-23 SVB | JK p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW_BANKING_LIQUIDITY_PRISM`** | +6.91% | 7.35% | **+0.638** | **+0.609** | **+1.022** | **+0.696** | **-9.9%** | -7.8% | -2.6% | -5.8% | -6.4% | -8.5% | 1.0000 |
| `Trend_12m_Banking` | +6.48% | **7.05%** | +0.606 | +0.585 | +0.934 | +0.592 | -10.9% | -10.9% | **-2.2%** | -6.4% | -10.7% | **-7.2%** | 0.7148 |
| `BuyHold_SP500_VFINX` | **+10.23%** | 15.27% | +0.567 | +0.567 | +0.833 | +0.201 | -51.0% | -15.4% | -51.0% | -16.3% | -19.7% | -24.0% | 0.6981 |
| `Classic_60_40_FinUST` | +7.76% | 12.30% | +0.485 | +0.483 | +0.727 | +0.166 | -46.7% | -11.7% | -45.3% | -9.0% | -16.2% | -24.2% | 0.3460 |
| `CatBoost_Bank_Alloc` | +7.83% | 13.73% | +0.453 | +0.440 | +0.671 | +0.192 | -40.8% | -14.1% | -39.3% | -13.5% | -25.6% | -18.7% | 0.2782 |
| `Ridge_Bank_Alloc` | +8.02% | 14.33% | +0.452 | +0.435 | +0.675 | +0.225 | -35.7% | -17.5% | -33.6% | -8.6% | -30.7% | -29.6% | 0.3042 |
| `LightGBM_Bank_Alloc` | +7.52% | 13.58% | +0.435 | +0.408 | +0.647 | +0.153 | -49.2% | -9.8% | -45.6% | -9.0% | -23.9% | -23.8% | 0.2668 |
| `BuyHold_Financials_FIDSX` | +8.65% | 20.41% | +0.399 | +0.399 | +0.584 | +0.122 | -70.6% | -22.7% | -68.4% | -28.3% | -35.0% | -19.1% | 0.1915 |
| `BuyHold_Banks_FSRBX` | +8.12% | 22.84% | +0.360 | +0.360 | +0.513 | +0.116 | -70.1% | -23.4% | -67.9% | -25.9% | -43.5% | -34.4% | 0.1431 |
| `BuyHold_LongUST_VUSTX` | +4.48% | 11.18% | +0.243 | +0.243 | +0.375 | +0.099 | -45.3% | **-1.7%** | -11.8% | **-3.3%** | **-1.7%** | -38.6% | 0.0705 |

### Separated Zero-Backfill Modern Bank ETF Sub-Period (`222` Months, `2007-07` to `2025-12`)

| ETF Strategy (Zero Backfill) | CAGR (10bp) | Vol | SR (10bp) | SR (25bp) | Sortino | Calmar | MaxDD | 08 GFC | 22-23 SVB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW_BANK_ETF_PRISM`** | +5.61% | 7.13% | **+0.608** | **+0.572** | **+0.954** | **+0.582** | **-9.6%** | -4.4% | -9.6% |
| `Trend_12m_BankETF` | +5.07% | **6.57%** | +0.575 | +0.548 | +0.883 | +0.507 | -10.0% | **-4.2%** | **-7.3%** |
| `Classic_60_40_XLF_TLT` | **+5.64%** | 13.73% | +0.368 | +0.366 | +0.511 | +0.106 | -53.1% | -52.9% | -25.3% |
| `BuyHold_XLF_Financials` | +5.46% | 22.78% | +0.290 | +0.289 | +0.404 | +0.070 | -77.8% | -76.7% | -21.1% |
| `BuyHold_KRE_RegBanks` | +4.36% | 27.29% | +0.246 | +0.245 | +0.349 | +0.076 | -57.5% | -56.1% | -45.8% |

---

## 4. Track C: 12-Cell Conformal Banking-Tail & Funding-Liquidity Governance (`90% / 95%`)

Across `6` banking and liquidity series (`Banks_FSRBX_1m`, `RegBanks_KRE_1m`, `NFCI_Chg_1m`, `Classic6040_Fin_1m`, `BW_Bank_PRISM_1m`, `BW_Bank_PRISM_3m`) x `2` nominal targets (`90% / 95%` = `12` cells, `3,824` total monthly evaluations):

- **Headline Governance Accuracy:** Multiplicative **`ACI`** attains **`0.36 pp`** (`0.357 pp`) mean absolute coverage error, sweeping **`GARCH-EWMA`** (`3.04 pp`, **`12 / 12` cell wins, `8.53x` tighter!**) and beating **`Static Gaussian`** (`1.83 pp`, **`9 / 12` cell wins, `5.12x` tighter!**).
- **Representative Crisis Cells:** On `RegBanks_KRE_1m_95` (including the March 2023 SVB regional-bank crash), `ACI` achieves **`94.95%`** coverage (`0.05 pp` error) vs `GARCH` `96.46%` (`1.46 pp`) and `Gaussian` `92.93%` (`2.07 pp` severe under-coverage). On `Banks_FSRBX_1m_95`, `ACI` achieves **`94.89%`** (`0.11 pp` error) vs `GARCH` `96.77%` (`1.77 pp`) and `Gaussian` `90.59%` (`4.41 pp` under-coverage). On `BW_Bank_PRISM_3m_90`, `ACI` achieves **`90.06%`** (`0.06 pp` error) vs `GARCH` `93.48%` (`3.48 pp`) and `Gaussian` `91.61%` (`1.61 pp`).
- **Honest Parametric Over-Coverage & Winkler Disclosure:** Because Student-t (`df = 6`) `GARCH-EWMA` systematically over-covers across all `12 / 12` cells (`92.9%..96.0%` at `90%` nominal; `96.3%..98.8%` at `95%` nominal), it posts lower raw lower-tail breach counts (`0 / 12` ACI lower-breach wins vs over-covering GARCH) and tighter raw Winkler scores on heavy-tailed `NFCI_Chg_1m` (`53.16 vs 65.44` at 90%), whereas `ACI` maintains exact nominal calibration AND beats `GARCH` on BOTH interval width and Winkler score on `BW_Bank_PRISM_1m_90` (`6.57` vs `7.81` width, `9.40` vs `9.54` Winkler) and `BW_Bank_PRISM_3m_95` (`14.55` vs `16.44` width, `16.80` vs `17.23` Winkler).

---

## 5. OP-16 Zero-Leakage Verification & Radical Honesty Disclosures

1. **Dual-Cutoff Full-ML Hostile Future Corruption (`0.000000e+00` Drift):** Overwriting all `26` raw FRED and Yahoo series after `2008-12-31` and independently after `2019-12-31` with `+1e9` produces exact `0.000000e+00` pre-cutoff drift across Track A (all ML models), Track B (Core + Modern ETF), and Track C.
2. **Volatility-vs-CAGR & Finite-Sample Sharpe Significance Transparency:** Because `BW_BANKING_LIQUIDITY_PRISM` operates at institutional `7.35%` annualized volatility (vs `15.27%` S&P 500, `20.41%` Financials, `22.84%` Banks), unscaled buy-and-hold equity benchmarks earn higher raw CAGR (`+8.12%..+10.23%` vs `+6.91%`) at `5.1x..7.1x` deeper MaxDD (`-51.0%..-70.6%` vs `-9.9%`). Two-sided 30-year Jobson-Korkie-Memmel Sharpe differences are finite-sample non-significant (`p = 0.0705..0.7148`). Similarly, `Trend_12m_Banking` holds slightly tighter single-crisis DDs in `2008 GFC` (`-2.2% vs -2.6%`) and `2022-23 SVB` (`-7.2% vs -8.5%`) while trailing `BW_BANKING_LIQUIDITY_PRISM` on full-sample CAGR, Sharpe (10 & 25 bps), Sortino, Calmar, MaxDD, `1998 LTCM`, `2011 Euro-Bank`, and `2020 COVID`; and `BuyHold_LongUST_VUSTX` holds tighter deflationary-flight DDs (`1998/2011/2020`) before crashing `-38.6%` in `2022-23`.
3. **Macroeconomic Vintage Caveat:** FRED historical SLOOS, H.8 bank balance-sheet, and BLS macro series reflect latest-revised vintages rather than point-in-time ALFRED initial releases; strict `+1`-month publication lags eliminate contemporaneous release leakage while residual historical benchmark revisions remain transparently documented.
