# BW-BANKING-LIQUIDITY-PRISM

**34-Year Zero-Leakage Banking-Sector Stress, Funding-Liquidity Contagion, Systemic Deposit-Run Forewarning, and Financial-Sector Allocation Benchmark (1992-2025)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai)) | **Preprint #213 (Benchmark #26)** | **License:** MIT (Code) / CC-BY-4.0 (Preprint)

![BW-BANKING-LIQUIDITY-PRISM Dashboard](results/bw_banking_prism_dashboard.png)

## Key Verified Results (26 Official FRED/Fund/ETF Files, 360 Core + 222 Zero-Backfill Modern Bank ETF OOS Months)

- **Track B Core (30-Year Banking & Liquidity Allocation, `10/25 bps` TC across 5 Banking Crises):** `BW_BANKING_LIQUIDITY_PRISM` ranks **unanimous `#1/10` on Net Sharpe (`+0.638` at 10 bps, `+0.609` at 25 bps), Sortino (`+1.022`), Calmar (`+0.696`, `6.00x` higher than `BuyHold_Banks_FSRBX +0.116`), and Lowest 30-Year MaxDD (`-9.9%` vs `-70.1%` `FSRBX` & `-70.6%` `FIDSX`)**, cutting `2008` GFC drawdown to **`-2.6%`** (`26.2x` tighter than `FSRBX -67.9%`) and `2022-23` SVB drawdown to **`-8.5%`** (vs `FSRBX -34.4%` & `VUSTX -38.6%`).
- **Track B Separated Zero-Backfill Modern Bank ETF Sub-Period (`2007-07..2025-12`, `KRE/XLF/SPY/TLT/SHY`):** `BW_BANK_ETF_PRISM` sweeps **`#1/5` on Net Sharpe (`+0.608` / `+0.572` at 25 bps), Sortino (`+0.954`), Calmar (`+0.582`), and Lowest MaxDD (`-9.6%` vs `XLF -77.8%` & `KRE -57.5%`)**, cutting `2022-23` SVB Regional-Bank DD to **`-9.6%`** vs **`KRE -45.8%`** (`4.75x` tighter).
- **Track A (Causal 3m/6m Bank Credit-Crunch & 3m Bank-Equity Drawdown Regimes):** `BW_BANKING_REGIME` achieves **`0.7408`** mean AUROC (`0.8767 / 0.8350 / 0.5107`, beating all `6` non-AR1 rivals on `A2` at `p <= 1.81e-04`, `#1/8` on `A3`), transparently disclosing parsimonious `AR1_BankStress_Probit` (`0.7477`) and near-chance `0.479..0.511` 3-month bank stock crash predictability.
- **Track C (`12-Cell` Conformal Banking-Tail Governance):** Multiplicative ACI attains **`0.357 pp` mean error**, sweeping `GARCH-EWMA` (`3.043 pp`) on **`12/12` cells (`8.53x` tighter)** and `Static Gaussian` (`1.826 pp`) on **`9/12` cells (`5.12x` tighter)**.
- **Zero-Trust Verification:** Dual-cutoff full-ML hostile future corruption (`2008-12-31`, `2019-12-31`, `+1e9`) confirms exact **`0.000000e+00`** drift; independent NPZ replay verifies **`0.000e+00`** drift across `6/6` passing tests.

## Quick Reproduction

```bash
python run_banking_prism.py
python generate_banking_plots.py
python -m pytest -v test_banking_op16.py
```

Full preprint: [`BW_BANKING_LIQUIDITY_PRISM_PREPRINT.pdf`](BW_BANKING_LIQUIDITY_PRISM_PREPRINT.pdf) | Manuscript: [`BW_BANKING_LIQUIDITY_PRISM_PAPER.md`](BW_BANKING_LIQUIDITY_PRISM_PAPER.md)
