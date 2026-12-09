# NovaFin: deploying ₹1,000 crore with machine learning

My implementation of the NovaFin integrated capstone for **Machine Learning in Finance (IIT Bombay PG)**. NovaFin, a
fictional Indian financial firm, must decide how to deploy ₹1,000 crore across lending, equities, derivatives,
strategic projects, trading and treasury. I built all nine modules plus a liquidity-stress layer, then an optimiser
that allocates the capital from each module's results alone.

This was a team project; this repository holds only my work. The team repository, with every member's version, is
[mepravintp/Machine-Learning-in-Finance-capstone-project](https://github.com/mepravintp/Machine-Learning-in-Finance-capstone-project).

**Deliverables:** [Capstone report (PDF)](deliverables/NovaFin_Capstone_Report.pdf) ·
[Board presentation (PDF)](deliverables/NovaFin_Board_Presentation.pdf)

## Highlights

- **End-to-end capital allocation.** Eleven notebooks feed one linear-programming allocator through a typed hand-off
  record (capacity, expected return, expected and stress loss, capital charge, RAROC). The allocator never sees a
  hand-typed number.
- **ML only where it earns its place.** Every model is tested against a simple benchmark on held-out data, with
  multiple-testing correction (Holm). ML beat the benchmark in one place, order-book execution timing (Module 7),
  and was weak for project success (Module 1). Everywhere else a rule, formula or equal weight won, and the
  recommendation says so.
- **Leakage-safe validation.** Time splits for transactions, whole-day blocks for the order book, monthly
  walk-forward with a 21-day gap for market data, repeated stratified CV elsewhere.
- **Finance, not just accuracy.** Decisions are scored in rupees: NPV/IRR/eNPV, expected credit loss, CLV, Sharpe,
  drawdown, VaR, Black–Scholes and Greeks, RAROC against a 15% hurdle.
- **Tested toolkit.** A shared package, `novakit`, with pytest coverage for splits, metrics, finance formulas and
  hand-offs.

## Answer to the Board

| Deploy | ₹ cr | Why |
|---|---|---|
| Equity sleeve (15 large caps, equal weight) with a 1-year 90% put floor | 346 | 12.8% expected after the floor; a 2020-style fall costs about 12%, not 37%; size capped by the least-traded stock |
| Strategic initiatives (30 projects) | 45 | 20.6% expected IRR net of failures |
| Liquidity reserve (Treasury bills) | 105 | Wholesale freeze plus a 10% deposit run in the worst month on record (LCR 1.0) |
| Options-book reserve | 0.03 | The written book's 2020-style loss after delta and vega hedging |
| Treasury bills, held for staged deployment | 505 | Nothing else in the data pays for its risk at a 15% hurdle |
| **Total** | **1,000** | **₹93 cr expected a year (9.3%); −₹0.6 cr in the combined stress year; ₹50 cr if every line hits its 99% loss** |

**Not funded.** Lending is priced at the hurdle (7.0–7.5% after expected losses) and enters only at a 10% hurdle.
Unhedged equity loses to the put floor, which removes two-thirds of the stress loss for 0.9 points of return.
High-frequency trading nets 0.6 bp a trade after fees, so its signal is used to time NovaFin's own orders instead.

## Modules

| # | Notebook | Module | Result |
|---|---|---|---|
| 00 | `00_setup_and_data_audit` | Data audit | Matches the blueprint's audit table; two refinements noted |
| 01 | `01_strategic_initiatives` | Strategic initiatives | Fund 30 projects (₹44.8 cr), review 7, reject 143 |
| 02 | `02_credit_risk` | Credit risk | Approve 1,600 loans (₹118.0 cr), review 2,403, reject 997; no ML edge on the hold-out |
| 03 | `03_fraud` | Fraud detection | Flag ₹24,700 and above: 4.4 alerts a day, saves ₹14.3 lakh a year; no model beats the rule |
| 04 | `04_churn_clv` | Churn and CLV | Call the 1,000 highest-CLV customers; break-even save rate 20.4%; no churn model beats the 1.78% base rate |
| 05 | `05_equity_returns` | Equity returns | No forecast ranks the stocks (IC −0.02 to +0.04, Holm p 1.00) |
| 06 | `06_portfolio` | Portfolio optimisation | Hold equal weight; no optimiser beats it gross or net; capacity ₹346 cr |
| 07 | `07_hft` | High-frequency order book | Logistic model on 26 book features cuts log loss 11.6%; as an execution aid it saves 1.31 bp per order (validated ML edge) |
| 08 | `08_options` | Derivatives | Black–Scholes prices within noise (R² 0.998); delta-vega hedging cuts a 2020-style loss from 128% to 17% of premium |
| 09 | `09_liquidity_stress` | Liquidity reserve | Freeze plus 10% run needs ₹215 cr over 30 days against a ₹114 cr buffer: ring-fence ₹105 cr |
| 10 | `10_allocation` | Integrated allocation | LP on the hand-offs produces the Board answer above |

## Repository layout

```
src/novakit/     shared toolkit imported by every notebook
  config.py      paths, data loading, seed 42, locked assumptions
  splits.py      repeated stratified CV, time split, whole-day blocks, walk-forward with a gap
  evaluate.py    classification and regression metrics, calibration, cost curve, rank IC
  explain.py     coefficients, SHAP top drivers, individual cases
  finance.py     NPV, IRR, eNPV, ECL, CLV, Sharpe, drawdown, VaR, Black–Scholes, Greeks, implied vol, RAROC
  handoff.py     writes and reads each module's hand-off record
notebooks/       00 → 10, run in order
results/         per-module hand-off JSON and result tables
figures/         per-module charts
tests/           pytest suite for the toolkit
deliverables/    final report and Board presentation
```

## Stack

Python · pandas · NumPy · SciPy · scikit-learn · statsmodels · XGBoost · SHAP · matplotlib · seaborn · Jupyter · pytest

## Running it

```bash
pip install -r requirements.txt
python -m pytest                       # toolkit tests
export NOVAFIN_DATA=/path/to/csvs      # the course dataset (not included)
jupyter lab notebooks/                 # run 00 → 10 in order, from inside notebooks/
```

The course dataset is not redistributed here. It lives in the team repository under `novafin_capstone/data/`; point
`NOVAFIN_DATA` at that folder. All results and figures are committed, so the notebooks and tables can be read
without re-running anything.

## Conventions

- Seed 42 everywhere.
- Every module ends with `handoff.write_handoff(...)`; RAROC is always computed, never typed.
- XGBoost stands in for LightGBM in Module 5.
