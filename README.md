# Spain's Solar Boom Is Eating Its Own Price

**Causal estimates of solar price cannibalisation in Southern Europe (2019–2024), translated into a full DCF for a 100 MW Spanish solar asset. Result: merchant solar is no longer bankable at +10 GW capacity expansion.**

<p align="center">
  <img src="figures/fig07_capture_ratio.png" width="780" alt="Solar capture ratio collapse in Spain 2019-2024"/>
</p>

The rapid deployment of solar in Spain, Italy, and Portugal has reshaped wholesale electricity prices. Because solar has near-zero marginal cost, it suppresses prices during the hours when it generates — which means solar plants progressively earn less per MWh than the baseload average. This project measures that cannibalisation causally and translates it into asset-level investment metrics.

## Headline result

| | 2019 | 2024 | +10 GW scenario |
|---|---:|---:|---:|
| Spanish solar capture ratio | 101.9% | **67.3%** | **42.7%** |
| Merchant Equity IRR (100 MW, 70% LTV) | — | +11.5% | **−7.0%** |
| Min DSCR | — | 1.49× | 0.72× (covenant breach by year 3) |

- **Causal IV identification of price suppression**: each 1 GW of solar capacity drops day-ahead prices by **€2.82/MWh**. Hausman test fails to reject exogeneity (p = 0.559).
- A 10-year PPA at €55/MWh eliminates the tail risk: Bear-case Equity IRR jumps from −7.5% to **+15.8%**.

## Why this is non-obvious

- **Cannibalisation is non-linear.** Capture ratio dropped 35 pp between 2019 and 2024 with solar share rising from 8% to 16%. The +10 GW projection takes solar share to ~25%, where the capture ratio falls below 50% — the regime in which merchant solar is structurally unviable.
- **The bankability constraint is structural, not contractual.** Under 70% LTV, *no hedge ratio* restores bankability because a 10-year PPA leaves years 11–18 of the debt tenor uncovered. Reducing leverage to 60% restores DSCR.
- **The model produces corner solutions (0% or 100% PPA), but practice clusters at 60–80%.** The gap reflects real-world frictions (counterparty risk, refinancing optionality, basis risk) that idealised optimisation misses.
- **Wind IV identification fails openly.** Continental wind capacity factor violates the exclusion restriction due to French market coupling; lagged Irish wind is weak by modern standards (F = 29 vs Lee et al. 2022 threshold F > 104). **The wind coefficient is not reported.** That's honest, not lazy.

## How it works

```
156,359 hours of metered generation & price data (Ember + Energy-Charts)
        ↓
  OLS fixed effects (country, year, month, hour)  ──→  2SLS IV (capacity instrument)
        ↓
  XGBoost out-of-sample forecasting + capture-ratio simulation
        ↓
  Full DCF with hourly capture prices + senior debt sizing
        ↓
  Dual sweep: LTV × PPA-coverage  →  hedge ratio optimisation
```

## Stack

Python · DuckDB · XGBoost · pandas · Streamlit · LaTeX

## Run it

```bash
pip install -r requirements.txt
python scripts/01_load_raw_to_duckdb.py
python scripts/02_market_overview_and_price_suppression.py
python scripts/02b_iv_endogeneity.py
python scripts/03_forecasting_and_investment.py
python scripts/06_hedge_ratio_optimization.py
streamlit run app.py
```

## More

- **Investment memo (PDF)**: [`paper/`](paper/)
- **All figures**: [`figures/`](figures/)
- **Data sources**: [Ember Climate](https://ember-climate.org), [Energy-Charts](https://www.energy-charts.info)
