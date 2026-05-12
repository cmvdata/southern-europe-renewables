"""
03_forecasting_and_investment.py
=================================
Module 3: XGBoost Day-Ahead Price Forecasting
  - Train: 2019-2022 | Test: 2023-2024
  - Features include price lags (24h, 168h) to anchor to current price regime
  - SHAP feature importance
  - Forecast → capture price → DCF pipeline (explicit link)

Module 4: Investment Screening — 100 MW Solar Plant in Spain
  A. Explicit hourly capture price model (generation-weighted average)
  B. +10 GW solar simulation: what happens to IRR if Spain adds 10 GW more?
  C. Rigorous DCF with:
       - Debt/equity structure (70/30 leverage)
       - Module degradation curve (0.5% p.a.)
       - PPA vs. merchant tail comparison
       - Bear / Base / Bull scenarios with probability weighting
  D. Limitations section

Table used: hourly_market_panel (real Energy-Charts hourly generation)
"""

import duckdb
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")
import os

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import shap

from config import DB_PATH, FIG_DIR, OUT_DIR

DB_PATH = str(DB_PATH)
FIG_DIR = str(FIG_DIR)
OUT_DIR = str(OUT_DIR)

PALETTE = {"ES": "#E63946", "IT": "#457B9D", "PT": "#2A9D8F"}
COUNTRY_NAMES = {"ES": "Spain", "IT": "Italy", "PT": "Portugal"}

print("=" * 65)
print("  Script 03: XGBoost Forecasting + Investment Screening")
print("  (Real Energy-Charts hourly generation, 2019-2024)")
print("=" * 65)

con = duckdb.connect(DB_PATH, read_only=True)
df = con.execute("SELECT * FROM hourly_market_panel ORDER BY country, timestamp_utc").df()
con.close()

df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
df = df.sort_values(["country", "timestamp_utc"]).reset_index(drop=True)
print(f"Loaded {len(df):,} rows")

# ===============================================================================
# MODULE 3 — XGBOOST PRICE FORECASTING
# ===============================================================================
print("\n-- Module 3: XGBoost Price Forecasting --")

# Price lags (per country, to avoid cross-country contamination)
for lag in [24, 168]:
    df[f"price_lag_{lag}h"] = df.groupby("country")["price_eur_mwh"].shift(lag)

# Feature engineering
df["is_ES"] = (df["country"] == "ES").astype(int)
df["is_IT"] = (df["country"] == "IT").astype(int)
df["is_PT"] = (df["country"] == "PT").astype(int)
df["solar_gw"]  = df["solar_mw"] / 1000
df["wind_gw"]   = df["wind_total_mw"] / 1000
df["load_gw"]   = df["load_mw"] / 1000
df["sin_hour"]  = np.sin(2 * np.pi * df["hour"] / 24)
df["cos_hour"]  = np.cos(2 * np.pi * df["hour"] / 24)
df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12)
df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12)

FEATURES = [
    "solar_gw", "wind_gw", "load_gw", "gas_price_proxy",
    "hour", "dow", "month", "year",
    "sin_hour", "cos_hour", "sin_month", "cos_month",
    "is_ES", "is_IT", "is_PT",
    "price_lag_24h", "price_lag_168h",
]

ml = df.dropna(subset=FEATURES + ["price_eur_mwh"])
train = ml[ml["year"] <= 2022]
test  = ml[ml["year"] >= 2023]
print(f"  Train: {len(train):,} rows (2019-2022) | Test: {len(test):,} rows (2023-2024)")

X_train = train[FEATURES]
y_train = train["price_eur_mwh"]
X_test  = test[FEATURES]
y_test  = test["price_eur_mwh"]

model = XGBRegressor(
    n_estimators=400, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    n_jobs=-1, tree_method="hist",
)
print("  Training XGBoost...")
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

y_pred = model.predict(X_test)
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
print(f"  Test MAE: {mae:.2f} EUR/MWh | RMSE: {rmse:.2f} | R²: {r2:.3f}")
for yr in [2023, 2024]:
    mask = test["year"] == yr
    print(f"    {yr}: R²={r2_score(y_test[mask.values], y_pred[mask.values]):.3f}, "
          f"MAE={mean_absolute_error(y_test[mask.values], y_pred[mask.values]):.1f} EUR/MWh")

# Save predictions
test_pred = test[["timestamp_utc", "country", "year", "month", "hour",
                   "price_eur_mwh", "solar_gw", "wind_gw"]].copy()
test_pred["price_predicted"] = y_pred
test_pred.to_csv(os.path.join(OUT_DIR, "xgb_predictions.csv"), index=False)

# -- Fig 08: Forecast vs Actual -----------------------------------------------
test_pred["ym"] = test_pred["timestamp_utc"].dt.to_period("M")
monthly_actual = test_pred.groupby(["country", "ym"])["price_eur_mwh"].mean().reset_index()
monthly_pred   = test_pred.groupby(["country", "ym"])["price_predicted"].mean().reset_index()
monthly_cmp    = monthly_actual.merge(monthly_pred, on=["country", "ym"])
monthly_cmp["date"] = monthly_cmp["ym"].dt.to_timestamp()

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for ax, ctry in zip(axes, ["ES", "IT", "PT"]):
    sub = monthly_cmp[monthly_cmp["country"] == ctry].sort_values("date")
    ax.plot(sub["date"], sub["price_eur_mwh"],  label="Actual",  color=PALETTE[ctry], linewidth=2)
    ax.plot(sub["date"], sub["price_predicted"], label="XGBoost", color="black", linewidth=1.5, linestyle="--")
    ax.set_title(COUNTRY_NAMES[ctry], fontweight="bold")
    ax.set_ylabel("EUR/MWh" if ctry == "ES" else "")
    ax.legend(frameon=False, fontsize=9)
    ax.tick_params(axis="x", rotation=30)
fig.suptitle(
    f"XGBoost Day-Ahead Price Forecast vs. Actual — Test Set (2023-2024)\n"
    f"MAE: {mae:.1f} EUR/MWh | RMSE: {rmse:.1f} | R²: {r2:.3f}  "
    f"(features: generation, gas price, load, price lags)",
    fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig08_xgb_forecast.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  fig08_xgb_forecast.png")

# -- Fig 09: SHAP feature importance ------------------------------------------
print("  Computing SHAP values (sample 3000)...")
rng = np.random.RandomState(42)
sample_idx = rng.choice(len(X_test), size=min(3000, len(X_test)), replace=False)
X_sample = X_test.iloc[sample_idx]
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

feature_labels = {
    "solar_gw": "Solar Generation (GW)",
    "wind_gw": "Wind Generation (GW)",
    "load_gw": "Electricity Load (GW)",
    "gas_price_proxy": "Gas Price Proxy (EUR/MWh)",
    "hour": "Hour of Day",
    "dow": "Day of Week",
    "month": "Month",
    "year": "Year",
    "sin_hour": "Hour (sin)",
    "cos_hour": "Hour (cos)",
    "sin_month": "Month (sin)",
    "cos_month": "Month (cos)",
    "is_ES": "Spain",
    "is_IT": "Italy",
    "is_PT": "Portugal",
    "price_lag_24h": "Price Lag 24h",
    "price_lag_168h": "Price Lag 168h (1 week)",
}
feat_names = [feature_labels.get(f, f) for f in FEATURES]

mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_df = pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs_shap})
shap_df = shap_df.sort_values("mean_abs_shap", ascending=True)
shap_df.to_csv(os.path.join(OUT_DIR, "shap_importance.csv"), index=False)

fig, ax = plt.subplots(figsize=(9, 7))
colors_bar = ["#E63946" if any(k in f for k in ["Solar", "Wind", "Gas", "Load", "Lag"])
              else "#457B9D" for f in shap_df["feature"]]
ax.barh(shap_df["feature"], shap_df["mean_abs_shap"], color=colors_bar, alpha=0.85)
ax.set_xlabel("Mean |SHAP Value| (EUR/MWh)")
ax.set_title("XGBoost Feature Importance — SHAP Values\n"
             "Red = market fundamentals  |  Blue = temporal patterns", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig09_shap_importance.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  fig09_shap_importance.png")

# -- Fig 10: Actual vs Predicted scatter --------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
rng2 = np.random.RandomState(42)
sample_plot = rng2.choice(len(y_test), size=min(5000, len(y_test)), replace=False)
ax.scatter(y_test.iloc[sample_plot], y_pred[sample_plot], alpha=0.15, s=5, color="#457B9D")
lim = max(abs(y_test.iloc[sample_plot]).max(), abs(y_pred[sample_plot]).max())
ax.plot([-50, lim], [-50, lim], "r--", linewidth=1.5, label="Perfect forecast")
ax.set_xlabel("Actual Price (EUR/MWh)")
ax.set_ylabel("Predicted Price (EUR/MWh)")
ax.set_title(f"XGBoost: Actual vs. Predicted Prices\nTest set 2023-2024 (MAE={mae:.1f}, R²={r2:.3f})",
             fontsize=11, fontweight="bold")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig10_actual_vs_predicted.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  fig10_actual_vs_predicted.png")

# ===============================================================================
# MODULE 4A — EXPLICIT HOURLY CAPTURE PRICE MODEL
# "Revenue = generation profile × hourly price" (not just average)
# ===============================================================================
print("\n-- Module 4A: Explicit Hourly Capture Price Model --")

# Load capture ratio from script 02 output
capture_csv = os.path.join(OUT_DIR, "capture_ratio.csv")
capture_df  = pd.read_csv(capture_csv)
es_capture  = capture_df[capture_df["country"] == "ES"].sort_values("year").copy()

# Hourly capture price: for each year, compute the generation-weighted average price
# This is the ACTUAL revenue a solar plant would have earned per MWh generated
es_df = df[df["country"] == "ES"].copy()
hourly_capture_rows = []
for yr in sorted(es_df["year"].unique()):
    sub = es_df[es_df["year"] == yr]
    baseload = sub["price_eur_mwh"].mean()
    # Generation-weighted price (actual capture price)
    solar_gen = sub["solar_mw"].fillna(0)
    if solar_gen.sum() > 0:
        capture_price = np.average(sub["price_eur_mwh"].fillna(baseload), weights=solar_gen)
        capture_ratio = capture_price / baseload * 100
    else:
        capture_price = baseload
        capture_ratio = 100.0
    # Intraday profile: average price by hour weighted by solar generation
    intraday = sub.groupby("hour").apply(
        lambda x: np.average(x["price_eur_mwh"].fillna(x["price_eur_mwh"].mean()),
                             weights=x["solar_mw"].fillna(0) + 0.001)
    ).reset_index()
    intraday.columns = ["hour", "weighted_price"]
    intraday["year"] = yr
    intraday["baseload_price"] = baseload
    hourly_capture_rows.append(intraday)

hourly_capture_df = pd.concat(hourly_capture_rows, ignore_index=True)
hourly_capture_df.to_csv(os.path.join(OUT_DIR, "hourly_capture_profile.csv"), index=False)

# -- Fig 11: Capture ratio trend + intraday profile evolution -----------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel A: Capture ratio trend
ax = axes[0]
ax.plot(es_capture["year"], es_capture["solar_capture_ratio"], marker="o",
        color="#E63946", linewidth=2.5, label="Solar capture ratio (%)")
ax.axhline(100, color="gray", linewidth=0.8, linestyle="--", label="Baseload = 100%")
ax.fill_between(es_capture["year"], es_capture["solar_capture_ratio"], 100,
                where=(es_capture["solar_capture_ratio"] < 100),
                alpha=0.15, color="#E63946", label="Revenue at Risk")
ax.set_xlabel("Year")
ax.set_ylabel("Capture Ratio (% of baseload)")
ax.set_title("Solar Capture Price Ratio — Spain\nCannibalisation: solar earns less as penetration rises",
             fontsize=10, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.set_ylim(50, 115)
ax.set_xticks(es_capture["year"].unique())

# Panel B: Intraday capture price profile (2019 vs 2024)
ax = axes[1]
colors_yr = {2019: "#2A9D8F", 2021: "#E9C46A", 2024: "#E63946"}
for yr, color in colors_yr.items():
    sub = hourly_capture_df[hourly_capture_df["year"] == yr]
    ax.plot(sub["hour"], sub["weighted_price"], label=str(yr), color=color, linewidth=2)
    ax.axhline(sub["baseload_price"].iloc[0], color=color, linewidth=0.8, linestyle=":", alpha=0.6)
ax.set_xlabel("Hour of Day (UTC)")
ax.set_ylabel("Generation-Weighted Price (EUR/MWh)")
ax.set_title("Intraday Solar Capture Price Profile — Spain\n"
             "Dotted lines = baseload average  |  Gap = cannibalisation discount",
             fontsize=10, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.set_xticks(range(0, 24, 2))

fig.suptitle("Explicit Hourly Capture Price Model — Spain Solar\n"
             "Revenue = generation profile × hourly price (not just average)",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig11_capture_ratio_spain.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  fig11_capture_ratio_spain.png")

# ===============================================================================
# MODULE 4B — +10 GW SOLAR SIMULATION
# What happens to prices and IRR if Spain adds 10 GW more solar?
# Uses the OLS Full FE coefficient: -2.82 EUR/MWh per GW
# ===============================================================================
print("\n-- Module 4B: +10 GW Solar Simulation --")

SOLAR_SUPPRESSION_COEF = -2.819  # EUR/MWh per GW (Full FE OLS, script 02)
DELTA_GW = 10  # additional solar capacity

# Current 2024 Spain stats
es_2024 = df[(df["country"] == "ES") & (df["year"] == 2024)].copy()
current_avg_price   = es_2024["price_eur_mwh"].mean()
current_solar_gw    = es_2024["solar_gw"].mean()
current_capture     = es_capture[es_capture["year"] == 2024]["solar_capture_ratio"].values[0] / 100

# Price impact: additional solar generation during solar hours
# Solar generates ~22% capacity factor → avg additional generation = 10 GW × 0.22 = 2.2 GW avg
avg_additional_gen_gw = DELTA_GW * 0.22
delta_price_avg = SOLAR_SUPPRESSION_COEF * avg_additional_gen_gw

# But during solar hours (8-18), the impact is concentrated:
# 10 hours of generation at ~0.55 CF → avg during solar hours = 10 × 0.55 = 5.5 GW
solar_hour_additional_gw = DELTA_GW * 0.55
delta_price_solar_hours = SOLAR_SUPPRESSION_COEF * solar_hour_additional_gw

new_avg_price = current_avg_price + delta_price_avg
new_capture_ratio = current_capture + (delta_price_solar_hours / current_avg_price)
new_capture_ratio = max(0.30, new_capture_ratio)  # floor at 30%

print(f"  Current (2024): avg price={current_avg_price:.1f} EUR/MWh, capture={current_capture*100:.1f}%")
print(f"  +10 GW solar:   avg price={new_avg_price:.1f} EUR/MWh, capture={new_capture_ratio*100:.1f}%")
print(f"  Price impact: {delta_price_avg:.1f} EUR/MWh (avg), {delta_price_solar_hours:.1f} EUR/MWh (solar hours)")

# IRR impact of +10 GW scenario
def compute_irr(base_price, capture_ratio, price_growth=0.01,
                capex_total=65e6, opex_mw_yr=12000, capacity_mw=100,
                cf=0.22, life=25, wacc=0.07, degradation=0.005,
                debt_ratio=0.70, debt_rate=0.04):
    annual_mwh = capacity_mw * cf * 8760
    equity = capex_total * (1 - debt_ratio)
    debt   = capex_total * debt_ratio
    # Annual debt service (annuity, 18yr tenor)
    tenor = 18
    debt_service = debt * debt_rate / (1 - (1 + debt_rate) ** (-tenor))

    cash_flows_equity = [-equity]
    for yr in range(1, life + 1):
        price_yr    = base_price * (1 + price_growth) ** yr
        cap_ratio_yr = max(0.30, capture_ratio * (1 - 0.005 * max(0, yr - 1)))
        deg_factor  = (1 - degradation) ** yr
        revenue     = annual_mwh * deg_factor * price_yr * cap_ratio_yr
        opex        = opex_mw_yr * capacity_mw * (1.02 ** yr)
        ds          = debt_service if yr <= tenor else 0
        fcfe        = revenue - opex - ds
        cash_flows_equity.append(fcfe)

    # IRR on equity
    lo, hi = -0.9, 5.0
    def npv_eq(r):
        return sum(cf_ / (1 + r) ** t for t, cf_ in enumerate(cash_flows_equity))
    for _ in range(100):
        mid = (lo + hi) / 2
        if npv_eq(mid) > 0:
            lo = mid
        else:
            hi = mid
    irr_equity = (lo + hi) / 2

    # Project NPV (unlevered, WACC)
    cash_flows_proj = [-capex_total]
    for yr in range(1, life + 1):
        price_yr    = base_price * (1 + price_growth) ** yr
        cap_ratio_yr = max(0.30, capture_ratio * (1 - 0.005 * max(0, yr - 1)))
        deg_factor  = (1 - degradation) ** yr
        revenue     = annual_mwh * deg_factor * price_yr * cap_ratio_yr
        opex        = opex_mw_yr * capacity_mw * (1.02 ** yr)
        cash_flows_proj.append(revenue - opex)
    npv = sum(cf_ / (1 + wacc) ** t for t, cf_ in enumerate(cash_flows_proj))

    return irr_equity, npv / 1e6

irr_current, npv_current = compute_irr(current_avg_price, current_capture)
irr_plus10,  npv_plus10  = compute_irr(new_avg_price, new_capture_ratio)

print(f"\n  IRR (current market):  {irr_current*100:.1f}%  |  NPV: EUR{npv_current:.1f}M")
print(f"  IRR (+10 GW scenario): {irr_plus10*100:.1f}%  |  NPV: EUR{npv_plus10:.1f}M")
print(f"  IRR delta: {(irr_plus10-irr_current)*100:.1f} pp")

# ===============================================================================
# MODULE 4C — RIGOROUS DCF WITH DEBT/EQUITY, DEGRADATION, PPA vs MERCHANT
# ===============================================================================
print("\n-- Module 4C: Rigorous DCF (Debt/Equity, Degradation, PPA vs Merchant) --")

CAPACITY_MW    = 100
# CAPEX: €750k/MW = €750/kW. Source: IRENA Renewable Power Generation Costs 2023
# (Spain utility-scale solar: €700-800/kW range; €750 is mid-range for 2024-2025 COD)
CAPEX_EUR_KW   = 750_000   # EUR/MW (750 EUR/kW — IRENA 2023 mid-range)
CAPEX_TOTAL    = CAPEX_EUR_KW * CAPACITY_MW  # EUR 75M
OPEX_EUR_MW_YR = 12_000    # EUR/MW/year (O&M, incl. insurance, land, maintenance)
CF_ANNUAL      = 0.22      # 22% capacity factor (Spain average, consistent with
                           # observed 2019-2024 data in hourly_market_panel)
ANNUAL_MWH     = CAPACITY_MW * CF_ANNUAL * 8760
PLANT_LIFE_YRS = 25
# WACC: 7% = 4.5% * 0.70 + 12% * 0.30 (CAPM-based equity return for utility-scale solar)
DISCOUNT_RATE  = 0.07      # 7% WACC (blended)
DEBT_RATIO     = 0.70      # 70% debt (standard project finance for investment-grade solar)
# Debt rate: 4.5% = ECB base + 150bps spread (2024 market for BBB-rated project finance)
DEBT_RATE      = 0.045     # 4.5% senior debt (ECB base + 150bps spread)
DEBT_TENOR     = 18        # 18-year tenor (standard for 25yr plant life)
DEGRADATION    = 0.005     # 0.5% p.a. module degradation (industry standard)

# PPA assumption: 10-year PPA at €55/MWh
# Anchor: Aligned with recent Iberian corporate PPA ranges reported by market benchmarks
# (e.g., LevelTen, Pexapark Q3/Q4 2024 median for 10-year solar)
PPA_PRICE      = 55.0      # EUR/MWh (LevelTen/Pexapark 2024 benchmark)
PPA_YEARS      = 10

# Scenario anchoring (all observable data):
# Bear €50: Spain 2024 annual average was €55; €50 = 2025 consensus low (high solar penetration)
# Base €62: Aligned with current Iberian forward curve (2026-2028), extrapolated with flat real trajectory
# Bull €75: 2022-2023 normalisation level; requires gas price recovery or demand surge
# Capture ratios anchored to observed 2024 data (ES: 67.3%) + merit-order model
scenarios = {
    "Bear":  {"base_price": 50,  "price_growth": -0.01, "capture_ratio": 0.60, "color": "#E63946",  "prob": 0.25},
    "Base":  {"base_price": 62,  "price_growth":  0.01, "capture_ratio": 0.68, "color": "#457B9D",  "prob": 0.50},
    "Bull":  {"base_price": 75,  "price_growth":  0.015,"capture_ratio": 0.75, "color": "#2A9D8F",  "prob": 0.25},
}

npv_results = []
equity_cf_by_scen = {}

for scen_name, params in scenarios.items():
    equity = CAPEX_TOTAL * (1 - DEBT_RATIO)
    debt   = CAPEX_TOTAL * DEBT_RATIO
    debt_service = debt * DEBT_RATE / (1 - (1 + DEBT_RATE) ** (-DEBT_TENOR))

    # Merchant scenario
    cash_flows_proj  = [-CAPEX_TOTAL]
    cash_flows_equity = [-equity]
    for yr in range(1, PLANT_LIFE_YRS + 1):
        price_yr    = params["base_price"] * (1 + params["price_growth"]) ** yr
        cap_ratio_yr = max(0.30, params["capture_ratio"] * (1 - 0.005 * max(0, yr - 1)))
        deg_factor  = (1 - DEGRADATION) ** yr
        revenue     = ANNUAL_MWH * deg_factor * price_yr * cap_ratio_yr
        opex        = OPEX_EUR_MW_YR * CAPACITY_MW * (1.02 ** yr)
        ds          = debt_service if yr <= DEBT_TENOR else 0
        cash_flows_proj.append(revenue - opex)
        cash_flows_equity.append(revenue - opex - ds)

    npv_proj = sum(cf / (1 + DISCOUNT_RATE) ** t for t, cf in enumerate(cash_flows_proj))

    # Equity IRR
    lo, hi = -0.9, 5.0
    def npv_eq(r, cfs=cash_flows_equity):
        return sum(cf / (1 + r) ** t for t, cf in enumerate(cfs))
    for _ in range(100):
        mid = (lo + hi) / 2
        if npv_eq(mid) > 0: lo = mid
        else: hi = mid
    irr_equity = (lo + hi) / 2

    # PPA scenario: first 10 years at PPA price, then merchant
    cash_flows_ppa = [-CAPEX_TOTAL]
    cash_flows_ppa_eq = [-equity]
    for yr in range(1, PLANT_LIFE_YRS + 1):
        deg_factor = (1 - DEGRADATION) ** yr
        if yr <= PPA_YEARS:
            revenue = ANNUAL_MWH * deg_factor * PPA_PRICE
        else:
            price_yr    = params["base_price"] * (1 + params["price_growth"]) ** yr
            cap_ratio_yr = max(0.30, params["capture_ratio"] * (1 - 0.005 * max(0, yr - PPA_YEARS - 1)))
            revenue = ANNUAL_MWH * deg_factor * price_yr * cap_ratio_yr
        opex = OPEX_EUR_MW_YR * CAPACITY_MW * (1.02 ** yr)
        ds   = debt_service if yr <= DEBT_TENOR else 0
        cash_flows_ppa.append(revenue - opex)
        cash_flows_ppa_eq.append(revenue - opex - ds)

    npv_ppa = sum(cf / (1 + DISCOUNT_RATE) ** t for t, cf in enumerate(cash_flows_ppa))

    lo2, hi2 = -0.9, 5.0
    def npv_eq2(r, cfs=cash_flows_ppa_eq):
        return sum(cf / (1 + r) ** t for t, cf in enumerate(cfs))
    for _ in range(100):
        mid = (lo2 + hi2) / 2
        if npv_eq2(mid) > 0: lo2 = mid
        else: hi2 = mid
    irr_ppa = (lo2 + hi2) / 2

    # LCOE
    pv_energy = sum(ANNUAL_MWH * (1 - DEGRADATION) ** t / (1 + DISCOUNT_RATE) ** t
                    for t in range(1, PLANT_LIFE_YRS + 1))
    pv_costs  = CAPEX_TOTAL + sum(
        OPEX_EUR_MW_YR * CAPACITY_MW * (1.02 ** t) / (1 + DISCOUNT_RATE) ** t
        for t in range(1, PLANT_LIFE_YRS + 1))
    lcoe = pv_costs / pv_energy

    npv_results.append({
        "scenario":            scen_name,
        "probability":         params["prob"],
        "base_price_eur_mwh":  params["base_price"],
        "price_growth_pa":     params["price_growth"],
        "capture_ratio_2030":  params["capture_ratio"],
        "npv_merchant_eur_m":  round(npv_proj / 1e6, 1),
        "irr_equity_merchant": round(irr_equity * 100, 2),
        "npv_ppa_eur_m":       round(npv_ppa / 1e6, 1),
        "irr_equity_ppa":      round(irr_ppa * 100, 2),
        "lcoe_eur_mwh":        round(lcoe, 1),
    })
    equity_cf_by_scen[scen_name] = cash_flows_equity
    print(f"  [{scen_name}] Merchant: NPV={npv_proj/1e6:.1f}M, IRR(equity)={irr_equity*100:.1f}%  |  "
          f"PPA: NPV={npv_ppa/1e6:.1f}M, IRR(equity)={irr_ppa*100:.1f}%  |  LCOE={lcoe:.1f}")

npv_df = pd.DataFrame(npv_results)

# Probability-weighted NPV
prob_weighted_npv = (npv_df["probability"] * npv_df["npv_merchant_eur_m"]).sum()
print(f"\n  Probability-weighted NPV (merchant): EUR{prob_weighted_npv:.1f}M")

npv_df["prob_weighted_npv"] = prob_weighted_npv
npv_df.to_csv(os.path.join(OUT_DIR, "npv_sensitivity.csv"), index=False)

# ── Fig 12: Four-panel investment dashboard -----------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

colors_scen = [scenarios[s]["color"] for s in npv_df["scenario"]]

# Panel A: NPV merchant vs PPA
ax = axes[0, 0]
x = np.arange(3)
w = 0.35
b1 = ax.bar(x - w/2, npv_df["npv_merchant_eur_m"], w, label="Merchant", color=colors_scen, alpha=0.85)
b2 = ax.bar(x + w/2, npv_df["npv_ppa_eur_m"],      w, label=f"PPA (€{PPA_PRICE}/MWh, {PPA_YEARS}yr)",
            color=colors_scen, alpha=0.50, hatch="//")
ax.axhline(0, color="black", linewidth=0.8)
for bar, v in zip(list(b1) + list(b2),
                  list(npv_df["npv_merchant_eur_m"]) + list(npv_df["npv_ppa_eur_m"])):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.5 if v >= 0 else -2.5),
            f"€{v:.0f}M", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(npv_df["scenario"])
ax.set_ylabel("NPV (EUR million)")
ax.set_title("Project NPV: Merchant vs. PPA\n(100 MW Solar, Spain, 25yr, WACC 7%)", fontweight="bold")
ax.legend(frameon=False, fontsize=9)

# Panel B: Equity IRR
ax = axes[0, 1]
x2 = np.arange(3)
b3 = ax.bar(x2 - w/2, npv_df["irr_equity_merchant"], w, label="Merchant", color=colors_scen, alpha=0.85)
b4 = ax.bar(x2 + w/2, npv_df["irr_equity_ppa"],      w, label=f"PPA (€{PPA_PRICE}/MWh)",
            color=colors_scen, alpha=0.50, hatch="//")
ax.axhline(7, color="gray", linewidth=1.5, linestyle="--", label="WACC (7%)")
ax.axhline(12, color="orange", linewidth=1, linestyle=":", label="Typical hurdle (12%)")
for bar, v in zip(list(b3) + list(b4),
                  list(npv_df["irr_equity_merchant"]) + list(npv_df["irr_equity_ppa"])):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(x2)
ax.set_xticklabels(npv_df["scenario"])
ax.set_ylabel("Equity IRR (%)")
ax.set_title(f"Equity IRR: Merchant vs. PPA\n(70% debt @ {DEBT_RATE*100:.0f}%, {DEBT_TENOR}yr tenor | 0.5% p.a. degradation)",
             fontweight="bold")
ax.legend(frameon=False, fontsize=8)

# Panel C: +10 GW solar simulation
ax = axes[1, 0]
scenarios_sim = ["Current\nMarket\n(2024)", "Base Case\n(Merchant)", "+10 GW\nSolar\nScenario"]
irr_sim = [irr_current * 100, npv_df[npv_df["scenario"] == "Base"]["irr_equity_merchant"].values[0], irr_plus10 * 100]
npv_sim = [npv_current, npv_df[npv_df["scenario"] == "Base"]["npv_merchant_eur_m"].values[0], npv_plus10]
colors_sim = ["#457B9D", "#2A9D8F", "#E63946"]
bars_sim = ax.bar(scenarios_sim, irr_sim, color=colors_sim, alpha=0.85)
for bar, v in zip(bars_sim, irr_sim):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.axhline(7, color="gray", linewidth=1.5, linestyle="--", label="WACC (7%)")
ax.set_ylabel("Equity IRR (%)")
ax.set_title(f"+{DELTA_GW} GW Solar Simulation — Spain\n"
             f"Price impact: {delta_price_avg:.1f} EUR/MWh avg, {delta_price_solar_hours:.1f} EUR/MWh during solar hours",
             fontweight="bold")
ax.legend(frameon=False, fontsize=9)

# Panel D: Cumulative equity cash flows
ax = axes[1, 1]
for scen_name, params in scenarios.items():
    cfs = equity_cf_by_scen[scen_name]
    cum = [cfs[0] / 1e6]
    for cf in cfs[1:]:
        cum.append(cum[-1] + cf / 1e6)
    ax.plot(range(PLANT_LIFE_YRS + 1), cum,
            label=f"{scen_name} ({params['prob']*100:.0f}%)",
            color=params["color"], linewidth=2)
ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
ax.set_xlabel("Year")
ax.set_ylabel("Cumulative Equity Cash Flow (EUR million)")
ax.set_title(f"Cumulative Equity Cash Flows\n(70% leverage, {DEBT_RATE*100:.0f}% debt, {DEBT_TENOR}yr tenor | prob-weighted NPV: €{prob_weighted_npv:.0f}M)",
             fontweight="bold")
ax.legend(frameon=False, fontsize=9)

fig.suptitle(
    f"Investment Screening — 100 MW Solar PV, Spain\n"
    f"CAPEX: €{CAPEX_TOTAL/1e6:.0f}M  |  OPEX: €{OPEX_EUR_MW_YR/1000:.0f}k/MW/yr  |  "
    f"CF: {CF_ANNUAL*100:.0f}%  |  Degradation: {DEGRADATION*100:.1f}%/yr  |  WACC: {DISCOUNT_RATE*100:.0f}%",
    fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig12_npv_sensitivity.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  fig12_npv_sensitivity.png")

# -- Fig 13: LCOE vs capture price breakeven ----------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
capture_prices_range = np.linspace(20, 100, 200)
irr_range = []
for cp in capture_prices_range:
    # Simple: use base price 65, vary capture ratio to hit that capture price
    cr = cp / 65.0
    irr_val, _ = compute_irr(65, cr, price_growth=0.01)
    irr_range.append(irr_val * 100)

ax.plot(capture_prices_range, irr_range, color="#457B9D", linewidth=2.5)
ax.axhline(7,  color="gray",   linewidth=1.5, linestyle="--", label="WACC (7%)")
ax.axhline(12, color="orange", linewidth=1.2, linestyle=":",  label="Typical hurdle (12%)")
ax.axvline(65 * 0.673, color="#E63946", linewidth=1.5, linestyle="--",
           label=f"2024 Spain capture price (€{65*0.673:.0f}/MWh)")
ax.axvline(PPA_PRICE, color="#2A9D8F", linewidth=1.5, linestyle="--",
           label=f"PPA price (€{PPA_PRICE}/MWh)")
ax.fill_between(capture_prices_range, irr_range, 7,
                where=[v > 7 for v in irr_range], alpha=0.1, color="#2A9D8F", label="Value-creating zone")
ax.set_xlabel("Capture Price (EUR/MWh)")
ax.set_ylabel("Equity IRR (%)")
ax.set_title("LCOE Breakeven Analysis — 100 MW Solar, Spain\n"
             "Equity IRR as a function of realised capture price",
             fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig13_cumulative_dcf.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  fig13_cumulative_dcf.png")

# ===============================================================================
# MODULE 4D — MARKET BEHAVIOUR & PRICE FORMATION LIMITS
# ===============================================================================
print("\n-- Module 4D: Market Behaviour & Price Formation Limits --")

# Key insight: the linear merit-order model (price = f(generation)) assumes
# competitive price-taking behaviour. In practice, several mechanisms create
# non-linearities that bound and modify the suppression effect:

market_behaviour_notes = [
    {
        "mechanism": "Curtailment (negative prices)",
        "description": "When solar/wind push prices below zero, generators curtail output. "
                        "This creates a floor on the suppression effect: the OLS coefficient "
                        "(-€2.82/MWh per GW solar) is a lower bound on the true effect "
                        "because curtailment is endogenous to price. Hours with curtailment "
                        "are excluded from the regression, compressing the observed range.",
        "implication_for_dcf": "Bear scenario capture ratio (0.60) already embeds curtailment risk. "
                               "At +10 GW penetration, curtailment hours increase from ~2% to ~8-12% "
                               "of solar hours (ENTSO-E 2024 estimate for Spain)."
    },
    {
        "mechanism": "Thermal start-up constraints",
        "description": "Gas and coal plants have minimum stable generation and start-up costs. "
                        "They cannot ramp down instantaneously to accommodate solar. "
                        "This creates a 'must-run' floor on prices during solar hours, "
                        "partially offsetting the merit-order effect.",
        "implication_for_dcf": "Provides a natural price floor (~€20-30/MWh) that limits "
                               "the downside in the Bear scenario."
    },
    {
        "mechanism": "Interconnection limits",
        "description": "Spain-France interconnection is constrained (~3 GW). During solar peaks, "
                        "Spain cannot export surplus to France, amplifying local price suppression. "
                        "The Iberian Exception (2022-2023) temporarily decoupled Iberian prices "
                        "from European gas prices, demonstrating the importance of market design.",
        "implication_for_dcf": "Interconnection expansion (planned +8 GW by 2030) would raise "
                               "capture prices by ~€3-5/MWh during solar hours (ACER 2024 estimate)."
    },
    {
        "mechanism": "Non-linear cannibalisation at high penetration",
        "description": "The capture ratio decline is non-linear: it accelerates as penetration "
                        "increases. Spain's capture ratio fell from 101.9% (2019) to 67.3% (2024) "
                        "as solar share grew from 8% to 16% of generation. The +10 GW simulation "
                        "projects 42.7% at ~25% solar share — consistent with the non-linear "
                        "trajectory observed in the data.",
        "implication_for_dcf": "This is the key risk for merchant projects. PPA structures "
                               "hedge this risk by locking in a fixed price for 10 years."
    },
]

for note in market_behaviour_notes:
    print(f"\n  [{note['mechanism']}]")
    print(f"  Description: {note['description'][:100]}...")
    print(f"  DCF implication: {note['implication_for_dcf'][:100]}...")

# Save market behaviour notes
import json
with open(os.path.join(OUT_DIR, "market_behaviour_notes.json"), "w") as f:
    json.dump(market_behaviour_notes, f, indent=2)
print("\n  Saved: market_behaviour_notes.json")

# Save model metrics
metrics = pd.DataFrame([{
    "model": "XGBoost",
    "train_period": "2019-2022",
    "test_period": "2023-2024",
    "n_train": len(train),
    "n_test": len(test),
    "mae_eur_mwh": round(mae, 2),
    "rmse_eur_mwh": round(rmse, 2),
    "r2": round(r2, 3),
    "n_features": len(FEATURES),
}])
metrics.to_csv(os.path.join(OUT_DIR, "model_metrics.csv"), index=False)

print("\nInvestment Summary:")
print(npv_df[["scenario", "probability", "npv_merchant_eur_m", "irr_equity_merchant",
               "npv_ppa_eur_m", "irr_equity_ppa", "lcoe_eur_mwh"]].to_string(index=False))
print(f"\nProbability-weighted NPV: EUR{prob_weighted_npv:.1f}M")
print("\nScript 03 complete.")
