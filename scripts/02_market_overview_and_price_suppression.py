"""
02_market_overview_and_price_suppression.py
============================================
Module 1: Market Overview — price evolution, volatility, negative prices
Module 2: Renewable Price Suppression Effect
  - OLS with country + year + month + hour FE
  - Capture ratio trend (cannibalisation effect)
  - Intraday duck curve effect

Table used: hourly_market_panel (real Energy-Charts hourly generation)
"""

import duckdb
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings("ignore")
import os
from config import DB_PATH, FIG_DIR, OUT_DIR

DB_PATH = str(DB_PATH)
FIG_DIR = str(FIG_DIR)
OUT_DIR = str(OUT_DIR)

PALETTE = {"ES": "#E63946", "IT": "#457B9D", "PT": "#2A9D8F"}
COUNTRY_NAMES = {"ES": "Spain", "IT": "Italy", "PT": "Portugal"}

print("=" * 65)
print("  Script 02: Market Overview + Price Suppression Effect")
print("  (Real Energy-Charts hourly generation, 2019-2024)")
print("=" * 65)

con = duckdb.connect(DB_PATH, read_only=True)
df = con.execute("SELECT * FROM hourly_market_panel").df()
con.close()

df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
print(f"Loaded {len(df):,} rows | {df['timestamp_utc'].min().date()} → {df['timestamp_utc'].max().date()}")
print(f"Columns: {list(df.columns)}")

# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — MARKET OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Module 1: Market Overview ──")

monthly = df.groupby(["country", "year", "month"]).agg(
    avg_price   = ("price_eur_mwh", "mean"),
    pct_neg     = ("price_eur_mwh", lambda x: (x <= 0).mean() * 100),
    pct_spike   = ("price_eur_mwh", lambda x: (x > 200).mean() * 100),
    avg_solar   = ("solar_mw", "mean"),
    avg_wind    = ("wind_total_mw", "mean"),
).reset_index()
monthly["date"] = pd.to_datetime(monthly[["year", "month"]].assign(day=1))

# ── Fig 01: Monthly average price evolution ───────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
for ctry, grp in monthly.groupby("country"):
    ax.plot(grp["date"], grp["avg_price"],
            label=COUNTRY_NAMES[ctry], color=PALETTE[ctry], linewidth=1.8)
ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
ax.axvspan(pd.Timestamp("2021-09-01"), pd.Timestamp("2023-03-01"),
           alpha=0.08, color="orange", label="Energy crisis (2021–2023)")
ax.set_title("Day-Ahead Electricity Prices — Southern Europe (2019–2024)",
             fontsize=13, fontweight="bold")
ax.set_ylabel("EUR/MWh")
ax.legend(frameon=False)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig01_price_evolution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ fig01_price_evolution.png")

# ── Fig 02: Annual average price bar chart ─────────────────────────────────────
annual = df.groupby(["country", "year"])["price_eur_mwh"].mean().reset_index()
years = sorted(annual["year"].unique())
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(years))
width = 0.25
for i, ctry in enumerate(["ES", "IT", "PT"]):
    vals = [annual[(annual["country"]==ctry) & (annual["year"]==y)]["price_eur_mwh"].values
            for y in years]
    vals = [v[0] if len(v) > 0 else np.nan for v in vals]
    bars = ax.bar(x + i*width, vals, width, label=COUNTRY_NAMES[ctry], color=PALETTE[ctry], alpha=0.85)
    for bar, v in zip(bars, vals):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x + width)
ax.set_xticklabels(years)
ax.set_ylabel("EUR/MWh")
ax.set_title("Annual Average Day-Ahead Price by Country", fontsize=12, fontweight="bold")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig02_annual_avg_price.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ fig02_annual_avg_price.png")

# ── Fig 03: Negative price hours per year ────────────────────────────────────
neg_annual = df.groupby(["country", "year"]).apply(
    lambda x: (x["price_eur_mwh"] <= 0).sum()
).reset_index(name="neg_hours")
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(years))
for i, ctry in enumerate(["ES", "IT", "PT"]):
    vals = [neg_annual[(neg_annual["country"]==ctry) & (neg_annual["year"]==y)]["neg_hours"].values
            for y in years]
    vals = [v[0] if len(v) > 0 else 0 for v in vals]
    ax.bar(x + i*width, vals, width, label=COUNTRY_NAMES[ctry], color=PALETTE[ctry], alpha=0.85)
ax.set_xticks(x + width)
ax.set_xticklabels(years)
ax.set_ylabel("Hours with price ≤ 0")
ax.set_title("Annual Count of Negative/Zero Price Hours (2019–2024)", fontsize=12, fontweight="bold")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig03_negative_price_hours.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ fig03_negative_price_hours.png")

# ── Fig 04: Renewable generation growth ───────────────────────────────────────
annual_gen = df.groupby(["country", "year"]).agg(
    avg_solar = ("solar_mw", "mean"),
    avg_wind  = ("wind_total_mw", "mean"),
).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, ctry in zip(axes, ["ES", "IT", "PT"]):
    sub = annual_gen[annual_gen["country"] == ctry].sort_values("year")
    ax.bar(sub["year"] - 0.2, sub["avg_solar"], 0.4, label="Solar", color="#F4A261", alpha=0.85)
    ax.bar(sub["year"] + 0.2, sub["avg_wind"],  0.4, label="Wind",  color="#2A9D8F", alpha=0.85)
    ax.set_title(COUNTRY_NAMES[ctry], fontweight="bold")
    ax.set_ylabel("Average MW" if ctry == "ES" else "")
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(axis="x", rotation=45)
fig.suptitle("Average Renewable Generation by Year — Energy-Charts Metered Data (MW)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig04_renewable_growth.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ fig04_renewable_growth.png")

# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 2 — PRICE SUPPRESSION EFFECT
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Module 2: Price Suppression Effect ──")

reg = df.dropna(subset=["price_eur_mwh", "solar_mw", "wind_total_mw"]).copy()
reg["solar_gw"]  = reg["solar_mw"] / 1000
reg["wind_gw"]   = reg["wind_total_mw"] / 1000
reg["gas_proxy"] = reg["gas_price_proxy"]

# Three models with increasing FE
m1 = smf.ols("price_eur_mwh ~ solar_gw + wind_gw + gas_proxy",
              data=reg).fit(cov_type="HC3")
m2 = smf.ols("price_eur_mwh ~ solar_gw + wind_gw + gas_proxy + C(country) + C(year)",
              data=reg).fit(cov_type="HC3")
m3 = smf.ols("price_eur_mwh ~ solar_gw + wind_gw + gas_proxy + C(country) + C(year) + C(month) + C(hour)",
              data=reg).fit(cov_type="HC3")

for label, m in [("No FE", m1), ("Country+Year FE", m2), ("Full FE", m3)]:
    sc = m.params.get("solar_gw", np.nan)
    wc = m.params.get("wind_gw", np.nan)
    gc = m.params.get("gas_proxy", np.nan)
    print(f"\n  [{label}] R²={m.rsquared:.3f}, N={int(m.nobs):,}")
    print(f"    Solar: {sc:+.3f} EUR/MWh per GW  (p={m.pvalues.get('solar_gw', np.nan):.4f})")
    print(f"    Wind:  {wc:+.3f} EUR/MWh per GW  (p={m.pvalues.get('wind_gw', np.nan):.4f})")
    print(f"    Gas:   {gc:+.3f} EUR/MWh per EUR/MWh (p={m.pvalues.get('gas_proxy', np.nan):.4f})")

# Save results
key_vars = ["solar_gw", "wind_gw", "gas_proxy"]
results_df = pd.DataFrame({
    "variable":     ["Solar (per GW)", "Wind (per GW)", "Gas proxy (per EUR/MWh)"],
    "coef_no_fe":   [m1.params.get(v, np.nan) for v in key_vars],
    "pval_no_fe":   [m1.pvalues.get(v, np.nan) for v in key_vars],
    "coef_fe":      [m2.params.get(v, np.nan) for v in key_vars],
    "pval_fe":      [m2.pvalues.get(v, np.nan) for v in key_vars],
    "coef_full_fe": [m3.params.get(v, np.nan) for v in key_vars],
    "pval_full_fe": [m3.pvalues.get(v, np.nan) for v in key_vars],
    "r2":           [m1.rsquared, m2.rsquared, m3.rsquared],
    "n_obs":        [int(m1.nobs), int(m2.nobs), int(m3.nobs)],
})
results_df.to_csv(os.path.join(OUT_DIR, "price_suppression_results.csv"), index=False)

# ── Fig 05: Coefficient plot ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
vars_plot = ["solar_gw", "wind_gw", "gas_proxy"]
labels    = ["Solar (per GW)", "Wind (per GW)", "Gas price (per EUR/MWh)"]
models    = [("No FE", m1, "#E63946"), ("Country+Year FE", m2, "#457B9D"), ("Full FE", m3, "#2A9D8F")]
offsets   = [-0.25, 0, 0.25]

for (mlabel, m, color), offset in zip(models, offsets):
    for i, v in enumerate(vars_plot):
        if v in m.params.index:
            c  = m.params[v]
            ci = m.conf_int().loc[v].values
            ax.errorbar(c, i + offset, xerr=[[c - ci[0]], [ci[1] - c]],
                        fmt="o", color=color, capsize=4, markersize=6,
                        label=mlabel if i == 0 else "")

ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
ax.set_yticks(range(len(vars_plot)))
ax.set_yticklabels(labels)
ax.set_xlabel("Coefficient (EUR/MWh)")
ax.set_title("Price Suppression Effect — OLS Coefficients with 95% CI\n"
             "(Dependent variable: Day-ahead price EUR/MWh)", fontsize=11, fontweight="bold")
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig05_price_suppression_coefs.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\n  ✓ fig05_price_suppression_coefs.png")

# ── Fig 06: Intraday price profile by solar quartile (Spain 2022-2024) ────────
es = df[(df["country"] == "ES") & (df["year"] >= 2022)].copy()
es["solar_q"] = pd.qcut(es["solar_mw"].fillna(0), q=4,
                         labels=["Q1 (low solar)", "Q2", "Q3", "Q4 (high solar)"])
intraday = es.groupby(["hour", "solar_q"])["price_eur_mwh"].mean().reset_index()

fig, ax = plt.subplots(figsize=(10, 5))
colors_q = ["#264653", "#2A9D8F", "#E9C46A", "#E76F51"]
for q, color in zip(["Q1 (low solar)", "Q2", "Q3", "Q4 (high solar)"], colors_q):
    sub = intraday[intraday["solar_q"] == q]
    ax.plot(sub["hour"], sub["price_eur_mwh"], label=q, color=color, linewidth=2)
ax.set_xlabel("Hour of Day (UTC)")
ax.set_ylabel("Average Price (EUR/MWh)")
ax.set_title("Duck Curve Effect — Intraday Price by Solar Generation Quartile\nSpain (2022–2024)",
             fontsize=11, fontweight="bold")
ax.legend(frameon=False)
ax.set_xticks(range(0, 24, 2))
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig06_duck_curve.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ fig06_duck_curve.png")

# ── Fig 07: Capture ratio trend ────────────────────────────────────────────────
print("\n  Computing capture ratios...")
capture_rows = []
for ctry in ["ES", "IT", "PT"]:
    for yr in sorted(df["year"].unique()):
        sub = df[(df["country"] == ctry) & (df["year"] == yr)]
        baseload = sub["price_eur_mwh"].mean()
        solar_gen = sub["solar_mw"].fillna(0)
        wind_gen  = sub["wind_total_mw"].fillna(0)
        solar_capture = (np.average(sub["price_eur_mwh"].fillna(baseload), weights=solar_gen)
                         if solar_gen.sum() > 0 else np.nan)
        wind_capture  = (np.average(sub["price_eur_mwh"].fillna(baseload), weights=wind_gen)
                         if wind_gen.sum() > 0 else np.nan)
        capture_rows.append({
            "country": ctry, "year": yr,
            "baseload_price":       round(baseload, 2),
            "solar_capture_price":  round(solar_capture, 2) if solar_capture else np.nan,
            "solar_capture_ratio":  round(solar_capture / baseload * 100, 1) if (solar_capture and baseload > 0) else np.nan,
            "wind_capture_price":   round(wind_capture, 2) if wind_capture else np.nan,
            "wind_capture_ratio":   round(wind_capture / baseload * 100, 1) if (wind_capture and baseload > 0) else np.nan,
        })

capture_df = pd.DataFrame(capture_rows)
capture_df.to_csv(os.path.join(OUT_DIR, "capture_ratio.csv"), index=False)
print(capture_df[["country", "year", "solar_capture_ratio", "wind_capture_ratio"]].to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, tech in zip(axes, ["solar", "wind"]):
    for ctry in ["ES", "IT", "PT"]:
        sub = capture_df[capture_df["country"] == ctry]
        ax.plot(sub["year"], sub[f"{tech}_capture_ratio"],
                marker="o", label=COUNTRY_NAMES[ctry], color=PALETTE[ctry], linewidth=2)
    ax.axhline(100, color="gray", linewidth=0.8, linestyle="--", label="Baseload = 100%")
    ax.set_title(f"{tech.capitalize()} Capture Ratio (%)", fontweight="bold")
    ax.set_ylabel("Capture Ratio (% of baseload)")
    ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(40, 130)
fig.suptitle("Renewable Capture Price Ratio — Southern Europe\n"
             "Below 100%: cannibalisation effect (more renewables → lower capture price)",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig07_capture_ratio.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ fig07_capture_ratio.png")

print("\n✓ Script 02 complete.")
