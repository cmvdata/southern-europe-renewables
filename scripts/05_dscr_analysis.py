"""
05_dscr_analysis.py
===================
Debt Service Coverage Ratio (DSCR) analysis by year for Bear / Base / Bull scenarios.
Outputs: fig16_dscr_by_scenario.png + dscr_by_year.csv
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from config import FIG_DIR, OUT_DIR

FIG_DIR = str(FIG_DIR)
OUT_DIR = str(OUT_DIR)

# ── Fixed assumptions (identical to script 03) ─────────────────────────────
CAPACITY_MW    = 100
CAPEX_TOTAL    = 750_000 * CAPACITY_MW   # EUR 75M
OPEX_EUR_MW_YR = 12_000
CF_ANNUAL      = 0.22
ANNUAL_MWH     = CAPACITY_MW * CF_ANNUAL * 8760
PLANT_LIFE_YRS = 25
DEBT_RATIO     = 0.70
DEBT_RATE      = 0.045
DEBT_TENOR     = 18
DEGRADATION    = 0.005

equity = CAPEX_TOTAL * (1 - DEBT_RATIO)
debt   = CAPEX_TOTAL * DEBT_RATIO
debt_service = debt * DEBT_RATE / (1 - (1 + DEBT_RATE) ** (-DEBT_TENOR))

print(f"Annual Debt Service: EUR {debt_service/1e3:.0f}k  ({debt_service/CAPACITY_MW/1e3:.1f}k/MW)")

scenarios = {
    "Bear":  {"base_price": 50,  "price_growth": -0.01, "capture_ratio": 0.60,
              "color": "#E63946", "linestyle": "-"},
    "Base":  {"base_price": 62,  "price_growth":  0.01, "capture_ratio": 0.68,
              "color": "#457B9D", "linestyle": "-"},
    "Bull":  {"base_price": 75,  "price_growth":  0.015,"capture_ratio": 0.75,
              "color": "#2A9D8F", "linestyle": "-"},
}

# ── Compute DSCR by year ──────────────────────────────────────────────────────
all_rows = []
dscr_by_scen = {}

for scen_name, params in scenarios.items():
    dscr_vals = []
    cfads_vals = []
    for yr in range(1, PLANT_LIFE_YRS + 1):
        price_yr     = params["base_price"] * (1 + params["price_growth"]) ** yr
        cap_ratio_yr = max(0.30, params["capture_ratio"] * (1 - 0.005 * max(0, yr - 1)))
        deg_factor   = (1 - DEGRADATION) ** yr
        revenue      = ANNUAL_MWH * deg_factor * price_yr * cap_ratio_yr
        opex         = OPEX_EUR_MW_YR * CAPACITY_MW * (1.02 ** yr)
        cfads        = revenue - opex
        ds           = debt_service if yr <= DEBT_TENOR else 0
        dscr         = cfads / ds if ds > 0 else None  # None after debt tenor
        dscr_vals.append(dscr)
        cfads_vals.append(cfads)
        all_rows.append({
            "scenario": scen_name,
            "year": yr,
            "cfads_eur_k": round(cfads / 1e3, 0),
            "debt_service_eur_k": round(ds / 1e3, 0) if ds > 0 else 0,
            "dscr": round(dscr, 3) if dscr is not None else None,
        })
    dscr_by_scen[scen_name] = dscr_vals

df_dscr = pd.DataFrame(all_rows)
df_dscr.to_csv(os.path.join(OUT_DIR, "dscr_by_year.csv"), index=False)
print("Saved: dscr_by_year.csv")

# Print summary
for scen_name in scenarios:
    sub = df_dscr[(df_dscr["scenario"] == scen_name) & (df_dscr["dscr"].notna())]
    n_breach = (sub["dscr"] < 1.0).sum()
    min_dscr = sub["dscr"].min()
    print(f"  [{scen_name}] Min DSCR: {min_dscr:.3f}  |  Years DSCR<1: {n_breach}/{DEBT_TENOR}")

# ── Figure: DSCR by year ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

years_debt = list(range(1, DEBT_TENOR + 1))
years_all  = list(range(1, PLANT_LIFE_YRS + 1))

# Panel A: DSCR during debt tenor (years 1-18)
ax = axes[0]
for scen_name, params in scenarios.items():
    dscr_vals = dscr_by_scen[scen_name][:DEBT_TENOR]
    ax.plot(years_debt, dscr_vals,
            label=scen_name, color=params["color"], linewidth=2.5,
            linestyle=params["linestyle"], marker="o", markersize=4)

# Covenant threshold
ax.axhline(1.0, color="black", linewidth=2, linestyle="--", label="Covenant threshold (DSCR = 1.0x)")
ax.axhline(1.2, color="gray",  linewidth=1, linestyle=":",  label="Typical bank minimum (1.2x)")

# Shade the breach zone for Bear
bear_dscr = dscr_by_scen["Bear"][:DEBT_TENOR]
breach_years = [yr for yr, d in zip(years_debt, bear_dscr) if d < 1.0]
if breach_years:
    ax.axvspan(min(breach_years) - 0.5, max(breach_years) + 0.5,
               alpha=0.08, color="#E63946", label="Bear covenant breach zone")

ax.set_xlabel("Year", fontsize=11)
ax.set_ylabel("DSCR (x)", fontsize=11)
ax.set_title("Debt Service Coverage Ratio — Years 1–18\n(Debt tenor period)",
             fontweight="bold", fontsize=11)
ax.legend(frameon=False, fontsize=9)
ax.set_ylim(0, 3.0)
ax.set_xlim(0.5, DEBT_TENOR + 0.5)
ax.grid(axis="y", alpha=0.3)

# Panel B: CFADS vs Debt Service (Bear only — the critical case)
ax2 = axes[1]
bear_cfads = []
for yr in range(1, PLANT_LIFE_YRS + 1):
    price_yr     = 50 * (1 - 0.01) ** yr
    cap_ratio_yr = max(0.30, 0.60 * (1 - 0.005 * max(0, yr - 1)))
    deg_factor   = (1 - DEGRADATION) ** yr
    revenue      = ANNUAL_MWH * deg_factor * price_yr * cap_ratio_yr
    opex         = OPEX_EUR_MW_YR * CAPACITY_MW * (1.02 ** yr)
    bear_cfads.append((revenue - opex) / 1e6)

ds_by_yr = [debt_service / 1e6 if yr <= DEBT_TENOR else 0 for yr in range(1, PLANT_LIFE_YRS + 1)]

ax2.fill_between(years_all, bear_cfads, ds_by_yr,
                 where=[c < d for c, d in zip(bear_cfads, ds_by_yr)],
                 alpha=0.25, color="#E63946", label="Shortfall (DSCR < 1.0)")
ax2.fill_between(years_all, bear_cfads, ds_by_yr,
                 where=[c >= d for c, d in zip(bear_cfads, ds_by_yr)],
                 alpha=0.15, color="#2A9D8F", label="Coverage surplus")
ax2.plot(years_all, bear_cfads, color="#E63946", linewidth=2.5, label="CFADS (Bear)")
ax2.step(years_all, ds_by_yr, color="black", linewidth=2, linestyle="--",
         where="post", label="Annual Debt Service")

ax2.set_xlabel("Year", fontsize=11)
ax2.set_ylabel("EUR million", fontsize=11)
ax2.set_title("Bear Case: CFADS vs. Debt Service\n"
              "Red zone = covenant breach (DSCR < 1.0x)",
              fontweight="bold", fontsize=11)
ax2.legend(frameon=False, fontsize=9)
ax2.set_xlim(0.5, PLANT_LIFE_YRS + 0.5)
ax2.grid(axis="y", alpha=0.3)

# Annotate the breach period
ax2.annotate("Covenant breach\nYrs 3–18\n(avg DSCR 0.72x)",
             xy=(10, debt_service / 1e6 * 0.85),
             xytext=(16, debt_service / 1e6 * 1.3),
             fontsize=9, color="#E63946", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#E63946", lw=1.5))

fig.suptitle(
    "Project Finance Analysis — 100 MW Solar PV, Spain\n"
    "CAPEX €75M  |  70% leverage @ 4.5%  |  18-year tenor  |  "
    "Bear: €50/MWh, capture 60%",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig16_dscr_by_scenario.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fig16_dscr_by_scenario.png")
print("\nScript 05 complete.")
