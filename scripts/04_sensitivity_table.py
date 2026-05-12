"""
04_sensitivity_table.py
=======================
Sensitivity analysis: Equity IRR as a function of
  - Base electricity price (€55 / €62 / €70 per MWh)
  - Senior debt cost (3.5% / 4.5% / 5.5%)

All other assumptions identical to script 03 (Base scenario parameters).
Outputs: fig15_sensitivity_heatmap.png + sensitivity_irr_table.csv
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

# ── Fixed assumptions (identical to script 03 Base scenario) ─────────────────
CAPACITY_MW    = 100
CAPEX_TOTAL    = 750_000 * CAPACITY_MW   # EUR 75M
OPEX_EUR_MW_YR = 12_000
CF_ANNUAL      = 0.22
ANNUAL_MWH     = CAPACITY_MW * CF_ANNUAL * 8760
PLANT_LIFE_YRS = 25
DEBT_RATIO     = 0.70
DEBT_TENOR     = 18
DEGRADATION    = 0.005
PRICE_GROWTH   = 0.01     # 1% p.a. real price growth (Base scenario)
CAPTURE_RATIO  = 0.68     # Base capture ratio (anchored to 2024 observed 67.3%)

# ── Sensitivity axes ──────────────────────────────────────────────────────────
base_prices  = [55, 62, 70]    # EUR/MWh
debt_costs   = [0.035, 0.045, 0.055]  # 3.5%, 4.5%, 5.5%

# ── IRR computation function ──────────────────────────────────────────────────
def compute_equity_irr(base_price, debt_rate):
    equity = CAPEX_TOTAL * (1 - DEBT_RATIO)
    debt   = CAPEX_TOTAL * DEBT_RATIO
    debt_service = debt * debt_rate / (1 - (1 + debt_rate) ** (-DEBT_TENOR))

    cfs = [-equity]
    for yr in range(1, PLANT_LIFE_YRS + 1):
        price_yr     = base_price * (1 + PRICE_GROWTH) ** yr
        cap_ratio_yr = max(0.30, CAPTURE_RATIO * (1 - 0.005 * max(0, yr - 1)))
        deg_factor   = (1 - DEGRADATION) ** yr
        revenue      = ANNUAL_MWH * deg_factor * price_yr * cap_ratio_yr
        opex         = OPEX_EUR_MW_YR * CAPACITY_MW * (1.02 ** yr)
        ds           = debt_service if yr <= DEBT_TENOR else 0
        cfs.append(revenue - opex - ds)

    lo, hi = -0.9, 5.0
    def npv_eq(r):
        return sum(cf / (1 + r) ** t for t, cf in enumerate(cfs))
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv_eq(mid) > 0: lo = mid
        else: hi = mid
    return (lo + hi) / 2 * 100  # return as %

# ── Build the matrix ──────────────────────────────────────────────────────────
rows = []
irr_matrix = np.zeros((len(base_prices), len(debt_costs)))

for i, bp in enumerate(base_prices):
    for j, dr in enumerate(debt_costs):
        irr = compute_equity_irr(bp, dr)
        irr_matrix[i, j] = irr
        rows.append({
            "base_price_eur_mwh": bp,
            "debt_cost_pct":      round(dr * 100, 1),
            "equity_irr_pct":     round(irr, 2),
        })

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, "sensitivity_irr_table.csv"), index=False)
print("Saved: sensitivity_irr_table.csv")
print()

# Print the matrix
print("Equity IRR (%) — Base Scenario (capture 68%, CAPEX €750k/MW, 70% leverage)")
print(f"{'':>18}", end="")
for dr in debt_costs:
    print(f"  Debt {dr*100:.1f}%", end="")
print()
for i, bp in enumerate(base_prices):
    print(f"  Base price €{bp}/MWh  ", end="")
    for j in range(len(debt_costs)):
        print(f"  {irr_matrix[i,j]:>8.1f}%", end="")
    print()

# ── Figure: heatmap + annotations ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5.5))

# Color scale: red (negative) → yellow (WACC) → green (above hurdle)
from matplotlib.colors import TwoSlopeNorm
vmin = irr_matrix.min()
vmax = irr_matrix.max()
vcenter = 7.0  # WACC
norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
cmap = plt.cm.RdYlGn

im = ax.imshow(irr_matrix, cmap=cmap, norm=norm, aspect="auto")

# Annotate each cell
for i in range(len(base_prices)):
    for j in range(len(debt_costs)):
        val = irr_matrix[i, j]
        color = "white" if val < 4 or val > 20 else "black"
        ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                fontsize=13, fontweight="bold", color=color)

# Axes labels
ax.set_xticks(range(len(debt_costs)))
ax.set_xticklabels([f"Debt {d*100:.1f}%" for d in debt_costs], fontsize=11)
ax.set_yticks(range(len(base_prices)))
ax.set_yticklabels([f"€{bp}/MWh" for bp in base_prices], fontsize=11)
ax.set_xlabel("Senior Debt Cost", fontsize=12, fontweight="bold")
ax.set_ylabel("Base Electricity Price", fontsize=12, fontweight="bold")

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Equity IRR (%)", fontsize=10)
cbar.ax.axhline(7.0, color="gray", linewidth=1.5, linestyle="--")
cbar.ax.axhline(12.0, color="orange", linewidth=1.2, linestyle=":")

# Reference lines
ax.set_title(
    "Equity IRR Sensitivity — 100 MW Solar PV, Spain\n"
    "Base assumptions: CAPEX €750k/MW  |  70% leverage  |  Capture ratio 68%  |  "
    "1% p.a. price growth\n"
    "Green = above WACC (7%)  |  Orange dashed = hurdle rate (12%)",
    fontsize=10, fontweight="bold"
)

# Highlight the base case cell (€62, 4.5%)
base_i = base_prices.index(62)
base_j = debt_costs.index(0.045)
rect = plt.Rectangle((base_j - 0.5, base_i - 0.5), 1, 1,
                      fill=False, edgecolor="#264653", linewidth=3, linestyle="-")
ax.add_patch(rect)
ax.text(base_j, base_i + 0.42, "Base Case", ha="center", va="bottom",
        fontsize=8, color="#264653", fontweight="bold")

# Add WACC and hurdle annotations
ax.annotate("WACC = 7%", xy=(0.02, 0.03), xycoords="axes fraction",
            fontsize=8, color="gray", style="italic")
ax.annotate("Hurdle = 12%", xy=(0.02, 0.10), xycoords="axes fraction",
            fontsize=8, color="orange", style="italic")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig15_sensitivity_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: fig15_sensitivity_heatmap.png")
