"""
check_bear_dscr.py
Diagnostic: verify Bear Merchant IRR -7.5% by computing CFADS, debt service,
DSCR, and equity cash flows year by year.
"""
import numpy as np

# ── Parameters (identical to script 03) ──────────────────────────────────────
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

equity = CAPEX_TOTAL * (1 - DEBT_RATIO)   # EUR 22.5M
debt   = CAPEX_TOTAL * DEBT_RATIO          # EUR 52.5M
debt_service = debt * DEBT_RATE / (1 - (1 + DEBT_RATE) ** (-DEBT_TENOR))

print(f"CAPEX:         EUR {CAPEX_TOTAL/1e6:.1f}M")
print(f"Equity:        EUR {equity/1e6:.1f}M")
print(f"Debt:          EUR {debt/1e6:.1f}M @ {DEBT_RATE*100:.1f}%")
print(f"Annual DS:     EUR {debt_service/1e3:.0f}k  ({debt_service/CAPACITY_MW/1e3:.1f}k/MW)")
print()

# ── Bear scenario ─────────────────────────────────────────────────────────────
bear = {"base_price": 50.0, "price_growth": -0.01, "capture_ratio": 0.60}

print(f"{'Yr':>3}  {'Price':>7}  {'CapRat':>7}  {'Revenue':>10}  {'OPEX':>8}  {'CFADS':>10}  {'DS':>8}  {'Eq CF':>10}  {'DSCR':>6}")
print("-" * 90)

cash_flows_equity = [-equity]
for yr in range(1, PLANT_LIFE_YRS + 1):
    price_yr     = bear["base_price"] * (1 + bear["price_growth"]) ** yr
    cap_ratio_yr = max(0.30, bear["capture_ratio"] * (1 - 0.005 * max(0, yr - 1)))
    deg_factor   = (1 - DEGRADATION) ** yr
    revenue      = ANNUAL_MWH * deg_factor * price_yr * cap_ratio_yr
    opex         = OPEX_EUR_MW_YR * CAPACITY_MW * (1.02 ** yr)
    cfads        = revenue - opex
    ds           = debt_service if yr <= DEBT_TENOR else 0
    eq_cf        = cfads - ds
    dscr         = cfads / ds if ds > 0 else float("inf")
    cash_flows_equity.append(eq_cf)
    flag = " *** DSCR<1" if dscr < 1.0 else ""
    print(f"{yr:>3}  {price_yr:>7.2f}  {cap_ratio_yr:>7.3f}  {revenue/1e3:>9.0f}k  "
          f"{opex/1e3:>7.0f}k  {cfads/1e3:>9.0f}k  {ds/1e3:>7.0f}k  "
          f"{eq_cf/1e3:>9.0f}k  {dscr:>6.3f}{flag}")

# ── Compute equity IRR ────────────────────────────────────────────────────────
lo, hi = -0.9, 5.0
def npv_eq(r, cfs=cash_flows_equity):
    return sum(cf / (1 + r) ** t for t, cf in enumerate(cfs))
for _ in range(200):
    mid = (lo + hi) / 2
    if npv_eq(mid) > 0: lo = mid
    else: hi = mid
irr_equity = (lo + hi) / 2

print()
print(f"Equity IRR (Bear Merchant): {irr_equity*100:.2f}%")
# Unlevered NPV @ 7% WACC
unlev_cfs = [-CAPEX_TOTAL]
for y in range(1, 26):
    rev = ANNUAL_MWH*(1-DEGRADATION)**y*bear['base_price']*(1+bear['price_growth'])**y*max(0.30,bear['capture_ratio']*(1-0.005*max(0,y-1)))
    opx = OPEX_EUR_MW_YR*CAPACITY_MW*(1.02**y)
    unlev_cfs.append(rev - opx)
unlev_npv = sum(cf/(1.07)**t for t,cf in enumerate(unlev_cfs))
print(f"NPV @ 7% WACC (unlevered): EUR {unlev_npv/1e6:.1f}M")
print()
dscr_vals = []
for yr in range(1, DEBT_TENOR + 1):
    price_yr     = bear["base_price"] * (1 + bear["price_growth"]) ** yr
    cap_ratio_yr = max(0.30, bear["capture_ratio"] * (1 - 0.005 * max(0, yr - 1)))
    deg_factor   = (1 - DEGRADATION) ** yr
    revenue      = ANNUAL_MWH * deg_factor * price_yr * cap_ratio_yr
    opex         = OPEX_EUR_MW_YR * CAPACITY_MW * (1.02 ** yr)
    cfads        = revenue - opex
    dscr_vals.append(cfads / debt_service)
print(f"Min DSCR (yrs 1-{DEBT_TENOR}): {min(dscr_vals):.3f}")
print(f"Years with DSCR < 1.0: {sum(1 for d in dscr_vals if d < 1.0)}")
print(f"Years with DSCR < 1.1: {sum(1 for d in dscr_vals if d < 1.1)}")
