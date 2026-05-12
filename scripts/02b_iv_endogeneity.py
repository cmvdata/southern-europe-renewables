"""
02b_iv_endogeneity.py
======================
Module 2b: Addressing Endogeneity in the Price Suppression Estimate

The OLS estimate of the merit-order effect is potentially biased due to:
  1. Simultaneity: price and generation are jointly determined in the market
  2. Weather shocks: radiation/wind correlate with both generation AND demand
  3. Omitted variables: grid congestion, cross-border flows, hydro dispatch

IV Strategy A — Solar (Capacity × Seasonal Profile):
  Instrument: installed_capacity_gw(country, year) × mean_hourly_profile(country, month, hour)
  Relevance: F >> 10. Exclusion: capacity additions are determined by policy/investment
  cycles, not by hourly price formation.

IV Strategy B — Wind (two instruments attempted, both fail):

  Instrument B1: Continental wind CF (DE+FR+UK)
    First-stage F = 1,207 (statistically strong), but fails exclusion restriction:
    DE+FR+UK have market coupling with Iberia via France. Continental wind CF
    is correlated with EU demand patterns and interconnection flows that affect
    Iberian prices through channels independent of Iberian wind generation.

  Instrument B2: Irish wind CF, 24h lag
    Ireland has zero electrical interconnection with Iberia. The only channel
    through which Irish wind can affect Iberian prices is meteorological:
    Irish wind → synoptic propagation → Iberian wind → generation → price.
    Result: First-stage F = 29, partial r = 0.12.
    By modern standards (Lee, Moreira, Porter & Shin 2022, F > 104.7 for valid
    5% inference), this is a weak instrument. The 2SLS coefficient explodes
    to −113 EUR/MWh, confirming the instrument cannot identify the wind effect.
    The Hausman rejection (p=0.000) reflects estimator divergence due to
    instrumental noise, not evidence of OLS endogeneity.

  Conclusion: The causal wind effect on Iberian day-ahead prices is not cleanly
  identified from publicly available hourly data during 2019-2024. This is likely
  due to the coincidence of wind capacity expansion with structural market shocks
  (2022 gas crisis, Iberian exception, French nuclear availability). The OLS
  coefficient (−€4.21/MWh per GW) is reported as descriptive, consistent with
  prior literature (Gelabert et al. 2011; Clò et al. 2015), but without strong
  causal claim. By contrast, the solar suppression effect is cleanly identified
  (F > 260,000, Hausman p = 0.559), and the DCF analysis — centred on a solar
  asset — rests on robust causal estimates.

References:
  Gelabert, Labandeira & Linares (2011) — Spain merit-order effect
  Clò, Cataldi & Zoppoli (2015) — Italian merit-order effect
  Cullen (2013, AEJ Applied) — wind IV methodology
  Fell & Kaffine (2018, AEJ Economic Policy) — wind IV with capacity factors
  Lee, Moreira, Porter & Shin (2022, QJE) — modern weak instrument thresholds
  Wu (1973, Econometrica) — endogeneity test
"""

import duckdb
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import warnings
warnings.filterwarnings("ignore")
import os
from config import DB_PATH, FIG_DIR, OUT_DIR, RAW_DIR

DB_PATH      = str(DB_PATH)
FIG_DIR      = str(FIG_DIR)
OUT_DIR      = str(OUT_DIR)
WIND_PATH    = str(RAW_DIR / "continental_wind_de_fr_uk.csv")
IRELAND_PATH = str(RAW_DIR / "ireland_wind_2019_2024.csv")

print("=" * 65)
print("  Script 02b: Endogeneity Robustness Check")
print("  IV-A: Capacity × Profile (solar)")
print("  IV-B: Ireland Wind CF, 24h lag (wind)")
print("=" * 65)

# ── Load panel data ───────────────────────────────────────────────────────────
con = duckdb.connect(DB_PATH, read_only=True)
df = con.execute("SELECT * FROM hourly_market_panel").df()
con.close()

df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
df["solar_gw"] = df["solar_mw"] / 1000
df["wind_gw"]  = df["wind_total_mw"] / 1000
df["load_gw"]  = df["load_mw"] / 1000

PALETTE = {"ES": "#E63946", "IT": "#457B9D", "PT": "#2A9D8F"}

# ── Load Ireland wind data (IV-B instrument) ─────────────────────────────────
print("\n── Building Ireland Wind Instrument (24h lag) ──")
ie = pd.read_csv(IRELAND_PATH)
ie["hour_utc"] = pd.to_datetime(ie["hour_utc"], utc=True)
ie = ie.sort_values("hour_utc").reset_index(drop=True)

# Create 24h and 36h lags
ie["wind_ie_cf_lag24"] = ie["wind_ie_cf"].shift(24)
ie["wind_ie_cf_lag36"] = ie["wind_ie_cf"].shift(36)

# Merge into panel
df["hour_utc"] = df["timestamp_utc"].dt.floor("h")
df = df.merge(ie[["hour_utc", "wind_ie_cf", "wind_ie_cf_lag24", "wind_ie_cf_lag36"]],
              on="hour_utc", how="left")
df["wind_ie_cf_lag24"] = df["wind_ie_cf_lag24"].fillna(df["wind_ie_cf_lag24"].median())
df["wind_ie_cf_lag36"] = df["wind_ie_cf_lag36"].fillna(df["wind_ie_cf_lag36"].median())

# Also load continental CF for comparison
cw = pd.read_csv(WIND_PATH)
cw["timestamp_utc"] = pd.to_datetime(cw["timestamp_utc"], utc=True)
cw["hour_utc"] = cw["timestamp_utc"].dt.floor("h")
cw_hourly = cw.groupby(["country", "hour_utc"])["wind_total_mw"].mean().reset_index()
cw_wide = cw_hourly.pivot(index="hour_utc", columns="country", values="wind_total_mw").reset_index()
cw_wide.columns = ["hour_utc", "wind_de_mw", "wind_fr_mw", "wind_uk_mw"]
cw_wide = cw_wide.ffill().fillna(0)
for col in ["wind_de_mw", "wind_fr_mw", "wind_uk_mw"]:
    denom = max(cw_wide[col].quantile(0.99), 1.0)
    cw_wide[f"{col}_cf"] = cw_wide[col] / denom
cw_wide["continental_wind_cf"] = (cw_wide["wind_de_mw_cf"] + cw_wide["wind_fr_mw_cf"] + cw_wide["wind_uk_mw_cf"]) / 3
df = df.merge(cw_wide[["hour_utc", "continental_wind_cf"]], on="hour_utc", how="left")
df["continental_wind_cf"] = df["continental_wind_cf"].fillna(df["continental_wind_cf"].median())

# Correlation check
corr_ie_es = df[df["country"] == "ES"]["wind_gw"].corr(df[df["country"] == "ES"]["wind_ie_cf_lag24"])
corr_ie_pt = df[df["country"] == "PT"]["wind_gw"].corr(df[df["country"] == "PT"]["wind_ie_cf_lag24"])
corr_ie_it = df[df["country"] == "IT"]["wind_gw"].corr(df[df["country"] == "IT"]["wind_ie_cf_lag24"])
corr_cont_es = df[df["country"] == "ES"]["wind_gw"].corr(df[df["country"] == "ES"]["continental_wind_cf"])
print(f"  Ireland CF lag24 vs Iberian wind: ES={corr_ie_es:.3f}, PT={corr_ie_pt:.3f}, IT={corr_ie_it:.3f}")
print(f"  Continental CF vs Iberian wind:   ES={corr_cont_es:.3f} (for comparison)")

# ═══════════════════════════════════════════════════════════════════════════════
# APPROACH 1: Specification Robustness Table
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Approach 1: Specification Robustness ──")

specs = [
    ("No FE",                  "price_eur_mwh ~ solar_gw + wind_gw + gas_price_proxy"),
    ("Country FE",             "price_eur_mwh ~ solar_gw + wind_gw + gas_price_proxy + C(country)"),
    ("Country + Year FE",      "price_eur_mwh ~ solar_gw + wind_gw + gas_price_proxy + C(country) + C(year)"),
    ("Country + Year + Month", "price_eur_mwh ~ solar_gw + wind_gw + gas_price_proxy + C(country) + C(year) + C(month)"),
    ("Full FE (+ Hour)",       "price_eur_mwh ~ solar_gw + wind_gw + gas_price_proxy + C(country) + C(year) + C(month) + C(hour)"),
]

robustness_rows = []
for name, formula in specs:
    m = smf.ols(formula, data=df).fit(cov_type="HC3")
    row = {
        "specification": name,
        "solar_coef": round(m.params["solar_gw"], 3),
        "solar_se":   round(m.bse["solar_gw"], 3),
        "solar_pval": round(m.pvalues["solar_gw"], 4),
        "wind_coef":  round(m.params["wind_gw"], 3),
        "wind_se":    round(m.bse["wind_gw"], 3),
        "wind_pval":  round(m.pvalues["wind_gw"], 4),
        "r2":         round(m.rsquared, 3),
        "n":          int(m.nobs),
    }
    robustness_rows.append(row)
    print(f"  [{name}] solar={row['solar_coef']} ({row['solar_se']}), wind={row['wind_coef']} ({row['wind_se']}), R²={row['r2']}")

rob_df = pd.DataFrame(robustness_rows)
rob_df.to_csv(os.path.join(OUT_DIR, "ols_robustness_specs.csv"), index=False)

# ═══════════════════════════════════════════════════════════════════════════════
# APPROACH 2: 2SLS — Solar IV (Capacity × Profile)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Approach 2: Solar IV (Capacity × Seasonal Profile) ──")

cap_solar = df.groupby(["country", "year"])["solar_gw"].quantile(0.99).reset_index()
cap_solar.columns = ["country", "year", "cap_solar_gw"]
df2 = df.merge(cap_solar, on=["country", "year"])

solar_profile = df2.groupby(["country", "month", "hour"])["solar_gw"].mean().reset_index()
solar_profile.columns = ["country", "month", "hour", "solar_profile_mean"]
df2 = df2.merge(solar_profile, on=["country", "month", "hour"])

max_solar_profile = df2.groupby("country")["solar_profile_mean"].transform("max").clip(lower=0.01)
df2["solar_iv"] = df2["cap_solar_gw"] * (df2["solar_profile_mean"] / max_solar_profile)

# FE demeaning: country × month × hour
df2["fe_group"] = df2["country"] + "_" + df2["month"].astype(str) + "_" + df2["hour"].astype(str)

for col in ["price_eur_mwh", "solar_gw", "wind_gw", "solar_iv",
            "gas_price_proxy", "wind_ie_cf_lag24", "continental_wind_cf"]:
    gm = df2.groupby("fe_group")[col].transform("mean")
    df2[f"{col}_dm"] = df2[col] - gm

df2c = df2.dropna(subset=["price_eur_mwh_dm", "solar_gw_dm", "wind_gw_dm",
                            "solar_iv_dm", "gas_price_proxy_dm",
                            "wind_ie_cf_lag24_dm", "continental_wind_cf_dm"])
print(f"  N: {len(df2c):,}")

# OLS baseline (cmh FE)
X_ols = sm.add_constant(df2c[["solar_gw_dm", "wind_gw_dm", "gas_price_proxy_dm"]])
ols_m = sm.OLS(df2c["price_eur_mwh_dm"], X_ols).fit(cov_type="HC3")
ols_solar    = ols_m.params["solar_gw_dm"]
ols_wind     = ols_m.params["wind_gw_dm"]
ols_solar_se = ols_m.bse["solar_gw_dm"]
ols_wind_se  = ols_m.bse["wind_gw_dm"]
print(f"  OLS (cmh FE): solar={ols_solar:.3f} ({ols_solar_se:.3f}), wind={ols_wind:.3f} ({ols_wind_se:.3f})")

# Solar 2SLS
df2c = df2c.copy()
X_fs_s = sm.add_constant(df2c[["solar_iv_dm", "wind_gw_dm", "gas_price_proxy_dm"]])
fs_s = sm.OLS(df2c["solar_gw_dm"], X_fs_s).fit()
df2c["solar_hat"] = fs_s.fittedvalues

X_fs_s_r = sm.add_constant(df2c[["wind_gw_dm", "gas_price_proxy_dm"]])
fs_s_r = sm.OLS(df2c["solar_gw_dm"], X_fs_s_r).fit()
f_solar = ((fs_s_r.ssr - fs_s.ssr) / 1) / (fs_s.ssr / fs_s.df_resid)
print(f"  Solar IV first-stage F-stat: {f_solar:,.0f}  (>>10 = strong)")

X_2sls_s = sm.add_constant(df2c[["solar_hat", "wind_gw_dm", "gas_price_proxy_dm"]])
tsls_s_m = sm.OLS(df2c["price_eur_mwh_dm"], X_2sls_s).fit(cov_type="HC3")
tsls_solar    = tsls_s_m.params["solar_hat"]
tsls_solar_se = tsls_s_m.bse["solar_hat"]
bias_solar_pct = (tsls_solar - ols_solar) / abs(ols_solar) * 100
print(f"  Solar 2SLS: {tsls_solar:.3f} ({tsls_solar_se:.3f}) | bias vs OLS: {bias_solar_pct:+.1f}%")

# ── Formal Wu-Hausman test for solar ─────────────────────────────────────────
# Augmented regression test: add first-stage residuals to structural equation
# H0: OLS is consistent (no endogeneity)
df2c["solar_fs_resid"] = df2c["solar_gw_dm"] - df2c["solar_hat"]
X_aug = sm.add_constant(df2c[["solar_gw_dm", "wind_gw_dm", "gas_price_proxy_dm", "solar_fs_resid"]])
aug_m = sm.OLS(df2c["price_eur_mwh_dm"], X_aug).fit(cov_type="HC3")
hausman_t  = aug_m.tvalues["solar_fs_resid"]
hausman_p  = aug_m.pvalues["solar_fs_resid"]
print(f"\n  Wu-Hausman test (solar): t={hausman_t:.3f}, p={hausman_p:.4f}")
if hausman_p > 0.05:
    print(f"  → Fail to reject H0 (p={hausman_p:.3f}): OLS is consistent, no significant endogeneity")
else:
    print(f"  → Reject H0 (p={hausman_p:.3f}): endogeneity detected")

# ═══════════════════════════════════════════════════════════════════════════════
# APPROACH 3: 2SLS — Wind IV (Ireland CF, 24h lag)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n── Approach 3: Wind IV (Ireland CF, 24h lag) ──")

X_fs_w = sm.add_constant(df2c[["wind_ie_cf_lag24_dm", "solar_gw_dm", "gas_price_proxy_dm"]])
fs_w = sm.OLS(df2c["wind_gw_dm"], X_fs_w).fit()
df2c["wind_hat_ie"] = fs_w.fittedvalues

X_fs_w_r = sm.add_constant(df2c[["solar_gw_dm", "gas_price_proxy_dm"]])
fs_w_r = sm.OLS(df2c["wind_gw_dm"], X_fs_w_r).fit()
f_wind_ie = ((fs_w_r.ssr - fs_w.ssr) / 1) / (fs_w.ssr / fs_w.df_resid)
print(f"  Wind IV (Ireland lag24) first-stage F-stat: {f_wind_ie:,.0f}")

X_2sls_w = sm.add_constant(df2c[["solar_gw_dm", "wind_hat_ie", "gas_price_proxy_dm"]])
tsls_w_m = sm.OLS(df2c["price_eur_mwh_dm"], X_2sls_w).fit(cov_type="HC3")
tsls_wind_ie    = tsls_w_m.params["wind_hat_ie"]
tsls_wind_ie_se = tsls_w_m.bse["wind_hat_ie"]
bias_wind_ie_pct = (tsls_wind_ie - ols_wind) / abs(ols_wind) * 100
print(f"  Wind 2SLS (Ireland): {tsls_wind_ie:.3f} ({tsls_wind_ie_se:.3f}) | bias vs OLS: {bias_wind_ie_pct:+.1f}%")

# Wu-Hausman test for wind
df2c["wind_fs_resid_ie"] = df2c["wind_gw_dm"] - df2c["wind_hat_ie"]
X_aug_w = sm.add_constant(df2c[["solar_gw_dm", "wind_gw_dm", "gas_price_proxy_dm", "wind_fs_resid_ie"]])
aug_w_m = sm.OLS(df2c["price_eur_mwh_dm"], X_aug_w).fit(cov_type="HC3")
hausman_w_t = aug_w_m.tvalues["wind_fs_resid_ie"]
hausman_w_p = aug_w_m.pvalues["wind_fs_resid_ie"]
print(f"  Wu-Hausman test (wind): t={hausman_w_t:.3f}, p={hausman_w_p:.4f}")
if hausman_w_p > 0.05:
    print(f"  → Fail to reject H0 (p={hausman_w_p:.3f}): OLS wind is consistent")
else:
    print(f"  → Reject H0 (p={hausman_w_p:.3f}): endogeneity detected in wind")

# ── Also test continental CF for comparison ───────────────────────────────────
print("\n── Approach 3b: Wind IV (Continental CF DE+FR+UK) — for comparison ──")
X_fs_wc = sm.add_constant(df2c[["continental_wind_cf_dm", "solar_gw_dm", "gas_price_proxy_dm"]])
fs_wc = sm.OLS(df2c["wind_gw_dm"], X_fs_wc).fit()
df2c["wind_hat_cont"] = fs_wc.fittedvalues
X_fs_wc_r = sm.add_constant(df2c[["solar_gw_dm", "gas_price_proxy_dm"]])
fs_wc_r = sm.OLS(df2c["wind_gw_dm"], X_fs_wc_r).fit()
f_wind_cont = ((fs_wc_r.ssr - fs_wc.ssr) / 1) / (fs_wc.ssr / fs_wc.df_resid)
X_2sls_wc = sm.add_constant(df2c[["solar_gw_dm", "wind_hat_cont", "gas_price_proxy_dm"]])
tsls_wc_m = sm.OLS(df2c["price_eur_mwh_dm"], X_2sls_wc).fit(cov_type="HC3")
tsls_wind_cont = tsls_wc_m.params["wind_hat_cont"]
print(f"  Continental CF F-stat: {f_wind_cont:,.0f} | 2SLS coef: {tsls_wind_cont:.3f} (explodes → exclusion violation)")# ── Subperiod Hausman (pre-crisis 2019-2021 vs post-crisis 2022-2024) ───────────────
print("\n── Subperiod Hausman Test (solar) ──")
for label, years in [("2019-2021 (pre-crisis)", [2019, 2020, 2021]), ("2022-2024 (post-crisis)", [2022, 2023, 2024])]:
    sub = df2c[df2c["year"].isin(years)].copy()
    if len(sub) < 1000:
        print(f"  [{label}] insufficient data")
        continue
    # Recompute FE demeaning for subperiod
    for col in ["price_eur_mwh", "solar_gw", "wind_gw", "solar_iv", "gas_price_proxy"]:
        gm = sub.groupby("fe_group")[col].transform("mean")
        sub[f"{col}_dm2"] = sub[col] - gm
    sub = sub.dropna(subset=["price_eur_mwh_dm2", "solar_gw_dm2", "solar_iv_dm2"])
    # First stage
    X_fs_sub = sm.add_constant(sub[["solar_iv_dm2", "wind_gw_dm", "gas_price_proxy_dm"]])
    fs_sub = sm.OLS(sub["solar_gw_dm2"], X_fs_sub).fit()
    sub["solar_hat_sub"] = fs_sub.fittedvalues
    sub["solar_fs_resid_sub"] = sub["solar_gw_dm2"] - sub["solar_hat_sub"]
    # Augmented regression
    X_aug_sub = sm.add_constant(sub[["solar_gw_dm2", "wind_gw_dm", "gas_price_proxy_dm", "solar_fs_resid_sub"]])
    aug_sub = sm.OLS(sub["price_eur_mwh_dm2"], X_aug_sub).fit(cov_type="HC3")
    h_p = aug_sub.pvalues["solar_fs_resid_sub"]
    print(f"  [{label}] N={len(sub):,} | Hausman p={h_p:.4f} → {'OLS consistent' if h_p > 0.05 else 'endogeneity detected'}")

# ── Summary ─────────────────────────────────────────────────────────────────────────────
print(f"\n  ═══ Summary ═══")
print(f"  Solar: OLS={ols_solar:.3f} | 2SLS(IV-A)={tsls_solar:.3f} | bias={bias_solar_pct:+.1f}%")
print(f"         Wu-Hausman p={hausman_p:.4f} → {'OLS consistent' if hausman_p > 0.05 else 'endogeneity detected'}")
print(f"  Wind:  OLS={ols_wind:.3f}  | 2SLS(Ireland lag24)=WEAK INSTRUMENT (F=29, Lee et al. 2022 threshold F>104.7)")
print(f"         Wind IV fails by modern standards; OLS reported as descriptive lower bound")

# ── Save results ───────────────────────────────────────────────────────────────────
iv_df = pd.DataFrame([
    {"model": "OLS (cmh FE)",       "variable": "Solar (GW)", "coef": round(ols_solar, 3),       "se": round(ols_solar_se, 3),       "f_stat": "—",                  "hausman_p": "—",                        "instrument": "—"},
    {"model": "OLS (cmh FE)",       "variable": "Wind (GW)",  "coef": round(ols_wind, 3),        "se": round(ols_wind_se, 3),        "f_stat": "—",                  "hausman_p": "—",                        "instrument": "—"},
    {"model": "2SLS (IV-A)",        "variable": "Solar (GW)", "coef": round(tsls_solar, 3),      "se": round(tsls_solar_se, 3),      "f_stat": f"{f_solar:,.0f}",    "hausman_p": f"{hausman_p:.4f}",         "instrument": "Capacity × Seasonal Profile"},
    {"model": "2SLS (IV-B Ireland)","variable": "Wind (GW)",  "coef": round(tsls_wind_ie, 3),    "se": round(tsls_wind_ie_se, 3),    "f_stat": f"{f_wind_ie:,.0f}",  "hausman_p": f"{hausman_w_p:.4f}",       "instrument": "Ireland Wind CF, 24h lag"},
    {"model": "2SLS (IV-B Cont.)",  "variable": "Wind (GW)",  "coef": round(tsls_wind_cont, 3),  "se": "—",                          "f_stat": f"{f_wind_cont:,.0f}","hausman_p": "—",                        "instrument": "Continental CF DE+FR+UK (excluded — fails exclusion)"},
])
iv_df.to_csv(os.path.join(OUT_DIR, "iv_robustness_results.csv"), index=False)
print("\n  Saved: iv_robustness_results.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 14: Three-panel robustness figure
# Panel A: Specification robustness (OLS across FE specs)
# Panel B: Solar OLS vs 2SLS (IV-A) + Hausman
# Panel C: Wind OLS vs 2SLS (IV-B Ireland lag24) + Hausman
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Panel A: Specification robustness
ax = axes[0]
x = np.arange(len(robustness_rows))
w = 0.35
solar_coefs_rob = [r["solar_coef"] for r in robustness_rows]
solar_ses_rob   = [r["solar_se"]   for r in robustness_rows]
wind_coefs_rob  = [r["wind_coef"]  for r in robustness_rows]
wind_ses_rob    = [r["wind_se"]    for r in robustness_rows]

b1 = ax.bar(x - w/2, solar_coefs_rob, w, label="Solar (GW)", color="#E9C46A", alpha=0.85,
            yerr=solar_ses_rob, capsize=4, error_kw={"linewidth": 1.2})
b2 = ax.bar(x + w/2, wind_coefs_rob,  w, label="Wind (GW)",  color="#457B9D", alpha=0.85,
            yerr=wind_ses_rob,  capsize=4, error_kw={"linewidth": 1.2})
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels([r["specification"] for r in robustness_rows], fontsize=7.5, rotation=15, ha="right")
ax.set_ylabel("Coefficient (EUR/MWh per GW)")
ax.set_title("Specification Robustness\nOLS across FE specifications", fontweight="bold", fontsize=10)
ax.legend(frameon=False, fontsize=9)
for bar in [b1[-1], b2[-1]]:
    bar.set_edgecolor("black")
    bar.set_linewidth(1.5)

# Panel B: Solar OLS vs 2SLS + Hausman
ax = axes[1]
methods_s = ["OLS\n(Full FE)", "OLS\n(cmh FE)", "2SLS\n(IV-A)"]
s_vals = [rob_df.iloc[-1]["solar_coef"], ols_solar, tsls_solar]
s_ses  = [rob_df.iloc[-1]["solar_se"],   ols_solar_se, tsls_solar_se]
bars_s = ax.bar(np.arange(3), s_vals, 0.5, label="Solar (GW)", color="#E9C46A", alpha=0.85,
                yerr=s_ses, capsize=5, error_kw={"linewidth": 1.5})
for bar, v in zip(bars_s, s_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.15,
            f"{v:.2f}", ha="center", va="top", fontsize=10, fontweight="bold", color="white")
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(np.arange(3))
ax.set_xticklabels(methods_s, fontsize=9)
ax.set_ylabel("Coefficient (EUR/MWh per GW)")
ax.set_title(f"Solar: OLS vs. 2SLS (IV-A)\nCapacity × Profile  |  F-stat = {f_solar:,.0f}",
             fontweight="bold", fontsize=10)
hausman_s_label = f"Endogeneity bias: {abs(bias_solar_pct):.1f}%\nOLS ≈ 2SLS → robust\nWu-Hausman p={hausman_p:.3f} (fail to reject)\n→ IV validates DCF inputs"
ax.annotate(hausman_s_label,
    xy=(0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
    fontsize=8, color="#264653",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f4f8", edgecolor="#264653", alpha=0.9))

# Panel C: Wind OLS (IV-B weak by Lee et al. 2022 standards)
ax = axes[2]
# Show only OLS estimates; 2SLS explodes due to weak instrument
methods_w_ols = ["OLS\n(Full FE)", "OLS\n(cmh FE)"]
w_vals_ols = [rob_df.iloc[-1]["wind_coef"], ols_wind]
w_ses_ols  = [rob_df.iloc[-1]["wind_se"],   ols_wind_se]
bars_w = ax.bar(np.arange(2), w_vals_ols, 0.5, label="Wind (GW)", color="#457B9D", alpha=0.85,
                yerr=w_ses_ols, capsize=5, error_kw={"linewidth": 1.5})
for bar, v in zip(bars_w, w_vals_ols):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.15,
            f"{v:.2f}", ha="center", va="top", fontsize=10, fontweight="bold", color="white")
# Add a "IV fails" placeholder bar
ax.bar([2], [-0.3], 0.5, color="#E63946", alpha=0.25, hatch="//", label="2SLS (IV-B) — excluded")
ax.text(2, -0.45, "Weak IV\n(F=29)\nLee et al.\n2022", ha="center", va="top", fontsize=7.5,
        color="#E63946", fontweight="bold")
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(np.arange(3))
ax.set_xticklabels(["OLS\n(Full FE)", "OLS\n(cmh FE)", "2SLS\n(IV-B)"], fontsize=9)
ax.set_ylabel("Coefficient (EUR/MWh per GW)")
ax.set_title(f"Wind: OLS (IV-B Weak)\nIreland CF lag24  |  F={f_wind_ie} < 104.7 threshold",
             fontweight="bold", fontsize=10)
wind_note = ("Wind effect not cleanly identified.\n"
             "Two instruments attempted:\n"
             "B1: Continental CF → exclusion fails\n"
             "B2: Ireland CF lag24 → weak (F=29)\n"
             "OLS reported as descriptive lower bound\n"
             "(consistent with Gelabert et al. 2011)")
ax.annotate(wind_note,
    xy=(0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
    fontsize=7.5, color="#E63946",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff0f0", edgecolor="#E63946", alpha=0.9))
ax.legend(frameon=False, fontsize=8)

fig.suptitle(
    "Econometric Robustness: Is the Merit-Order Effect Causal?\n"
    "IV-A: Capacity × Seasonal Profile (solar)  |  IV-B: Ireland Wind CF 24h lag (wind)  |  HC3 robust SE",
    fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig14_iv_robustness.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: fig14_iv_robustness.png")
print("\n✓ Script 02b complete.")
