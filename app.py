import streamlit as st
import pandas as pd
import os
from PIL import Image

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Southern Europe Market Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    h1, h2, h3 { color: #E63946; font-family: 'Helvetica Neue', sans-serif; }
    .metric-box {
        background-color: #262730;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #E63946;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
OUT_DIR = os.path.join(BASE_DIR, "output")

# --- HELPERS ---
@st.cache_data
def load_csv(filename):
    path = os.path.join(OUT_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

def load_image(filename):
    path = os.path.join(FIG_DIR, filename)
    if os.path.exists(path):
        return Image.open(path)
    return None

# --- SIDEBAR ---
st.sidebar.title("⚡ Market Intelligence")
st.sidebar.markdown("### Southern Europe Power Markets")
st.sidebar.markdown("""
**Author:** Carlo (cmvdata)

This dashboard presents an end-to-end quantitative investment memo on the Spanish, Italian, and Portuguese day-ahead electricity markets (2019–2024).
""")

page = st.sidebar.radio("Navigation", [
    "1. Executive Summary",
    "2. Market Overview",
    "3. Price Suppression & Endogeneity",
    "4. Price Forecasting (XGBoost)",
    "5. Investment Screening (Solar)",
    "6. Hedge Ratio Optimization"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Data Sources:**")
st.sidebar.markdown("- Prices: Ember (Hourly)")
st.sidebar.markdown("- Generation: Energy-Charts / Fraunhofer ISE (Hourly)")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
if page == "1. Executive Summary":
    st.title("Executive Summary")
    st.markdown("""
    ### Project Objective
    To quantify the impact of renewable energy penetration on wholesale electricity prices in Southern Europe,
    prove the causality of the merit-order effect, and evaluate the financial viability of a hypothetical
    100 MW solar PV asset in Spain under current market conditions.

    ### Key Findings
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-box">
        <h4>Price Suppression (Causal)</h4>
        <p>Every 1 GW of solar generation suppresses the day-ahead price by <b>€2.82/MWh</b>.
        A 2SLS Instrumental Variable approach confirms this effect is robust to endogeneity bias (OLS bias &lt;1%).</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-box">
        <h4>Cannibalisation</h4>
        <p>The solar capture ratio in Spain has collapsed from 101.9% in 2019 to <b>67.3% in 2024</b>
        due to the intraday duck curve effect. Adding +10 GW would push it to 42.7%.</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-box">
        <h4>Investment Viability</h4>
        <p>A 100 MW merchant solar plant in Spain yields a <b>11.5% Equity IRR</b> under base case
        assumptions. A 10-year PPA at €55/MWh protects the bear downside (15.8% IRR vs. −7.5% merchant).</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Methodology")
    st.markdown("""
    1. **Data Engineering:** Processed 156,359 hours of real metered generation and price data (2019–2024) using DuckDB.
    2. **Econometrics & IV:** Estimated the merit-order effect using OLS with country, year, month, and hour fixed
       effects. Validated causality using a 2SLS Instrumental Variable approach (installed capacity × seasonal profile).
    3. **Machine Learning:** Trained an XGBoost regressor with price lags to forecast day-ahead prices (R²=0.782 on
       2023–2024 test set) and extracted SHAP values for feature importance.
    4. **Financial Modelling:** Built a rigorous DCF model (CAPEX €750k/MW, 70% debt @ 4.5%, 0.5% degradation) to
       screen a 100 MW solar asset, comparing Merchant vs. PPA strategies and simulating a +10 GW solar market shock.
    """)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: MARKET OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
elif page == "2. Market Overview":
    st.title("Market Overview (2019–2024)")
    st.markdown("Analysis of day-ahead prices and renewable generation growth across Spain, Italy, and Portugal.")

    st.subheader("Price Evolution & Volatility")
    img = load_image("fig01_price_evolution.png")
    if img: st.image(img, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        img = load_image("fig02_annual_avg_price.png")
        if img: st.image(img, use_container_width=True)
    with col2:
        img = load_image("fig03_negative_price_hours.png")
        if img: st.image(img, use_container_width=True)

    st.markdown("""
    **Insights:**
    - The 2021–2023 energy crisis drove unprecedented price spikes, heavily correlated with TTF gas prices.
    - 2024 saw a massive surge in **zero and negative price hours**, particularly in Spain, driven by high
      renewable output during low-demand periods.
    """)

    st.markdown("---")
    st.subheader("Renewable Generation Growth")
    img = load_image("fig04_renewable_growth.png")
    if img: st.image(img, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: PRICE SUPPRESSION & ENDOGENEITY
# ─────────────────────────────────────────────────────────────────────────────
elif page == "3. Price Suppression & Endogeneity":
    st.title("Renewable Price Suppression & Endogeneity")
    st.markdown("""
    Because wind and solar have near-zero marginal costs, they enter at the bottom of the merit order.
    This analysis quantifies how much each additional GW of renewable generation lowers the clearing price.
    """)

    st.subheader("Econometric Results (OLS with Fixed Effects)")
    img = load_image("fig05_price_suppression_coefs.png")
    if img: st.image(img, use_container_width=True)

    st.markdown("""
    **Insights:**
    - Controlling for country, year, month, and hour fixed effects, **1 GW of solar suppresses prices by €2.82/MWh**.
    - The wind coefficient is sign-consistent with prior literature but not cleanly identified — see Limitations.
    - R² = 0.582, N = 156,353 hourly observations.
    """)

    st.markdown("---")
    st.subheader("Endogeneity Robustness Check (Instrumental Variables)")
    st.markdown("""
    The OLS estimate is potentially biased by simultaneity and weather shocks. We implement a 2SLS Instrumental
    Variable approach using *installed capacity × seasonal profile* as an exogenous shifter for solar generation.
    """)
    img = load_image("fig14_iv_robustness.png")
    if img: st.image(img, use_container_width=True)

    st.markdown("""
    **IV Conclusion:** The solar IV estimate (−€3.59/MWh, F-stat = 260,051) confirms the OLS result is robust —
    OLS bias is less than 1%. The wind IV was excluded due to violation of the exclusion restriction
    (Lee et al. 2022 weak instrument threshold), and this limitation is documented explicitly.
    """)

    st.markdown("---")
    st.subheader("The Duck Curve & Cannibalisation")
    col1, col2 = st.columns(2)
    with col1:
        img = load_image("fig06_duck_curve.png")
        if img: st.image(img, use_container_width=True)
    with col2:
        img = load_image("fig07_capture_ratio.png")
        if img: st.image(img, use_container_width=True)

    st.markdown("""
    **The Cannibalisation Effect:**
    As solar capacity grows, it generates power at the exact same time as all other solar plants. This creates
    the "duck curve" (left), where midday prices collapse. Consequently, the **capture ratio** has plummeted
    in Spain and Portugal to **67.3% in 2024** (right).
    """)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4: PRICE FORECASTING
# ─────────────────────────────────────────────────────────────────────────────
elif page == "4. Price Forecasting (XGBoost)":
    st.title("Day-Ahead Price Forecasting")
    st.markdown("""
    An XGBoost regressor was trained on 2019–2022 hourly data to predict day-ahead prices, and tested on
    2023–2024 data. Features include generation, gas proxy, load, and **price lags (24h, 168h)** to anchor
    the model to the current price regime.
    """)

    img = load_image("fig08_xgb_forecast.png")
    if img: st.image(img, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        img = load_image("fig09_shap_importance.png")
        if img: st.image(img, use_container_width=True)
    with col2:
        img = load_image("fig10_actual_vs_predicted.png")
        if img: st.image(img, use_container_width=True)

    st.markdown("""
    **Model Evaluation:**
    - The model achieves an **R² of 0.782** on the 2023–2024 test set (MAE = 15.8 EUR/MWh).
    - **SHAP Values** confirm that the Gas Price Proxy is the dominant driver of absolute power prices,
      but Solar/Wind generation and temporal patterns dictate the intraday shape.
    - The initial model without price lags yielded R² = −0.167, illustrating the regime-shift risk
      in energy price models — a methodologically honest result documented in the Limitations section.
    """)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5: INVESTMENT SCREENING
# ─────────────────────────────────────────────────────────────────────────────
elif page == "5. Investment Screening (Solar)":
    st.title("Investment Screening: 100 MW Solar PV (Spain)")
    st.markdown("""
    Financial screening of a hypothetical 100 MW utility-scale solar asset in Spain. The model bridges the gap
    between market forecasting and investment decisions using an explicit **hourly capture price model**.
    """)

    img = load_image("fig11_capture_ratio_spain.png")
    if img: st.image(img, use_container_width=True)

    st.subheader("Rigorous DCF Model")
    st.markdown("""
    **Assumptions:** CAPEX: €750k/MW | OPEX: €12k/MW/yr | Capacity Factor: 22% | WACC: 7% | Lifetime: 25 years  
    **Debt:** 70% leverage @ 4.5% (18yr tenor) | **Degradation:** 0.5% p.a.  
    **Base Price:** €62/MWh (aligned with Iberian forward curve 2026–2028)  
    **PPA:** 10-year @ €55/MWh (LevelTen/Pexapark 2024 benchmark)
    """)

    img = load_image("fig12_npv_sensitivity.png")
    if img: st.image(img, use_container_width=True)

    df_npv = load_csv("npv_sensitivity.csv")
    if not df_npv.empty:
        st.dataframe(df_npv.style.format(precision=2))

    img = load_image("fig13_cumulative_dcf.png")
    if img: st.image(img, use_container_width=True)

    st.markdown("---")
    st.subheader("Equity IRR Sensitivity (Base Price × Debt Cost)")
    img = load_image("fig15_sensitivity_heatmap.png")
    if img: st.image(img, use_container_width=True)

    df_sens = load_csv("sensitivity_irr_table.csv")
    if not df_sens.empty:
        st.dataframe(df_sens.style.format(precision=1))

    st.markdown("---")
    st.subheader("Project Finance: DSCR Analysis")
    st.markdown("""
    The Debt Service Coverage Ratio (DSCR) is the primary metric used by project finance banks to assess
    loan serviceability. A DSCR below 1.0x implies covenant breach.
    """)
    img = load_image("fig16_dscr_by_scenario.png")
    if img: st.image(img, use_container_width=True)

    st.markdown("""
    **Investment Conclusion:**
    - **Base Case (11.5% Equity IRR):** The merchant project is viable, clearing the 7% WACC hurdle rate.
      The Base DSCR of 1.49x sits at the lower bound of typical bankability thresholds (1.35–1.50x),
      implying limited headroom for downside scenarios.
    - **Bear Case (−7.5% Equity IRR):** Under bear assumptions (capture 60%, base price €50/MWh, −1% real
      price decline), CFADS falls below debt service from year 3 onwards, with DSCR averaging 0.72x across
      years 3–18. This implies covenant breach — the project is **not financeable under these terms**.
    - **PPA Protection:** Securing a 10-year PPA at €55/MWh converts the Bear case from −7.5% to **+15.8%
      Equity IRR**, eliminating covenant breach risk entirely. This is the core commercial argument for
      contracting strategy.
    - **+10 GW Simulation:** If Spain adds 10 GW of solar capacity, the price during solar hours drops by
      €15.5/MWh. The capture ratio would fall to 42.7%, destroying merchant solar economics (IRR: 11.5% → −7.0%).
    """)

# ───────────────────────────────────────────────────────────────────────────────
# PAGE 6: HEDGE RATIO OPTIMIZATION
# ───────────────────────────────────────────────────────────────────────────────
elif page == "6. Hedge Ratio Optimization":
    st.title("Hedge Ratio Optimization")
    st.markdown("""
    Comparing 100% merchant exposure against a 100% PPA is a useful boundary test, but it is commercially
    unrealistic. Real-world developers contract a fraction of production to secure debt while leaving the
    remainder merchant to capture upside. This analysis reframes the investment question from
    **“whether to contract”** to **“how much to contract”**.
    """)

    st.subheader("Key Structural Finding: Tenor Mismatch")
    st.markdown("""
    Under the original **70% LTV** structure, no hedge ratio is sufficient to restore bankability because
    the 10-year PPA does not protect years 11–18 of the debt tenor. Reducing leverage to **60% LTV**
    restores bankability, showing that the constraint is **structural rather than purely contractual**.
    """)

    img = load_image("fig17_hedge_ratio_optimization.png")
    if img: st.image(img, use_container_width=True)

    st.markdown("---")
    st.subheader("Dual LTV Comparison")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="metric-box">
        <h4>70% LTV — No Bankable Hedge Ratio</h4>
        <p>Base min DSCR = 1.10x across all hedge ratios. The 10-year PPA covers years 1–10 of the
        18-year debt tenor, leaving years 11–18 fully merchant-exposed. No PPA coverage solves this
        back-end merchant tail.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-box">
        <h4>60% LTV — Bankable Across Full Range</h4>
        <p>Base min DSCR = 1.28x at all hedge ratios. The project is bankable even at 0% PPA coverage.
        However, <b>bankable ≠ investable</b>: 0% PPA yields PW NPV = €−6.9M. Higher hedge ratios
        are needed to maximise value.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Condensed Investment Memo Table — 60% LTV")

    df_hedge = load_csv("hedge_ratio_sensitivity.csv")
    if not df_hedge.empty:
        df_60 = df_hedge[df_hedge["ltv_case"] == "60% LTV"].copy()
        pivot = df_60.pivot_table(
            index="hedge_ratio",
            columns="scenario",
            values="equity_irr"
        ).reset_index()
        pivot["hedge_ratio"] = (pivot["hedge_ratio"] * 100).astype(int).astype(str) + "%"
        st.dataframe(pivot.style.format({c: "{:.1%}" for c in pivot.columns if c != "hedge_ratio"}))

    st.markdown("---")
    st.subheader("LTV Comparison at 0% Hedge Ratio")
    ltv_data = {
        "Metric": ["Equity amount", "Annual debt service", "Base min DSCR (0% PPA)", "Bankable at 0% PPA?"],
        "70% LTV": ["€22.5M", "€4.32M", "1.10x", "No"],
        "60% LTV": ["€30.0M", "€3.70M", "1.28x", "Yes"]
    }
    st.table(pd.DataFrame(ltv_data))

    st.markdown("---")
    st.markdown("""
    **Commercial Interpretation:**
    The model produces corner solutions (0% or 100%), while market practice clusters around 60–80%.
    This reflects real-world frictions not captured in the model, including counterparty risk,
    contract optionality, refinancing expectations, and merchant upside retention. The model assumes
    perfect PPA execution without basis or profile risk; in practice, full hedging is rarely achieved.

    > *The optimal hedge ratio is not an intrinsic property of the asset, but an equilibrium outcome
    > between financing constraints and risk allocation.*
    """)
