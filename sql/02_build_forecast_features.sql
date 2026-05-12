-- ============================================================
-- SQL: Build forecast_features
-- Dataset: analytics_market_data
--
-- Adds lag features and rolling statistics for price forecasting.
-- ============================================================

CREATE OR REPLACE TABLE analytics_market_data.forecast_features AS

WITH base AS (
    SELECT *
    FROM analytics_market_data.hourly_market_panel
    WHERE price_da_eur_mwh IS NOT NULL
),

with_lags AS (
    SELECT
        *,
        -- Price lags (hours)
        LAG(price_da_eur_mwh, 1)   OVER (PARTITION BY country ORDER BY datetime_utc) AS price_lag_1h,
        LAG(price_da_eur_mwh, 2)   OVER (PARTITION BY country ORDER BY datetime_utc) AS price_lag_2h,
        LAG(price_da_eur_mwh, 24)  OVER (PARTITION BY country ORDER BY datetime_utc) AS price_lag_24h,
        LAG(price_da_eur_mwh, 48)  OVER (PARTITION BY country ORDER BY datetime_utc) AS price_lag_48h,
        LAG(price_da_eur_mwh, 168) OVER (PARTITION BY country ORDER BY datetime_utc) AS price_lag_168h,

        -- Rolling averages
        AVG(price_da_eur_mwh) OVER (
            PARTITION BY country
            ORDER BY datetime_utc
            ROWS BETWEEN 23 PRECEDING AND CURRENT ROW
        ) AS price_rolling_24h_avg,

        AVG(price_da_eur_mwh) OVER (
            PARTITION BY country
            ORDER BY datetime_utc
            ROWS BETWEEN 167 PRECEDING AND CURRENT ROW
        ) AS price_rolling_7d_avg,

        -- Renewable generation lags
        LAG(solar_gen_mwh, 24)  OVER (PARTITION BY country ORDER BY datetime_utc) AS solar_lag_24h,
        LAG(wind_gen_mwh, 24)   OVER (PARTITION BY country ORDER BY datetime_utc) AS wind_lag_24h

    FROM base
)

SELECT
    datetime_utc,
    country,
    iso3,
    price_da_eur_mwh,
    solar_gen_mwh,
    wind_gen_mwh,
    renewable_gen_mwh,
    renewable_share,
    load_mwh,
    gas_price_eur_mwh,
    hour,
    month,
    year,
    day_of_week,
    is_weekend,
    price_lag_1h,
    price_lag_2h,
    price_lag_24h,
    price_lag_48h,
    price_lag_168h,
    price_rolling_24h_avg,
    price_rolling_7d_avg,
    solar_lag_24h,
    wind_lag_24h
FROM with_lags
WHERE price_lag_168h IS NOT NULL  -- Remove rows without full lag history
ORDER BY country, datetime_utc;
