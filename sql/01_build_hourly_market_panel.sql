-- ============================================================
-- SQL: Build hourly_market_panel
-- Dataset: analytics_market_data
-- 
-- This query mirrors what would run in BigQuery.
-- In this project it is executed via DuckDB (local substitute).
-- To migrate to BigQuery: replace DuckDB-specific syntax with
-- BigQuery equivalents (EXTRACT → EXTRACT, SAFE_DIVIDE → SAFE_DIVIDE).
-- ============================================================

CREATE OR REPLACE TABLE analytics_market_data.hourly_market_panel AS

WITH prices AS (
    -- Combine raw price tables for all three countries
    SELECT
        datetime_utc,
        country,
        iso3,
        price_da_eur_mwh
    FROM raw_market_data.raw_prices_es
    UNION ALL
    SELECT datetime_utc, country, iso3, price_da_eur_mwh
    FROM raw_market_data.raw_prices_pt
    UNION ALL
    SELECT datetime_utc, country, iso3, price_da_eur_mwh
    FROM raw_market_data.raw_prices_it
),

generation AS (
    -- Generation data from OPSD (solar + wind by country)
    SELECT
        datetime_utc,
        country,
        solar_gen_mwh,
        wind_gen_mwh,
        load_mwh
    FROM raw_market_data.raw_generation_combined
),

gas AS (
    -- TTF gas price (EUR/MWh) as proxy for marginal cost of gas plants
    SELECT
        date_utc,
        gas_price_eur_mwh
    FROM raw_market_data.raw_gas_ttf
)

SELECT
    p.datetime_utc,
    p.country,
    p.iso3,
    p.price_da_eur_mwh,

    -- Generation variables
    g.solar_gen_mwh,
    g.wind_gen_mwh,
    COALESCE(g.solar_gen_mwh, 0) + COALESCE(g.wind_gen_mwh, 0) AS renewable_gen_mwh,
    g.load_mwh,

    -- Renewable share (handle division by zero)
    CASE
        WHEN g.load_mwh > 0
        THEN (COALESCE(g.solar_gen_mwh, 0) + COALESCE(g.wind_gen_mwh, 0)) / g.load_mwh
        ELSE NULL
    END AS renewable_share,

    -- Gas price (joined on date)
    gas.gas_price_eur_mwh,

    -- Time features
    EXTRACT(HOUR FROM p.datetime_utc) AS hour,
    EXTRACT(MONTH FROM p.datetime_utc) AS month,
    EXTRACT(YEAR FROM p.datetime_utc) AS year,
    EXTRACT(DOW FROM p.datetime_utc) AS day_of_week,
    CASE WHEN EXTRACT(DOW FROM p.datetime_utc) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,

    -- Price indicators
    CASE WHEN p.price_da_eur_mwh <= 0 THEN 1 ELSE 0 END AS is_negative_price,
    CASE WHEN p.price_da_eur_mwh > 200 THEN 1 ELSE 0 END AS is_price_spike

FROM prices p
LEFT JOIN generation g
    ON p.datetime_utc = g.datetime_utc
    AND p.country = g.country
LEFT JOIN gas
    ON DATE_TRUNC('day', p.datetime_utc) = gas.date_utc

WHERE p.datetime_utc >= '2019-01-01'
  AND p.datetime_utc < '2025-01-01'
  AND p.price_da_eur_mwh IS NOT NULL

ORDER BY p.country, p.datetime_utc;
