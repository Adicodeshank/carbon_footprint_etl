-- =============================================================================
-- schema.sql — Normalized PostgreSQL schema for Carbon Footprint ETL
-- Run once to initialize the database:
--   psql -U postgres -d carbon_etl -f db/schema.sql
-- =============================================================================


-- -----------------------------------------------------------------------------
-- Table 1: countries
-- Reference table — one row per country
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS countries (
    id          SERIAL PRIMARY KEY,
    iso3        CHAR(3)      NOT NULL UNIQUE,   -- e.g. 'IND', 'USA', 'CHN'
    name        VARCHAR(100) NOT NULL,
    region      VARCHAR(100),                   -- e.g. 'South Asia'
    income_group VARCHAR(50),                   -- e.g. 'Upper middle income'
    created_at  TIMESTAMP DEFAULT NOW()
);


-- -----------------------------------------------------------------------------
-- Table 2: emissions
-- One row per country + sector + year
-- Core fact table from Climate TRACE
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS emissions (
    id              SERIAL PRIMARY KEY,
    country_iso3    CHAR(3)         NOT NULL REFERENCES countries(iso3),
    sector          VARCHAR(100)    NOT NULL,   -- e.g. 'power', 'transportation'
    year            SMALLINT        NOT NULL,

    -- Raw gas values in metric tonnes (Mt)
    co2_mt          NUMERIC(15, 4),
    ch4_mt          NUMERIC(15, 4),
    n2o_mt          NUMERIC(15, 4),

    -- Derived: CO2-equivalent using GWP weights (AR6)
    co2e_mt         NUMERIC(15, 4),

    -- Data provenance
    data_source     VARCHAR(100)    DEFAULT 'climatetrace',
    data_quality    SMALLINT        CHECK (data_quality BETWEEN 1 AND 5),
    is_estimated    BOOLEAN         DEFAULT FALSE,

    -- Audit
    inserted_at     TIMESTAMP       DEFAULT NOW(),
    updated_at      TIMESTAMP       DEFAULT NOW(),

    -- Prevent duplicate inserts on re-runs
    UNIQUE (country_iso3, sector, year)
);


-- -----------------------------------------------------------------------------
-- Table 3: economic_indicators
-- One row per country + year — GDP, population from World Bank
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS economic_indicators (
    id              SERIAL PRIMARY KEY,
    country_iso3    CHAR(3)         NOT NULL REFERENCES countries(iso3),
    year            SMALLINT        NOT NULL,

    gdp_usd         NUMERIC(20, 2),             -- current USD
    population      BIGINT,

    -- Intensity metrics (calculated in transform step)
    co2_per_gdp     NUMERIC(10, 6),             -- kg CO2 per $1000 GDP
    co2_per_capita  NUMERIC(10, 4),             -- tonnes CO2 per person

    -- Audit
    inserted_at     TIMESTAMP       DEFAULT NOW(),
    updated_at      TIMESTAMP       DEFAULT NOW(),

    UNIQUE (country_iso3, year)
);


-- -----------------------------------------------------------------------------
-- Table 4: alerts
-- Carbon culprit anomaly detection results — Phase 3
-- One row per detected spike event
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS alerts (
    id              SERIAL PRIMARY KEY,
    country_iso3    CHAR(3)         NOT NULL REFERENCES countries(iso3),
    sector          VARCHAR(100)    NOT NULL,
    year            SMALLINT        NOT NULL,

    co2_mt          NUMERIC(15, 4),             -- actual value that triggered
    rolling_mean    NUMERIC(15, 4),             -- baseline (5-yr rolling avg)
    rolling_std     NUMERIC(15, 4),             -- rolling standard deviation
    z_score         NUMERIC(8, 4),              -- how many std devs above mean

    -- NORMAL | WARNING | CRITICAL
    alert_level     VARCHAR(10)     NOT NULL CHECK (alert_level IN ('NORMAL', 'WARNING', 'CRITICAL')),

    -- Human-readable message for the dashboard
    alert_message   TEXT,

    detected_at     TIMESTAMP       DEFAULT NOW(),

    UNIQUE (country_iso3, sector, year)
);


-- -----------------------------------------------------------------------------
-- Indexes for fast dashboard queries
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_emissions_country_year
    ON emissions (country_iso3, year);

CREATE INDEX IF NOT EXISTS idx_emissions_sector
    ON emissions (sector);

CREATE INDEX IF NOT EXISTS idx_economic_country_year
    ON economic_indicators (country_iso3, year);

CREATE INDEX IF NOT EXISTS idx_alerts_level
    ON alerts (alert_level);

CREATE INDEX IF NOT EXISTS idx_alerts_country
    ON alerts (country_iso3);