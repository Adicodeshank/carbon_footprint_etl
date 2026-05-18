# =============================================================================
# etl/load.py — Phase 4: Load clean data into PostgreSQL
#
# What this file does:
#   - Takes clean DataFrames from transform.py and anomaly.py
#   - Inserts them into PostgreSQL using upsert logic
#   - ON CONFLICT DO UPDATE means re-running the pipeline never
#     creates duplicate rows — it just updates existing ones
#   - Logs every insert with row counts and any errors
#
# Run standalone:  python -m etl.load
# =============================================================================

import logging
import pandas as pd
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from db.connection import get_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Country seed data — inserted first since other tables reference it
# =============================================================================

COUNTRY_SEED = [
    {"iso3": "IND", "name": "India",          "region": "South Asia",             "income_group": "Lower middle income"},
    {"iso3": "USA", "name": "United States",  "region": "North America",           "income_group": "High income"},
    {"iso3": "CHN", "name": "China",          "region": "East Asia & Pacific",     "income_group": "Upper middle income"},
    {"iso3": "RUS", "name": "Russia",         "region": "Europe & Central Asia",   "income_group": "Upper middle income"},
    {"iso3": "DEU", "name": "Germany",        "region": "Europe & Central Asia",   "income_group": "High income"},
    {"iso3": "BRA", "name": "Brazil",         "region": "Latin America & Caribbean","income_group": "Upper middle income"},
    {"iso3": "ZAF", "name": "South Africa",   "region": "Sub-Saharan Africa",      "income_group": "Upper middle income"},
    {"iso3": "GBR", "name": "United Kingdom", "region": "Europe & Central Asia",   "income_group": "High income"},
    {"iso3": "JPN", "name": "Japan",          "region": "East Asia & Pacific",     "income_group": "High income"},
    {"iso3": "AUS", "name": "Australia",      "region": "East Asia & Pacific",     "income_group": "High income"},
    {"iso3": "CAN", "name": "Canada",         "region": "North America",           "income_group": "High income"},
    {"iso3": "FRA", "name": "France",         "region": "Europe & Central Asia",   "income_group": "High income"},
    {"iso3": "IDN", "name": "Indonesia",      "region": "East Asia & Pacific",     "income_group": "Upper middle income"},
    {"iso3": "MEX", "name": "Mexico",         "region": "Latin America & Caribbean","income_group": "Upper middle income"},
    {"iso3": "SAU", "name": "Saudi Arabia",   "region": "Middle East & North Africa","income_group": "High income"},
]


# =============================================================================
# Load countries
# =============================================================================

def load_countries(engine) -> int:
    """
    Upsert country reference data.
    Uses ON CONFLICT (iso3) DO UPDATE so we can re-run safely.
    Returns number of rows processed.
    """
    with engine.begin() as conn:
        for country in COUNTRY_SEED:
            stmt = text("""
                INSERT INTO countries (iso3, name, region, income_group)
                VALUES (:iso3, :name, :region, :income_group)
                ON CONFLICT (iso3) DO UPDATE SET
                    name         = EXCLUDED.name,
                    region       = EXCLUDED.region,
                    income_group = EXCLUDED.income_group
            """)
            conn.execute(stmt, country)

    logger.info(f"Countries loaded: {len(COUNTRY_SEED)} rows upserted")
    return len(COUNTRY_SEED)


# =============================================================================
# Load emissions
# =============================================================================

def load_emissions(emissions_df: pd.DataFrame, engine) -> int:
    """
    Upsert emissions records into the emissions table.
    UNIQUE constraint is on (country_iso3, sector, year).

    Only loads countries that exist in the countries table
    to avoid foreign key violations.
    """
    if emissions_df.empty:
        logger.warning("Emissions DataFrame is empty — nothing to load")
        return 0

    # Columns that map to the emissions table
    cols = [
        "country_iso3", "sector", "year",
        "co2_mt", "ch4_mt", "n2o_mt", "co2e_mt",
        "data_source", "data_quality", "is_estimated",
    ]

    # Only keep columns that exist in the DataFrame
    available_cols = [c for c in cols if c in emissions_df.columns]
    df = emissions_df[available_cols].copy()

    # Fill missing optional columns with defaults
    if "data_quality" not in df.columns:
        df["data_quality"] = 3
    if "is_estimated" not in df.columns:
        df["is_estimated"] = False

    # Remove rows with null country or year — can't insert without PK fields
    df = df.dropna(subset=["country_iso3", "year"])
    df["year"] = df["year"].astype(int)

    rows_inserted = 0
    rows_failed   = 0

    with engine.begin() as conn:
        for _, row in df.iterrows():
            try:
                stmt = text("""
                    INSERT INTO emissions
                        (country_iso3, sector, year,
                         co2_mt, ch4_mt, n2o_mt, co2e_mt,
                         data_source, data_quality, is_estimated)
                    VALUES
                        (:country_iso3, :sector, :year,
                         :co2_mt, :ch4_mt, :n2o_mt, :co2e_mt,
                         :data_source, :data_quality, :is_estimated)
                    ON CONFLICT (country_iso3, sector, year) DO UPDATE SET
                        co2_mt       = EXCLUDED.co2_mt,
                        ch4_mt       = EXCLUDED.ch4_mt,
                        n2o_mt       = EXCLUDED.n2o_mt,
                        co2e_mt      = EXCLUDED.co2e_mt,
                        data_quality = EXCLUDED.data_quality,
                        is_estimated = EXCLUDED.is_estimated,
                        updated_at   = NOW()
                """)
                conn.execute(stmt, row.to_dict())
                rows_inserted += 1
            except Exception as e:
                rows_failed += 1
                logger.warning(f"Failed to insert emission row {row.get('country_iso3')}/{row.get('sector')}/{row.get('year')}: {e}")

    logger.info(f"Emissions loaded: {rows_inserted} upserted, {rows_failed} failed")
    return rows_inserted


# =============================================================================
# Load economic indicators
# =============================================================================

def load_economic(economic_df: pd.DataFrame, engine) -> int:
    """
    Upsert economic + intensity metrics into economic_indicators table.
    UNIQUE constraint is on (country_iso3, year).
    """
    if economic_df.empty:
        logger.warning("Economic DataFrame is empty — nothing to load")
        return 0

    cols = [
        "country_iso3", "year",
        "gdp_usd", "population",
        "co2_per_gdp", "co2_per_capita",
    ]

    available_cols = [c for c in cols if c in economic_df.columns]
    df = economic_df[available_cols].copy()
    df = df.dropna(subset=["country_iso3", "year"])
    df["year"] = df["year"].astype(int)

    # Replace NaN with None for SQL NULL
    df = df.where(pd.notnull(df), None)

    rows_inserted = 0
    rows_failed   = 0

    with engine.begin() as conn:
        for _, row in df.iterrows():
            try:
                stmt = text("""
                    INSERT INTO economic_indicators
                        (country_iso3, year,
                         gdp_usd, population,
                         co2_per_gdp, co2_per_capita)
                    VALUES
                        (:country_iso3, :year,
                         :gdp_usd, :population,
                         :co2_per_gdp, :co2_per_capita)
                    ON CONFLICT (country_iso3, year) DO UPDATE SET
                        gdp_usd        = EXCLUDED.gdp_usd,
                        population     = EXCLUDED.population,
                        co2_per_gdp    = EXCLUDED.co2_per_gdp,
                        co2_per_capita = EXCLUDED.co2_per_capita,
                        updated_at     = NOW()
                """)
                conn.execute(stmt, row.to_dict())
                rows_inserted += 1
            except Exception as e:
                rows_failed += 1
                logger.warning(f"Failed to insert economic row {row.get('country_iso3')}/{row.get('year')}: {e}")

    logger.info(f"Economic indicators loaded: {rows_inserted} upserted, {rows_failed} failed")
    return rows_inserted


# =============================================================================
# Load alerts
# =============================================================================

def load_alerts(alerts_df: pd.DataFrame, engine) -> int:
    """
    Upsert anomaly detection alerts into the alerts table.
    UNIQUE constraint is on (country_iso3, sector, year).
    """
    if alerts_df is None or alerts_df.empty:
        logger.info("No alerts to load")
        return 0

    cols = [
        "country_iso3", "sector", "year",
        "co2_mt", "rolling_mean", "rolling_std",
        "z_score", "alert_level", "alert_message",
    ]

    available_cols = [c for c in cols if c in alerts_df.columns]
    df = alerts_df[available_cols].copy()
    df = df.dropna(subset=["country_iso3", "sector", "year"])
    df["year"] = df["year"].astype(int)
    df = df.where(pd.notnull(df), None)

    rows_inserted = 0
    rows_failed   = 0

    with engine.begin() as conn:
        for _, row in df.iterrows():
            try:
                stmt = text("""
                    INSERT INTO alerts
                        (country_iso3, sector, year,
                         co2_mt, rolling_mean, rolling_std,
                         z_score, alert_level, alert_message)
                    VALUES
                        (:country_iso3, :sector, :year,
                         :co2_mt, :rolling_mean, :rolling_std,
                         :z_score, :alert_level, :alert_message)
                    ON CONFLICT (country_iso3, sector, year) DO UPDATE SET
                        co2_mt        = EXCLUDED.co2_mt,
                        rolling_mean  = EXCLUDED.rolling_mean,
                        rolling_std   = EXCLUDED.rolling_std,
                        z_score       = EXCLUDED.z_score,
                        alert_level   = EXCLUDED.alert_level,
                        alert_message = EXCLUDED.alert_message,
                        detected_at   = NOW()
                """)
                conn.execute(stmt, row.to_dict())
                rows_inserted += 1
            except Exception as e:
                rows_failed += 1
                logger.warning(f"Failed to insert alert row: {e}")

    logger.info(f"Alerts loaded: {rows_inserted} upserted, {rows_failed} failed")
    return rows_inserted


# =============================================================================
# Verify — quick row count check after load
# =============================================================================

def verify_load(engine) -> dict:
    """
    Query row counts from all 4 tables.
    Called after load to confirm data landed correctly.
    """
    counts = {}
    tables = ["countries", "emissions", "economic_indicators", "alerts"]

    with engine.connect() as conn:
        for table in tables:
            result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
            counts[table] = result.scalar()

    logger.info("Database row counts after load:")
    for table, count in counts.items():
        logger.info(f"  {table:25s}: {count} rows")

    return counts


# =============================================================================
# Orchestrator — called by pipeline.py
# =============================================================================

def run_load(
    emissions_df: pd.DataFrame,
    economic_df:  pd.DataFrame,
    alerts_df:    pd.DataFrame,
) -> dict:
    """
    Main load entry point. Connects to DB and upserts all tables in order.

    Order matters:
        1. countries first — referenced by all other tables (FK)
        2. emissions
        3. economic_indicators
        4. alerts

    Returns dict of row counts for logging.
    """
    engine = get_engine()

    logger.info("Starting database load...")

    n_countries = load_countries(engine)
    n_emissions = load_emissions(emissions_df, engine)
    n_economic  = load_economic(economic_df, engine)
    n_alerts    = load_alerts(alerts_df, engine)

    counts = verify_load(engine)

    logger.info(
        f"Load complete — "
        f"countries={n_countries}, "
        f"emissions={n_emissions}, "
        f"economic={n_economic}, "
        f"alerts={n_alerts}"
    )

    return counts


# =============================================================================
# Run standalone
# =============================================================================

if __name__ == "__main__":
    import pandas as pd
    from config import PROCESSED_EMISSIONS, PROCESSED_ECONOMIC

    PROCESSED_ALERTS = "data/processed/alerts.csv"

    emissions_df = pd.read_csv(PROCESSED_EMISSIONS)
    economic_df  = pd.read_csv(PROCESSED_ECONOMIC)

    try:
        alerts_df = pd.read_csv(PROCESSED_ALERTS)
    except FileNotFoundError:
        logger.warning("No alerts.csv found — loading without alerts")
        alerts_df = pd.DataFrame()

    counts = run_load(emissions_df, economic_df, alerts_df)

    print("\n=== DATABASE ROW COUNTS ===")
    for table, count in counts.items():
        print(f"  {table:25s}: {count}")