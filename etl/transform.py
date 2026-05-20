# =============================================================================
# etl/transform.py — Phase 2: Data Transformation
#
# What this file does (in order):
#   Step 1 — Load raw data from JSON files saved by extract.py
#   Step 2 — Clean nulls, fix types, validate values
#   Step 3 — Calculate CO2e using GWP weights (CH4×28, N2O×265)
#   Step 4 — Merge emissions + economic data on country + year
#   Step 5 — Calculate intensity metrics (CO2/GDP, CO2/capita)
#   Step 6 — Calculate Year-over-Year delta %
#   Step 7 — Build composite Carbon Efficiency Score (0-100)
#   Step 8 — Assign data quality scores
#   Step 9 — Save clean DataFrames to processed/ folder
#
# Run standalone:  python -m etl.transform
# =============================================================================

import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path

from config import (
    GWP_CH4,
    GWP_N2O,
    QUALITY_SOURCE_SCORES,
    RAW_EMISSIONS_FILE,
    RAW_WORLDBANK_FILE,
    PROCESSED_DATA_DIR,
    PROCESSED_EMISSIONS,
    PROCESSED_ECONOMIC,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

Path(PROCESSED_DATA_DIR).mkdir(parents=True, exist_ok=True)


# =============================================================================
# Step 1 — Load raw JSON files
# =============================================================================

def load_raw_emissions(filepath: str = RAW_EMISSIONS_FILE) -> pd.DataFrame:
    """
    Load the raw emissions JSON saved by ClimateTraceExtractor.
    Returns a DataFrame with one row per country + sector + year.
    """
    with open(filepath) as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    logger.info(f"Loaded emissions: {len(df)} rows from {filepath}")
    return df


def load_raw_economic(filepath: str = RAW_WORLDBANK_FILE) -> pd.DataFrame:
    """
    Load the raw World Bank JSON saved by WorldBankExtractor.
    Returns a DataFrame with one row per country + year.
    """
    with open(filepath) as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    logger.info(f"Loaded economic: {len(df)} rows from {filepath}")
    return df


# =============================================================================
# Step 2 — Clean emissions data
# =============================================================================

def clean_emissions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw emissions DataFrame:
    - Enforce correct data types
    - Fill missing gas values with 0 (absence of data = 0 emissions reported)
    - Drop rows with no country — completely unusable
    - Strip whitespace from string fields
    - Validate year is within sensible range
    """
    logger.info("Cleaning emissions data...")
    original_len = len(df)

    # Drop rows with no country at all — nothing to key on
    df = df.dropna(subset=["country_iso3"])
    df["country_iso3"] = df["country_iso3"].str.strip().str.upper()

    # Ensure sector and year have defaults
    df["sector"] = df["sector"].fillna("total").str.strip().str.lower()
    df["year"]   = pd.to_numeric(df["year"], errors="coerce").fillna(2022).astype(int)

    # Validate year range — drop anything clearly wrong
    df = df[df["year"].between(2000, 2030)]

    # Gas columns — missing means not reported, treat as 0
    for col in ["co2_mt", "ch4_mt", "n2o_mt"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # No negative emissions (data errors)
    for col in ["co2_mt", "ch4_mt", "n2o_mt"]:
        df[col] = df[col].clip(lower=0)

    # Boolean field
    df["is_estimated"] = df["is_estimated"].fillna(False).astype(bool)
    df["data_source"]  = df["data_source"].fillna("unknown").str.strip()

    dropped = original_len - len(df)
    logger.info(f"Emissions cleaned: {len(df)} rows kept, {dropped} dropped")
    return df.reset_index(drop=True)


def clean_economic(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw economic DataFrame:
    - Enforce types
    - Forward-fill missing GDP values within each country (most common gap)
    - Drop rows still missing GDP after fill (some countries have no data at all)
    - Validate population is positive
    """
    logger.info("Cleaning economic data...")

    df["country_iso3"] = df["country_iso3"].str.strip().str.upper()
    df["year"]         = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["gdp_usd"]      = pd.to_numeric(df["gdp_usd"],   errors="coerce")
    df["population"]   = pd.to_numeric(df["population"], errors="coerce")

    # Sort before forward-fill so years are in order per country
    df = df.sort_values(["country_iso3", "year"])

    # Forward-fill GDP within each country group
    # e.g. if 2020 GDP is missing but 2019 exists, use 2019 value
    df["gdp_usd"] = df.groupby("country_iso3")["gdp_usd"].ffill()

    # Backward-fill as fallback (for early years)
    df["gdp_usd"] = df.groupby("country_iso3")["gdp_usd"].bfill()

    # Same for population
    df["population"] = df.groupby("country_iso3")["population"].ffill()
    df["population"] = df.groupby("country_iso3")["population"].bfill()

    # Drop rows still missing GDP — can't compute intensity metrics
    before = len(df)
    df = df.dropna(subset=["gdp_usd"])
    after  = len(df)
    if before != after:
        logger.warning(f"Dropped {before - after} economic rows with no GDP data")

    # Negative values make no sense
    df["gdp_usd"]    = df["gdp_usd"].clip(lower=0)
    df["population"] = df["population"].clip(lower=1)  # avoid divide-by-zero

    logger.info(f"Economic cleaned: {len(df)} rows")
    return df.reset_index(drop=True)


# =============================================================================
# Step 3 — Calculate CO2 Equivalent (CO2e)
# =============================================================================

def calculate_co2e(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert all greenhouse gases into CO2-equivalent using IPCC AR6 GWP weights.

    Formula:
        CO2e = CO2 + (CH4 × GWP_CH4) + (N2O × GWP_N2O)
             = CO2 + (CH4 × 28)      + (N2O × 265)

    Why this matters:
        CH4 traps 28x more heat than CO2 over 100 years.
        N2O traps 265x more heat than CO2 over 100 years.
        Without this conversion, agriculture looks harmless but it's not.
    """
    df["co2e_mt"] = (
        df["co2_mt"] +
        (df["ch4_mt"] * GWP_CH4) +
        (df["n2o_mt"] * GWP_N2O)
    ).round(4)

    logger.info(f"CO2e calculated for {len(df)} rows using GWP CH4={GWP_CH4}, N2O={GWP_N2O}")
    return df


# =============================================================================
# Step 4 & 5 — Merge + calculate intensity metrics
# =============================================================================

def merge_and_calculate_intensity(
    emissions_df: pd.DataFrame,
    economic_df:  pd.DataFrame,
) -> pd.DataFrame:
    """
    Join emissions with economic data on (country_iso3, year).
    Then compute two intensity metrics:

    CO2 per GDP:
        How much CO2 is produced per $1000 of economic output.
        Low = efficient economy. High = carbon-heavy growth.
        Unit: kg CO2 per $1000 GDP

    CO2 per Capita:
        How much CO2 each person is responsible for on average.
        Normalizes for country size — China has huge total but
        lower per-capita than the USA.
        Unit: tonnes CO2 per person
    """
    logger.info("Merging emissions with economic data...")

    # Aggregate emissions to country + year level for intensity calc
    # (sum across all sectors)
    country_totals = (
        emissions_df
        .groupby(["country_iso3", "year"], as_index=False)
        .agg(
            co2_mt_total  = ("co2_mt",  "sum"),
            co2e_mt_total = ("co2e_mt", "sum"),
        )
    )

    merged = pd.merge(
        country_totals,
        economic_df[["country_iso3", "year", "gdp_usd", "population"]],
        on=["country_iso3", "year"],
        how="left",
    )

    # CO2 per GDP — kg CO2 per $1000 GDP
    # Formula: (co2_mt × 1,000,000 tonnes) / (gdp_usd / 1000)
    merged["co2_per_gdp"] = (
        (merged["co2_mt_total"] * 1_000_000) /
        (merged["gdp_usd"] / 1_000)
    ).round(6)

    # CO2 per capita — tonnes CO2 per person
    # Formula: (co2_mt × 1,000,000) / population
    merged["co2_per_capita"] = (
        (merged["co2_mt_total"] * 1_000_000) /
        merged["population"]
    ).round(4)

    # Replace infinities (division by zero) with NaN
    merged.replace([np.inf, -np.inf], np.nan, inplace=True)

    logger.info(f"Intensity metrics calculated for {len(merged)} country-year rows")
    return merged


# =============================================================================
# Step 6 — Year-over-Year delta %
# =============================================================================

def calculate_yoy_delta(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the % change in total CO2 emissions vs the previous year
    for each country.

    Positive = emissions grew (bad)
    Negative = emissions fell (good)

    Example: India 2021 = +7.3% means emissions grew 7.3% vs 2020.

    This is more meaningful than absolute values because it shows
    whether a country is improving or getting worse over time.
    """
    df = df.sort_values(["country_iso3", "year"])

    df["co2_yoy_delta_pct"] = (
        df.groupby("country_iso3")["co2_mt_total"]
        .pct_change() * 100
    ).round(2)

    logger.info("YoY delta % calculated")
    return df


# =============================================================================
# Step 7 — Carbon Efficiency Score (0–100)
# =============================================================================

def calculate_efficiency_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite score ranking countries by carbon efficiency.
    Score of 100 = most efficient. Score of 0 = least efficient.

    Built from 3 normalized components:
        40% — CO2 per GDP     (economic efficiency)
        40% — CO2 per capita  (individual footprint)
        20% — YoY delta       (trajectory — improving or worsening)

    Each component is min-max normalized to 0-1 across all countries,
    then inverted (lower emissions = higher score), then weighted.

    Why this matters in an interview:
        A country like India has high TOTAL emissions but actually has
        lower CO2 per capita than the USA. A composite score captures
        this nuance. Single metrics mislead.
    """
    df = df.copy()

    def normalize_inverted(series: pd.Series) -> pd.Series:
        """Min-max normalize then invert so lower emission = higher score."""
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            return pd.Series(0.5, index=series.index)
        normalized = (series - min_val) / (max_val - min_val)
        return 1 - normalized  # invert: low emissions → high score

    # Normalize each component
    score_gdp     = normalize_inverted(df["co2_per_gdp"].fillna(df["co2_per_gdp"].median()))
    score_capita  = normalize_inverted(df["co2_per_capita"].fillna(df["co2_per_capita"].median()))

    # For YoY: negative delta (falling emissions) should score high
    yoy_filled    = df["co2_yoy_delta_pct"].fillna(0)
    score_yoy     = normalize_inverted(yoy_filled)

    # Weighted composite
    df["efficiency_score"] = (
        (score_gdp    * 0.40) +
        (score_capita * 0.40) +
        (score_yoy    * 0.20)
    ) * 100

    df["efficiency_score"] = df["efficiency_score"].round(2)

    logger.info(
        f"Efficiency scores: "
        f"min={df['efficiency_score'].min():.1f}, "
        f"max={df['efficiency_score'].max():.1f}, "
        f"mean={df['efficiency_score'].mean():.1f}"
    )
    return df


# =============================================================================
# Step 8 — Data quality scoring
# =============================================================================

def assign_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign a quality score (1–5) to each emissions record.

    5 = Verified measured data
    4 = Estimated with high confidence
    3 = Modeled
    2 = Proxy/inferred
    1 = Unknown / poor quality

    This is what separates a production pipeline from a notebook.
    Downstream users (analysts, dashboards) can filter by quality.
    """
    def score_row(row):
        source = str(row.get("data_source", "unknown")).lower()
        base_score = QUALITY_SOURCE_SCORES.get(source, 3)

        # Penalize if estimated flag is set
        if row.get("is_estimated", False):
            base_score = max(1, base_score - 1)

        # Penalize very old data
        if row.get("year", 2022) < 2018:
            base_score = max(1, base_score - 1)

        return base_score

    df["data_quality"] = df.apply(score_row, axis=1)
    logger.info(f"Data quality scores assigned. Distribution:\n{df['data_quality'].value_counts().to_string()}")
    return df


# =============================================================================
# Step 9 — Save processed data
# =============================================================================

def save_processed(emissions_df: pd.DataFrame, economic_df: pd.DataFrame):
    """Save clean DataFrames to CSV in processed/ folder."""
    emissions_df.to_csv(PROCESSED_EMISSIONS, index=False)
    economic_df.to_csv(PROCESSED_ECONOMIC,  index=False)
    logger.info(f"Saved → {PROCESSED_EMISSIONS} ({len(emissions_df)} rows)")
    logger.info(f"Saved → {PROCESSED_ECONOMIC}  ({len(economic_df)} rows)")


# =============================================================================
# Orchestrator — called by pipeline.py
# =============================================================================

def run_transform(
    emissions_records: list[dict] = None,
    economic_records:  list[dict] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main transform entry point.

    Args:
        emissions_records: raw list from extract.py (optional)
                           If None, loads from raw JSON files on disk.
        economic_records:  raw list from extract.py (optional)

    Returns:
        (emissions_df, economic_df) — clean, enriched DataFrames
        ready to be inserted into PostgreSQL by load.py
    """

    # ── Load ──────────────────────────────────────────────────────────────────
    if emissions_records is not None:
        emissions_df = pd.DataFrame(emissions_records)
    else:
        emissions_df = load_raw_emissions()

    if economic_records is not None:
        economic_df = pd.DataFrame(economic_records)
    else:
        economic_df = load_raw_economic()

    # ── Clean ─────────────────────────────────────────────────────────────────
    emissions_df = clean_emissions(emissions_df)
    economic_df  = clean_economic(economic_df)

    # ── Enrich emissions ──────────────────────────────────────────────────────
    emissions_df = calculate_co2e(emissions_df)
    emissions_df = assign_data_quality(emissions_df)

    # ── Build economic + intensity table ──────────────────────────────────────
    economic_enriched = merge_and_calculate_intensity(emissions_df, economic_df)
    economic_enriched = calculate_yoy_delta(economic_enriched)
    economic_enriched = calculate_efficiency_score(economic_enriched)

    # ── Save ──────────────────────────────────────────────────────────────────
    save_processed(emissions_df, economic_enriched)

    return emissions_df, economic_enriched


# =============================================================================
# Run standalone
# =============================================================================

if __name__ == "__main__":
    emissions_df, economic_df = run_transform()

    print("\n=== EMISSIONS (first 5 rows) ===")
    print(emissions_df[["country_iso3", "sector", "year", "co2_mt", "co2e_mt", "data_quality"]].head())

    print("\n=== ECONOMIC + KPIs (first 5 rows) ===")
    print(economic_df[[
        "country_iso3", "year",
        "co2_mt_total", "co2_per_gdp", "co2_per_capita",
        "co2_yoy_delta_pct", "efficiency_score"
    ]].head())

    print("\n=== EFFICIENCY SCORE RANKING ===")
    latest = economic_df[economic_df["year"] == economic_df["year"].max()]
    ranking = latest[["country_iso3", "efficiency_score", "co2_per_capita", "co2_per_gdp"]]\
        .sort_values("efficiency_score", ascending=False)
    print(ranking.to_string(index=False))