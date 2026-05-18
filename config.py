# =============================================================================
# config.py — Global constants for the Carbon Footprint ETL Pipeline
# =============================================================================

# -----------------------------------------------------------------------------
# API Configuration
# -----------------------------------------------------------------------------
CLIMATE_TRACE_BASE_URL = "https://api.climatetrace.org/v6"
WORLD_BANK_BASE_URL    = "https://api.worldbank.org/v2"

# Years to fetch (inclusive)
START_YEAR = 2015
END_YEAR   = 2022

# Countries to track (ISO3 codes)
TARGET_COUNTRIES = [
    "IND", "USA", "CHN", "RUS", "DEU",
    "BRA", "ZAF", "GBR", "JPN", "AUS",
    "CAN", "FRA", "IDN", "MEX", "SAU",
]

# Sectors from Climate TRACE
TARGET_SECTORS = [
    "power",
    "transportation",
    "buildings",
    "manufacturing",
    "agriculture",
    "forestry-and-land-use",
    "waste",
    "fossil-fuel-operations",
]

# -----------------------------------------------------------------------------
# World Bank Indicator Codes
# -----------------------------------------------------------------------------
WB_INDICATORS = {
    "gdp_usd":    "NY.GDP.MKTP.CD",   # GDP in current USD
    "population": "SP.POP.TOTL",       # Total population
}

# -----------------------------------------------------------------------------
# GWP Weights (IPCC AR6, 100-year Global Warming Potential)
# Used to convert CH4 and N2O into CO2-equivalent tonnes
# -----------------------------------------------------------------------------
GWP_CH4 = 28    # 1 tonne CH4 = 28 tonnes CO2e
GWP_N2O = 265   # 1 tonne N2O = 265 tonnes CO2e

# -----------------------------------------------------------------------------
# Anomaly Detection Thresholds
# -----------------------------------------------------------------------------
ANOMALY_ROLLING_WINDOW = 5      # years of history for rolling mean/std
ANOMALY_WARNING_ZSCORE  = 2.0   # Z-score to trigger WARNING alert
ANOMALY_CRITICAL_ZSCORE = 3.0   # Z-score to trigger CRITICAL alert
ANOMALY_MIN_PERIODS     = 3     # minimum data points before flagging

# -----------------------------------------------------------------------------
# Data Quality Scoring Rules
# source type weights — higher = better quality
# -----------------------------------------------------------------------------
QUALITY_SOURCE_SCORES = {
    "measured":  5,
    "estimated": 4,
    "modeled":   3,
    "proxy":     2,
    "unknown":   1,
}

# -----------------------------------------------------------------------------
# File Paths
# -----------------------------------------------------------------------------
RAW_DATA_DIR       = "data/raw"
PROCESSED_DATA_DIR = "data/processed"

RAW_EMISSIONS_FILE  = f"{RAW_DATA_DIR}/climate_trace_raw.json"
RAW_WORLDBANK_FILE  = f"{RAW_DATA_DIR}/worldbank_raw.json"
PROCESSED_EMISSIONS = f"{PROCESSED_DATA_DIR}/emissions_clean.csv"
PROCESSED_ECONOMIC  = f"{PROCESSED_DATA_DIR}/economic_clean.csv"