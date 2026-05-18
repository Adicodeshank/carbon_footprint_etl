# =============================================================================
# etl/anomaly.py — Phase 3: Carbon Culprit Alert Detection
#
# What this file does:
#   - Reads the clean emissions DataFrame from transform.py
#   - Calculates a rolling Z-score per country per sector
#   - Flags rows where emissions spike beyond normal bounds
#   - Classifies each spike as WARNING or CRITICAL
#   - Returns an alerts DataFrame ready to load into the alerts table
#
# Z-score tells us: "how many standard deviations above the rolling
# average is this data point?" Anything above 2.0 is unusual.
# Anything above 3.0 is a serious red flag.
#
# Run standalone:  python -m etl.anomaly
# =============================================================================

import logging
import numpy as np
import pandas as pd
from pathlib import Path

from config import (
    ANOMALY_ROLLING_WINDOW,
    ANOMALY_WARNING_ZSCORE,
    ANOMALY_CRITICAL_ZSCORE,
    ANOMALY_MIN_PERIODS,
    PROCESSED_EMISSIONS,
    PROCESSED_DATA_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROCESSED_ALERTS = f"{PROCESSED_DATA_DIR}/alerts.csv"
Path(PROCESSED_DATA_DIR).mkdir(parents=True, exist_ok=True)


# =============================================================================
# Core anomaly detection
# =============================================================================

def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run anomaly detection using an expanding historical baseline.

    For each (country, sector) group:
        1. Sort by year
        2. For each year, compute mean/std from ALL PRIOR years only
           (not including the current year — this is the key fix)
        3. Z-score = (current value - historical mean) / historical std
        4. Flag if Z-score exceeds threshold

    Why expanding historical baseline instead of rolling window?
        A rolling window that includes the spike inflates its own std,
        which absorbs the spike and reduces the Z-score artificially.
        Using only prior years as baseline means a sudden jump is always
        measured against the stable history before it — giving clean signals.

    Args:
        df: clean emissions DataFrame from transform.py

    Returns:
        DataFrame with Z-score columns and alert classifications.
        Only WARNING and CRITICAL rows are returned.
    """
    logger.info(f"Running anomaly detection on {len(df)} emission rows...")

    results = []
    groups  = df.groupby(["country_iso3", "sector"])
    logger.info(f"Analyzing {len(groups)} country-sector groups...")

    for (country, sector), group in groups:
        group = group.sort_values("year").reset_index(drop=True)

        if len(group) < ANOMALY_MIN_PERIODS:
            logger.debug(f"Skipping {country}/{sector} — only {len(group)} data points")
            continue

        rows = []
        for i in range(len(group)):
            current_val = group.loc[i, "co2_mt"]

            # Use all years BEFORE the current year as the baseline
            history = group.loc[:i-1, "co2_mt"] if i > 0 else pd.Series(dtype=float)

            if len(history) < ANOMALY_MIN_PERIODS:
                # Not enough history yet — skip this year
                continue

            hist_mean = history.mean()
            hist_std  = history.std()

            # Guard: flat baseline (zero std) means no variation to measure
            if hist_std == 0 or pd.isna(hist_std):
                z = 0.0
            else:
                z = (current_val - hist_mean) / hist_std

            alert_level = _classify_alert(z)

            if alert_level in ("WARNING", "CRITICAL"):
                row = group.loc[i].copy()
                row["rolling_mean"] = round(hist_mean, 4)
                row["rolling_std"]  = round(hist_std, 4)
                row["z_score"]      = round(z, 4)
                row["alert_level"]  = alert_level
                rows.append(row)

        if rows:
            logger.info(f"  {country} / {sector}: {len(rows)} alert(s) detected")
            results.extend(rows)

    if not results:
        logger.info("No anomalies detected — all emissions within normal bounds")
        return pd.DataFrame()

    alerts_df = pd.DataFrame(results)
    alerts_df["alert_message"] = alerts_df.apply(_build_message, axis=1)

    logger.info(
        f"Anomaly detection complete: "
        f"{len(alerts_df)} total alerts "
        f"({len(alerts_df[alerts_df['alert_level']=='CRITICAL'])} CRITICAL, "
        f"{len(alerts_df[alerts_df['alert_level']=='WARNING'])} WARNING)"
    )

    return alerts_df[[
        "country_iso3", "sector", "year",
        "co2_mt", "rolling_mean", "rolling_std", "z_score",
        "alert_level", "alert_message",
    ]]


def _classify_alert(z_score: float) -> str:
    """
    Classify a Z-score into an alert level.

    CRITICAL : Z ≥ 3.0 — extreme spike, 3 std devs above rolling avg
               Probability of this being random: ~0.3%
               Real example: China coal surge post-COVID lockdown lift

    WARNING  : Z ≥ 2.0 — significant spike, 2 std devs above rolling avg
               Probability of this being random: ~5%
               Real example: EU gas usage spike during 2022 energy crisis

    NORMAL   : Z < 2.0 — within expected variation
    """
    if pd.isna(z_score):
        return "NORMAL"
    if abs(z_score) >= ANOMALY_CRITICAL_ZSCORE:
        return "CRITICAL"
    if abs(z_score) >= ANOMALY_WARNING_ZSCORE:
        return "WARNING"
    return "NORMAL"


def _build_message(row: pd.Series) -> str:
    """
    Build a human-readable alert message for the Streamlit dashboard.

    Example output:
    "CRITICAL: CHN power emissions spiked to 5100.0 MtCO2
     (3.2σ above 5-year average of 4200.0 Mt)"
    """
    direction = "spiked" if row["z_score"] > 0 else "dropped"
    return (
        f"{row['alert_level']}: {row['country_iso3']} {row['sector']} "
        f"emissions {direction} to {row['co2_mt']:.1f} MtCO₂ "
        f"({abs(row['z_score']):.1f}σ above {ANOMALY_ROLLING_WINDOW}-year "
        f"average of {row['rolling_mean']:.1f} Mt)"
    )


# =============================================================================
# Summary stats — for logging and dashboard header
# =============================================================================

def summarize_alerts(alerts_df: pd.DataFrame) -> dict:
    """
    Return a summary dict of alert statistics.
    Used by the Streamlit dashboard for KPI cards.
    """
    if alerts_df.empty:
        return {
            "total": 0,
            "critical": 0,
            "warning": 0,
            "top_culprit_country": None,
            "top_culprit_sector": None,
        }

    top = alerts_df.sort_values("z_score", ascending=False).iloc[0]

    return {
        "total":               len(alerts_df),
        "critical":            len(alerts_df[alerts_df["alert_level"] == "CRITICAL"]),
        "warning":             len(alerts_df[alerts_df["alert_level"] == "WARNING"]),
        "top_culprit_country": top["country_iso3"],
        "top_culprit_sector":  top["sector"],
        "top_culprit_zscore":  round(top["z_score"], 2),
    }


# =============================================================================
# Save alerts to processed/
# =============================================================================

def save_alerts(alerts_df: pd.DataFrame):
    """Save alerts DataFrame to CSV for inspection and DB load."""
    if alerts_df.empty:
        logger.info("No alerts to save")
        return
    alerts_df.to_csv(PROCESSED_ALERTS, index=False)
    logger.info(f"Alerts saved → {PROCESSED_ALERTS} ({len(alerts_df)} rows)")


# =============================================================================
# Orchestrator — called by pipeline.py
# =============================================================================

def run_anomaly_detection(emissions_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Main anomaly detection entry point.

    Args:
        emissions_df: clean DataFrame from transform.py (optional)
                      If None, loads from processed CSV on disk.

    Returns:
        alerts_df — DataFrame of all WARNING and CRITICAL alerts
    """
    if emissions_df is None:
        logger.info(f"Loading emissions from {PROCESSED_EMISSIONS}")
        emissions_df = pd.read_csv(PROCESSED_EMISSIONS)

    alerts_df = detect_anomalies(emissions_df)
    save_alerts(alerts_df)

    summary = summarize_alerts(alerts_df)
    logger.info(f"Alert summary: {summary}")

    return alerts_df


# =============================================================================
# Run standalone
# =============================================================================

if __name__ == "__main__":
    alerts_df = run_anomaly_detection()

    if alerts_df.empty:
        print("\nNo anomalies detected in current dataset.")
        print("Tip: The mock dataset needs more historical years to trigger alerts.")
        print("     Run with --live data or extend mock years in extract.py")
    else:
        print(f"\n=== CARBON CULPRIT ALERTS ({len(alerts_df)} total) ===\n")
        print(alerts_df[[
            "country_iso3", "sector", "year",
            "co2_mt", "z_score", "alert_level"
        ]].sort_values("z_score", ascending=False).to_string(index=False))

        print("\n=== SUMMARY ===")
        summary = summarize_alerts(alerts_df)
        for k, v in summary.items():
            print(f"  {k:25s}: {v}")