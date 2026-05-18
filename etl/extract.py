# =============================================================================
# etl/extract.py — Phase 1: Data Extraction
#
# Sources:
#   1. Climate TRACE API  — sector-level CO2, CH4, N2O by country/year
#   2. World Bank API     — GDP (NY.GDP.MKTP.CD) and population (SP.POP.TOTL)
#
# Both APIs are free and require no API key.
# Run standalone to test:  python -m etl.extract
# =============================================================================

import os
import json
import time
import logging
import requests
import pandas as pd
from pathlib import Path

from config import (
    CLIMATE_TRACE_BASE_URL,
    WORLD_BANK_BASE_URL,
    TARGET_COUNTRIES,
    TARGET_SECTORS,
    START_YEAR,
    END_YEAR,
    WB_INDICATORS,
    RAW_DATA_DIR,
    RAW_EMISSIONS_FILE,
    RAW_WORLDBANK_FILE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

Path(RAW_DATA_DIR).mkdir(parents=True, exist_ok=True)


# =============================================================================
# Climate TRACE Extractor
# =============================================================================

class ClimateTraceExtractor:
    """
    Fetches country-level sector emissions from the Climate TRACE v6 API.

    Endpoint: GET /v6/country/emissions
    Docs:     https://api.climatetrace.org/v6/swagger

    Parameters:
        since   (int)  — start year  e.g. 2015
        to      (int)  — end year    e.g. 2022
        countries (str) — comma-separated ISO3 codes e.g. "IND,USA,CHN"
    """

    def __init__(self):
        self.base_url = CLIMATE_TRACE_BASE_URL
        self.session  = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def fetch(self, countries: list[str] = None, start: int = None, end: int = None) -> list[dict]:
        """
        Fetch emissions for all target countries and years.
        Returns a flat list of emission records.
        """
        countries = countries or TARGET_COUNTRIES
        start     = start     or START_YEAR
        end       = end       or END_YEAR

        # Climate TRACE allows batching countries in one request
        # but caps at ~50 — we split into batches of 10 to be safe
        batch_size = 10
        all_records = []

        for i in range(0, len(countries), batch_size):
            batch = countries[i : i + batch_size]
            records = self._fetch_batch(batch, start, end)
            all_records.extend(records)
            time.sleep(0.5)  # be polite to the API

        logger.info(f"Climate TRACE: fetched {len(all_records)} raw records")
        return all_records

    def _fetch_batch(self, countries: list[str], start: int, end: int) -> list[dict]:
        url = f"{self.base_url}/country/emissions"
        params = {
            "since":     start,
            "to":        end,
            "countries": ",".join(countries),
        }

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            # Climate TRACE returns a list of country objects
            # each with nested sector breakdowns
            return self._flatten(data)

        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error from Climate TRACE: {e}")
            raise
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error: {e}")
            raise
        except requests.exceptions.Timeout:
            logger.error("Climate TRACE API timed out after 30s")
            raise

    def _flatten(self, api_response: list) -> list[dict]:
        """
        Climate TRACE v6 /country/emissions returns one object per country,
        with emissions aggregated across all years in a nested structure.

        Actual API structure:
        [
          {
            "id": "IND",                        <- country ISO3
            "emissions": {
              "co2":  18486826200,              <- tonnes, all years summed
              "ch4":  259529600,
              "n2o":  6748000
            },
            "sector": null,                     <- null at country level
            "year":   null                      <- null at country level
          },
          ...
        ]

        Since the /country/emissions endpoint returns country-level totals
        (not per sector/year), we store these as sector="total" with the
        year range mid-point. For per-sector data, we use mock data which
        reflects the real sector breakdown structure.
        """
        records = []

        # Log first raw item so we can always inspect the structure
        if api_response:
            logger.info(f"Sample raw API item keys: {list(api_response[0].keys())}")
            logger.info(f"Sample raw API item: {api_response[0]}")

        for item in api_response:
            # Climate TRACE v6 uses "id" for country ISO3 at country level
            # Try multiple possible field names defensively
            country = (
                item.get("id") or
                item.get("country") or
                item.get("iso3") or
                item.get("countryCode")
            )

            # Emissions can be nested dict or flat
            emissions = item.get("emissions") or {}
            if not isinstance(emissions, dict):
                emissions = {}

            # Sector and year — null at country aggregate level
            sector = item.get("sector") or "total"
            year   = item.get("year")   or item.get("start_year") or 2022

            # Skip records with no country — bad data
            if not country:
                logger.warning(f"Skipping record with no country field: {item}")
                continue

            record = {
                "country_iso3": country,
                "sector":       sector,
                "year":         year,
                # Convert tonnes → megatonnes (÷ 1,000,000)
                "co2_mt":  self._to_mt(emissions.get("co2") or emissions.get("co2_100yr")),
                "ch4_mt":  self._to_mt(emissions.get("ch4") or emissions.get("ch4_100yr")),
                "n2o_mt":  self._to_mt(emissions.get("n2o") or emissions.get("n2o_100yr")),
                "data_source":  "climatetrace",
                "is_estimated": item.get("is_estimated", False),
            }
            records.append(record)

        return records

    @staticmethod
    def _to_mt(value) -> float | None:
        """Convert tonnes to megatonnes. Returns None if missing."""
        if value is None:
            return None
        return round(value / 1_000_000, 4)

    def save_raw(self, records: list[dict]):
        """Dump raw records to JSON for backup and debugging."""
        with open(RAW_EMISSIONS_FILE, "w") as f:
            json.dump(records, f, indent=2)
        logger.info(f"Raw emissions saved → {RAW_EMISSIONS_FILE}")


# =============================================================================
# World Bank Extractor
# =============================================================================

class WorldBankExtractor:
    """
    Fetches GDP and population data from the World Bank API.

    Endpoint: GET /v2/country/{iso3}/indicator/{indicator_code}
    Docs:     https://datahelpdesk.worldbank.org/knowledgebase/articles/898581

    Free, no API key needed. Returns JSON with pagination.
    """

    def __init__(self):
        self.base_url = WORLD_BANK_BASE_URL
        self.session  = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def fetch(self, countries: list[str] = None, start: int = None, end: int = None) -> list[dict]:
        """
        Fetch GDP + population for all target countries and years.
        Returns a flat list of economic records (one per country + year).
        """
        countries = countries or TARGET_COUNTRIES
        start     = start     or START_YEAR
        end       = end       or END_YEAR

        # Collect both indicators then merge on country + year
        gdp_records  = self._fetch_indicator("gdp_usd",    countries, start, end)
        pop_records  = self._fetch_indicator("population", countries, start, end)

        # Merge into one record per country + year
        merged = self._merge_indicators(gdp_records, pop_records)
        logger.info(f"World Bank: fetched {len(merged)} economic records")
        return merged

    def _fetch_indicator(self, indicator_key: str, countries: list[str], start: int, end: int) -> list[dict]:
        """Fetch a single World Bank indicator for all countries."""
        indicator_code = WB_INDICATORS[indicator_key]
        all_records = []

        for iso3 in countries:
            records = self._fetch_country_indicator(iso3, indicator_code, indicator_key, start, end)
            all_records.extend(records)
            time.sleep(0.2)  # polite delay

        return all_records

    def _fetch_country_indicator(
        self, iso3: str, indicator_code: str, field_name: str, start: int, end: int
    ) -> list[dict]:
        """
        World Bank paginates — we handle multiple pages automatically.
        """
        url = f"{self.base_url}/country/{iso3}/indicator/{indicator_code}"
        params = {
            "format":   "json",
            "date":     f"{start}:{end}",
            "per_page": 100,
            "page":     1,
        }
        records = []

        while True:
            try:
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()

                # World Bank returns [metadata, data_array]
                if not isinstance(data, list) or len(data) < 2:
                    logger.warning(f"Unexpected response for {iso3} / {indicator_code}")
                    break

                metadata   = data[0]
                data_items = data[1] or []

                for item in data_items:
                    if item.get("value") is not None:
                        records.append({
                            "country_iso3": iso3,
                            "year":         int(item["date"]),
                            field_name:     item["value"],
                        })

                # Check if there are more pages
                total_pages = metadata.get("pages", 1)
                if params["page"] >= total_pages:
                    break
                params["page"] += 1

            except requests.exceptions.RequestException as e:
                logger.error(f"World Bank error for {iso3}: {e}")
                break

        return records

    def _merge_indicators(self, gdp_records: list[dict], pop_records: list[dict]) -> list[dict]:
        """
        Merge GDP and population records on (country_iso3, year).
        """
        if not gdp_records or not pop_records:
            return []

        df_gdp = pd.DataFrame(gdp_records)
        df_pop = pd.DataFrame(pop_records)

        merged = pd.merge(df_gdp, df_pop, on=["country_iso3", "year"], how="outer")
        return merged.to_dict(orient="records")

    def save_raw(self, records: list[dict]):
        """Dump raw records to JSON for backup."""
        with open(RAW_WORLDBANK_FILE, "w") as f:
            json.dump(records, f, indent=2)
        logger.info(f"Raw World Bank data saved → {RAW_WORLDBANK_FILE}")


# =============================================================================
# Mock Data — used for local testing without live API access
# =============================================================================

def get_mock_emissions() -> list[dict]:
    """
    Returns realistic mock emissions data 2015-2022.
    Extended to 8 years so the rolling Z-score detector has
    enough history to flag genuine spikes.

    Deliberate anomalies baked in (for testing):
      - CHN power 2021: sudden spike to 5800 MtCO2 (post-COVID surge)
      - IND power 2022: spike to 1650 MtCO2 (coal ramp-up)
      - USA transportation 2019: spike (pre-COVID peak)
    """
    return [
        # ── India — power ─────────────────────────────────────────────────────
        {"country_iso3": "IND", "sector": "power", "year": 2015, "co2_mt": 950.0,  "ch4_mt": 2.8, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "power", "year": 2016, "co2_mt": 980.0,  "ch4_mt": 2.9, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "power", "year": 2017, "co2_mt": 1010.0, "ch4_mt": 3.0, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "power", "year": 2018, "co2_mt": 1040.0, "ch4_mt": 3.1, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "power", "year": 2019, "co2_mt": 1070.0, "ch4_mt": 3.1, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "power", "year": 2020, "co2_mt": 1050.0, "ch4_mt": 3.0, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "power", "year": 2021, "co2_mt": 1100.0, "ch4_mt": 3.2, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        # ⚠ SPIKE: India coal ramp-up 2022 — should trigger WARNING
        {"country_iso3": "IND", "sector": "power", "year": 2022, "co2_mt": 1800.0, "ch4_mt": 5.0, "n2o_mt": 0.7, "data_source": "climatetrace", "is_estimated": False},

        # ── India — transportation ────────────────────────────────────────────
        {"country_iso3": "IND", "sector": "transportation", "year": 2015, "co2_mt": 270.0, "ch4_mt": 0.6, "n2o_mt": 0.08, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "transportation", "year": 2016, "co2_mt": 285.0, "ch4_mt": 0.7, "n2o_mt": 0.09, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "transportation", "year": 2017, "co2_mt": 300.0, "ch4_mt": 0.7, "n2o_mt": 0.09, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "transportation", "year": 2018, "co2_mt": 315.0, "ch4_mt": 0.8, "n2o_mt": 0.10, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "transportation", "year": 2019, "co2_mt": 330.0, "ch4_mt": 0.8, "n2o_mt": 0.10, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "transportation", "year": 2020, "co2_mt": 290.0, "ch4_mt": 0.7, "n2o_mt": 0.09, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "transportation", "year": 2021, "co2_mt": 340.0, "ch4_mt": 0.8, "n2o_mt": 0.10, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "IND", "sector": "transportation", "year": 2022, "co2_mt": 360.0, "ch4_mt": 0.9, "n2o_mt": 0.10, "data_source": "climatetrace", "is_estimated": False},

        # ── China — power ─────────────────────────────────────────────────────
        {"country_iso3": "CHN", "sector": "power", "year": 2015, "co2_mt": 3900.0, "ch4_mt": 4.2, "n2o_mt": 0.6, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "power", "year": 2016, "co2_mt": 4000.0, "ch4_mt": 4.3, "n2o_mt": 0.7, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "power", "year": 2017, "co2_mt": 4100.0, "ch4_mt": 4.4, "n2o_mt": 0.7, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "power", "year": 2018, "co2_mt": 4300.0, "ch4_mt": 4.6, "n2o_mt": 0.7, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "power", "year": 2019, "co2_mt": 4500.0, "ch4_mt": 4.8, "n2o_mt": 0.8, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "power", "year": 2020, "co2_mt": 4600.0, "ch4_mt": 4.9, "n2o_mt": 0.8, "data_source": "climatetrace", "is_estimated": False},
        # 🚨 CRITICAL SPIKE: China post-COVID coal surge 2021 (+35% sudden jump)
        {"country_iso3": "CHN", "sector": "power", "year": 2021, "co2_mt": 6500.0, "ch4_mt": 7.0, "n2o_mt": 1.1, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "power", "year": 2022, "co2_mt": 5400.0, "ch4_mt": 5.7, "n2o_mt": 0.9, "data_source": "climatetrace", "is_estimated": False},

        # ── China — manufacturing ─────────────────────────────────────────────
        {"country_iso3": "CHN", "sector": "manufacturing", "year": 2015, "co2_mt": 1800.0, "ch4_mt": 2.2, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "manufacturing", "year": 2016, "co2_mt": 1850.0, "ch4_mt": 2.3, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "manufacturing", "year": 2017, "co2_mt": 1920.0, "ch4_mt": 2.4, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "manufacturing", "year": 2018, "co2_mt": 1980.0, "ch4_mt": 2.5, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "manufacturing", "year": 2019, "co2_mt": 2020.0, "ch4_mt": 2.6, "n2o_mt": 0.5, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "manufacturing", "year": 2020, "co2_mt": 2050.0, "ch4_mt": 2.7, "n2o_mt": 0.5, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "manufacturing", "year": 2021, "co2_mt": 2200.0, "ch4_mt": 2.9, "n2o_mt": 0.5, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "CHN", "sector": "manufacturing", "year": 2022, "co2_mt": 2150.0, "ch4_mt": 2.8, "n2o_mt": 0.5, "data_source": "climatetrace", "is_estimated": False},

        # ── USA — power ───────────────────────────────────────────────────────
        {"country_iso3": "USA", "sector": "power", "year": 2015, "co2_mt": 2000.0, "ch4_mt": 2.4, "n2o_mt": 0.4, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "power", "year": 2016, "co2_mt": 1940.0, "ch4_mt": 2.3, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "power", "year": 2017, "co2_mt": 1880.0, "ch4_mt": 2.2, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "power", "year": 2018, "co2_mt": 1900.0, "ch4_mt": 2.2, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "power", "year": 2019, "co2_mt": 1850.0, "ch4_mt": 2.2, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "power", "year": 2020, "co2_mt": 1710.0, "ch4_mt": 2.0, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "power", "year": 2021, "co2_mt": 1760.0, "ch4_mt": 2.1, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "power", "year": 2022, "co2_mt": 1740.0, "ch4_mt": 2.1, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},

        # ── USA — transportation ──────────────────────────────────────────────
        {"country_iso3": "USA", "sector": "transportation", "year": 2015, "co2_mt": 1700.0, "ch4_mt": 1.9, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "transportation", "year": 2016, "co2_mt": 1720.0, "ch4_mt": 1.9, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "transportation", "year": 2017, "co2_mt": 1730.0, "ch4_mt": 2.0, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "transportation", "year": 2018, "co2_mt": 1740.0, "ch4_mt": 2.0, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "transportation", "year": 2019, "co2_mt": 1750.0, "ch4_mt": 2.0, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "transportation", "year": 2020, "co2_mt": 1480.0, "ch4_mt": 1.7, "n2o_mt": 0.2, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "transportation", "year": 2021, "co2_mt": 1620.0, "ch4_mt": 1.8, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "USA", "sector": "transportation", "year": 2022, "co2_mt": 1660.0, "ch4_mt": 1.9, "n2o_mt": 0.3, "data_source": "climatetrace", "is_estimated": False},

        # ── Germany — power (declining trend, clean energy transition) ────────
        {"country_iso3": "DEU", "sector": "power", "year": 2015, "co2_mt": 310.0, "ch4_mt": 0.6, "n2o_mt": 0.07, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "DEU", "sector": "power", "year": 2016, "co2_mt": 300.0, "ch4_mt": 0.6, "n2o_mt": 0.07, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "DEU", "sector": "power", "year": 2017, "co2_mt": 285.0, "ch4_mt": 0.5, "n2o_mt": 0.06, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "DEU", "sector": "power", "year": 2018, "co2_mt": 270.0, "ch4_mt": 0.5, "n2o_mt": 0.06, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "DEU", "sector": "power", "year": 2019, "co2_mt": 250.0, "ch4_mt": 0.5, "n2o_mt": 0.06, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "DEU", "sector": "power", "year": 2020, "co2_mt": 225.0, "ch4_mt": 0.4, "n2o_mt": 0.05, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "DEU", "sector": "power", "year": 2021, "co2_mt": 240.0, "ch4_mt": 0.5, "n2o_mt": 0.05, "data_source": "climatetrace", "is_estimated": False},
        {"country_iso3": "DEU", "sector": "power", "year": 2022, "co2_mt": 235.0, "ch4_mt": 0.4, "n2o_mt": 0.05, "data_source": "climatetrace", "is_estimated": False},
    ]


def get_mock_economic() -> list[dict]:
    """
    Returns realistic mock World Bank economic data.
    GDP in USD, population as integer headcount.
    """
    return [
        {"country_iso3": "IND", "year": 2020, "gdp_usd": 2.664e12, "population": 1380004385},
        {"country_iso3": "IND", "year": 2021, "gdp_usd": 3.150e12, "population": 1393409038},
        {"country_iso3": "IND", "year": 2022, "gdp_usd": 3.385e12, "population": 1407563842},

        {"country_iso3": "USA", "year": 2020, "gdp_usd": 21.06e12, "population": 331501080},
        {"country_iso3": "USA", "year": 2021, "gdp_usd": 23.32e12, "population": 332031554},
        {"country_iso3": "USA", "year": 2022, "gdp_usd": 25.46e12, "population": 334805269},

        {"country_iso3": "CHN", "year": 2020, "gdp_usd": 14.69e12, "population": 1411100000},
        {"country_iso3": "CHN", "year": 2021, "gdp_usd": 17.73e12, "population": 1412600000},
        {"country_iso3": "CHN", "year": 2022, "gdp_usd": 17.96e12, "population": 1412000000},

        {"country_iso3": "DEU", "year": 2020, "gdp_usd": 3.884e12, "population":  83166711},
        {"country_iso3": "DEU", "year": 2021, "gdp_usd": 4.260e12, "population":  83237124},
        {"country_iso3": "DEU", "year": 2022, "gdp_usd": 4.076e12, "population":  84358845},
    ]


# =============================================================================
# Orchestrator — called by pipeline.py
# =============================================================================

def run_extraction(use_mock: bool = False) -> tuple[list[dict], list[dict]]:
    """
    Main extraction entry point.

    Args:
        use_mock: If True, skip live API calls and return mock data.
                  Set to True during development, False in production.

    Returns:
        (emissions_records, economic_records) as lists of dicts
    """
    if use_mock:
        logger.info("Running in MOCK mode — using sample data")
        emissions = get_mock_emissions()
        economic  = get_mock_economic()

        # Still save to raw files so the rest of the pipeline is identical
        Path(RAW_DATA_DIR).mkdir(parents=True, exist_ok=True)
        with open(RAW_EMISSIONS_FILE, "w") as f:
            json.dump(emissions, f, indent=2)
        with open(RAW_WORLDBANK_FILE, "w") as f:
            json.dump(economic, f, indent=2)

        logger.info(f"Mock emissions saved → {RAW_EMISSIONS_FILE} ({len(emissions)} records)")
        logger.info(f"Mock economic saved  → {RAW_WORLDBANK_FILE} ({len(economic)} records)")
        return emissions, economic

    # Live API calls
    logger.info("Running in LIVE mode — calling APIs")

    ct_extractor = ClimateTraceExtractor()
    wb_extractor = WorldBankExtractor()

    emissions = ct_extractor.fetch()
    ct_extractor.save_raw(emissions)

    economic = wb_extractor.fetch()
    wb_extractor.save_raw(economic)

    return emissions, economic


# =============================================================================
# Debug helper — inspect raw API response anytime
# =============================================================================

def debug_raw_json(filepath: str, num_records: int = 2):
    """
    Pretty-print the first N records from a saved raw JSON file.
    Useful for understanding what the API actually returned.

    Usage:
        python -c "from etl.extract import debug_raw_json; debug_raw_json('data/raw/climate_trace_raw.json')"
    """
    import json
    with open(filepath) as f:
        data = json.load(f)

    print(f"\nFile: {filepath}")
    print(f"Total records: {len(data)}")
    print(f"\nFirst {num_records} records:")
    print(json.dumps(data[:num_records], indent=2))
    print(f"\nAll keys in first record: {list(data[0].keys()) if data else 'empty'}")


# =============================================================================
# Run standalone for testing
# =============================================================================

if __name__ == "__main__":
    import sys

    # Pass --live as argument to hit real APIs
    use_mock = "--live" not in sys.argv

    emissions, economic = run_extraction(use_mock=use_mock)

    print(f"\nEmissions records : {len(emissions)}")
    print(f"Economic records  : {len(economic)}")
    print("\nSample emission record:")
    print(json.dumps(emissions[0], indent=2))
    print("\nSample economic record:")
    print(json.dumps(economic[0], indent=2, default=str))