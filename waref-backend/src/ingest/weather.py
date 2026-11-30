"""Regional Data Integration Module (part 2): hourly weather from the Open-Meteo Historical API.

Free, no API key. Data is requested in GMT so it joins on the UTC hour grid without DST issues.
Results are cached as Parquet per region; re-runs never re-download.
If the API is unreachable, `load_weather` returns None and the weather feature sets are skipped
(the pipeline logs this and marks them as unavailable in metrics.json). No values are ever imputed
or fabricated.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import requests

log = logging.getLogger(__name__)


def _cache_path(cfg: dict[str, Any], region: str) -> Path:
    return Path(cfg["paths"]["weather_cache"]) / f"{region}.parquet"


def fetch_region(cfg: dict[str, Any], region: str, timeout: int = 60) -> pd.DataFrame:
    rc = cfg["regions"][region]
    wc = cfg["weather"]
    params = {
        "latitude": rc["lat"],
        "longitude": rc["lon"],
        "start_date": wc["start_date"],
        "end_date": wc["end_date"],
        "hourly": ",".join(wc["hourly_vars"]),
        "timezone": "GMT",
    }
    resp = requests.get(wc["url"], params=params, timeout=timeout)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["hour_utc"] = pd.to_datetime(df.pop("time"), utc=True).dt.tz_localize(None)
    df = df.rename(
        columns={
            "temperature_2m": "temp_c",
            "relative_humidity_2m": "humidity",
            "precipitation": "precip_mm",
            "cloud_cover": "cloud_cover",
            "wind_speed_10m": "wind_kmh",
            "shortwave_radiation": "solar_wm2",
        }
    )
    df.insert(0, "region", region)
    return df


def load_weather(cfg: dict[str, Any], regions: list[str] | None = None) -> pd.DataFrame | None:
    """Return weather for all regions (cached), or None if any region is unavailable."""
    if not cfg["weather"].get("enabled", True):
        log.info("Weather disabled in config")
        return None
    regions = regions or list(cfg["regions"])
    frames = []
    for r in regions:
        cp = _cache_path(cfg, r)
        if cp.exists():
            frames.append(pd.read_parquet(cp))
            continue
        try:
            log.info("Downloading Open-Meteo weather for %s ...", r)
            df = fetch_region(cfg, r)
            cp.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cp, index=False)
            frames.append(df)
        except Exception as exc:  # network blocked, rate limit, ...
            log.warning("Weather unavailable for %s (%s). Weather feature sets will be skipped.", r, exc)
            return None
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    from src.config import load_config, setup_logging

    setup_logging()
    w = load_weather(load_config())
    print("weather rows:", None if w is None else len(w))
