"""Data Preprocessing & Feature Engineering Module (PySpark Window functions).

Target: y(t) = kWh delivered in hour t (one-hour-ahead forecast).
Every demand-derived feature uses only information up to the end of hour t-1.
Weather at hour t is allowed (it stands in for a weather *forecast*); the
`weather_lag1` group is the strict alternative used in the ablation.
"""
from __future__ import annotations

import logging
import math
from typing import Any

import holidays
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.spark_session import from_pandas

log = logging.getLogger(__name__)

LAGS12 = [f"lag_{k}" for k in range(1, 13)]
CALENDAR = [
    "hour", "hour_sin", "hour_cos", "dow", "dow_sin", "dow_cos",
    "is_weekend", "month_sin", "month_cos", "is_holiday",
]
EXTENDED = [
    "lag_24", "lag_48", "lag_168",
    "roll_mean_3", "roll_mean_6", "roll_mean_12", "roll_mean_24", "roll_std_24",
    "same_hour_7d_mean", "sess_lag_1", "sess_lag_24",
]
WEATHER_RAW = ["temp_c", "humidity", "precip_mm", "cloud_cover", "wind_kmh", "solar_wm2"]
WEATHER = WEATHER_RAW + ["is_rainy", "temp_lag_1"]
WEATHER_LAG1 = [f"{c}_lag1" for c in WEATHER_RAW]

GROUPS = {
    "lags12": LAGS12,
    "calendar": CALENDAR,
    "extended": EXTENDED,
    "weather": WEATHER,
    "weather_lag1": WEATHER_LAG1,
}
WEATHER_GROUPS = {"weather", "weather_lag1"}


def feature_columns(groups: list[str], include_covid_flag: bool = False) -> list[str]:
    cols: list[str] = []
    for g in groups:
        cols += [c for c in GROUPS[g] if c not in cols]
    if include_covid_flag:
        cols.append("is_covid_period")
    return cols


def _holiday_df(spark: SparkSession, years: range) -> DataFrame:
    hd = holidays.country_holidays("US", subdiv="CA", years=list(years))
    pdf = pd.DataFrame({"local_date": pd.to_datetime(list(hd.keys())), "is_holiday": 1})
    pdf["local_date"] = pdf["local_date"].dt.strftime("%Y-%m-%d")
    return spark.createDataFrame(pdf).withColumn("local_date", F.to_date("local_date"))


def build_features(
    spark: SparkSession,
    hourly: DataFrame,
    cfg: dict[str, Any],
    weather_pdf: pd.DataFrame | None = None,
) -> DataFrame:
    df = hourly.select("region", "hour_utc", "hour_local", "kwh", "active_sessions")
    w = Window.partitionBy("region").orderBy("hour_utc")

    # ---- calendar (local time) ----
    two_pi = 2 * math.pi
    df = (
        df.withColumn("hour", F.hour("hour_local"))
        .withColumn("dow", F.dayofweek("hour_local") - 1)  # 0=Sun
        .withColumn("month", F.month("hour_local"))
        .withColumn("local_date", F.to_date("hour_local"))
        .withColumn("hour_sin", F.sin(two_pi * F.col("hour") / 24))
        .withColumn("hour_cos", F.cos(two_pi * F.col("hour") / 24))
        .withColumn("dow_sin", F.sin(two_pi * F.col("dow") / 7))
        .withColumn("dow_cos", F.cos(two_pi * F.col("dow") / 7))
        .withColumn("month_sin", F.sin(two_pi * F.col("month") / 12))
        .withColumn("month_cos", F.cos(two_pi * F.col("month") / 12))
        .withColumn("is_weekend", F.col("dow").isin(0, 6).cast("int"))
    )
    df = df.join(F.broadcast(_holiday_df(spark, range(2017, 2022))), "local_date", "left").fillna(
        {"is_holiday": 0}
    )

    # ---- demand lags (strictly past) ----
    for k in sorted({*range(1, 13), 24, 48, 168}):
        df = df.withColumn(f"lag_{k}", F.lag("kwh", k).over(w))
    for k in (3, 6, 12, 24):
        df = df.withColumn(f"roll_mean_{k}", F.avg("kwh").over(w.rowsBetween(-k, -1)))
    df = df.withColumn("roll_std_24", F.stddev("kwh").over(w.rowsBetween(-24, -1)))
    same_hour = [F.lag("kwh", 24 * d).over(w) for d in range(1, 8)]
    df = df.withColumn("same_hour_7d_mean", sum(same_hour) / 7.0)
    df = df.withColumn("sess_lag_1", F.lag("active_sessions", 1).over(w))
    df = df.withColumn("sess_lag_24", F.lag("active_sessions", 24).over(w))

    covid = F.lit(cfg["experiments"]["covid_start"]).cast("timestamp")
    df = df.withColumn("is_covid_period", (F.col("hour_local") >= covid).cast("int"))

    # ---- weather ----
    if weather_pdf is not None:
        wdf = from_pandas(spark, weather_pdf)
        df = df.join(wdf, ["region", "hour_utc"], "left")
        for c in WEATHER_RAW:
            df = df.withColumn(f"{c}_lag1", F.lag(c, 1).over(w))
        df = df.withColumn("is_rainy", (F.col("precip_mm") > 0.1).cast("int"))
        df = df.withColumn("temp_lag_1", F.col("temp_c_lag1"))
    df = df.withColumnRenamed("kwh", "y")
    # drop the warm-up week (lag_168 / same_hour_7d_mean undefined)
    df = df.filter(F.col("lag_168").isNotNull())
    return df


def has_weather(df: DataFrame) -> bool:
    return "temp_c" in df.columns
