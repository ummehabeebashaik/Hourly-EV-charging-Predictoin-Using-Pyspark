"""Regional Data Integration Module (part 1): ACN-Data-Static time-series ingestion with PySpark.

Each *.csv.gz file is one charging session sampled every few seconds, with a cumulative
`Energy Delivered (kWh)` column. We reduce ~240M raw readings to one row per
(session, UTC hour) holding the max cumulative energy reached by the end of that hour.
Hourly energy is then the increase over the previous hour of the same session — this is
exact for a monotone cumulative counter and avoids a 240M-row window shuffle.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

log = logging.getLogger(__name__)

RAW_SCHEMA = StructType(
    [
        StructField("ts_raw", StringType()),
        StructField("current_a", DoubleType()),
        StructField("pilot_a", DoubleType()),
        StructField("voltage_v", DoubleType()),
        StructField("charging_state", StringType()),
        StructField("energy_kwh", DoubleType()),
        StructField("power_kw", DoubleType()),
    ]
)

# A single hour can never deliver more than this (19.2 kW L2 max).
MAX_STEP_KWH = 20.0
# Many sessions (most of JPL, ~40% of N_Wilson) have an EMPTY energy/voltage/power column and only
# `Charging Current (A)`. For those we integrate current over time at the ACN's nominal 208 V
# (Level-2 EVSEs). On sessions that have both, this matches the counter within a few percent
# (see artifacts/energy_calibration.json).
NOMINAL_VOLTAGE = 208.0
MAX_GAP_S = 60.0          # sampling is ~4 s; larger gaps are not integrated over
MIN_ENERGY_COVERAGE = 0.9  # session uses the counter only if >=90% of its rows carry an energy value
MAX_SESSION_KWH = 150.0


def read_raw(spark: SparkSession, paths: list[str]) -> DataFrame:
    df = (
        spark.read.schema(RAW_SCHEMA)
        .option("header", True)
        .csv(paths)
        .withColumn("path", F.input_file_name())
    )
    # .../time%20series%20data/<site_group>/<site>/<file>.csv.gz
    parts = F.split(F.regexp_replace("path", "%20", " "), "/")
    df = (
        df.withColumn("site_group", F.element_at(parts, -3))
        .withColumn("site", F.element_at(parts, -2))
        .withColumn("file", F.element_at(parts, -1))
        .withColumn("session_id", F.regexp_replace("file", r"\.csv\.gz$", ""))
        .withColumn(
            "station_id",
            F.regexp_extract("file", r"^(.*)-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d+\.csv\.gz$", 1),
        )
        .withColumn("ts", F.to_timestamp("ts_raw"))  # ISO with +00:00 offset -> instant (session tz = UTC)
        .drop("path", "ts_raw")
    )
    return df


def session_hour_max(raw: DataFrame) -> DataFrame:
    """Single pass over the raw readings -> one row per (session, UTC hour) with:
    max cumulative energy, number of readings with an energy value, and the pieces needed to
    integrate current over time (sum of current, first/last timestamp, count)."""
    clean = raw.filter(F.col("ts").isNotNull()).withColumn(
        "energy_kwh", F.when(~F.isnan("energy_kwh"), F.col("energy_kwh")))  # NaN -> null
    return (
        clean.withColumn("hour_utc", F.date_trunc("hour", "ts"))
        .groupBy("site_group", "site", "station_id", "session_id", "hour_utc")
        .agg(
            F.max("energy_kwh").alias("cum_kwh_end"),
            F.count("energy_kwh").alias("n_energy"),
            F.count(F.lit(1)).alias("n_readings"),
            F.sum(F.coalesce("current_a", F.lit(0.0))).alias("sum_current"),
            F.min("ts").alias("ts_min"),
            F.max("ts").alias("ts_max"),
            F.max(F.when(F.col("current_a") > 0.5, 1).otherwise(0)).alias("was_charging"),
        )
    )


def _integrated_kwh() -> F.Column:
    """kWh from current: sum(I) * mean sampling interval * V / 3.6e6 (interval capped at MAX_GAP_S)."""
    span = F.col("ts_max").cast("double") - F.col("ts_min").cast("double")
    dt = F.when(F.col("n_readings") > 1, span / (F.col("n_readings") - 1)).otherwise(F.lit(4.0))
    dt = F.least(dt, F.lit(MAX_GAP_S))
    return F.col("sum_current") * dt * F.lit(NOMINAL_VOLTAGE) / F.lit(3.6e6)


def hourly_from_cumulative(agg: DataFrame) -> DataFrame:
    """kWh per (session, hour): counter increase when the session has the energy column,
    otherwise current x 208 V integrated over time."""
    sess = agg.groupBy("session_id").agg(
        (F.sum("n_energy") / F.sum("n_readings")).alias("energy_coverage"))
    agg = agg.join(sess, "session_id")
    agg = agg.withColumn("kwh_integrated", _integrated_kwh())
    w = Window.partitionBy("session_id").orderBy("hour_utc")
    agg = agg.withColumn("cum_kwh_end", F.last("cum_kwh_end", ignorenulls=True).over(
        w.rowsBetween(Window.unboundedPreceding, 0)))
    agg = agg.withColumn("prev_cum", F.coalesce(F.lag("cum_kwh_end").over(w), F.lit(0.0)))
    agg = agg.withColumn("kwh_counter", F.col("cum_kwh_end") - F.col("prev_cum"))
    agg = agg.withColumn("energy_method", F.when(F.col("energy_coverage") >= MIN_ENERGY_COVERAGE,
                                                 F.lit("counter")).otherwise(F.lit("current_x_208V")))
    agg = agg.withColumn("kwh", F.when(F.col("energy_method") == "counter", F.col("kwh_counter"))
                         .otherwise(F.col("kwh_integrated")))
    # clip impossible values (counter resets / glitches)
    agg = agg.withColumn(
        "kwh",
        F.when((F.col("kwh") < 0) | F.col("kwh").isNull(), 0.0)
        .when(F.col("kwh") > MAX_STEP_KWH, 0.0)
        .otherwise(F.col("kwh")),
    )
    # drop sessions with absurd totals
    tot = agg.groupBy("session_id").agg(F.sum("kwh").alias("session_kwh"))
    bad = tot.filter(F.col("session_kwh") > MAX_SESSION_KWH).select("session_id")
    agg = agg.join(bad, "session_id", "left_anti")
    return agg.select("site_group", "site", "station_id", "session_id", "hour_utc", "kwh", "was_charging",
                      "energy_method", "kwh_counter", "kwh_integrated")


def session_hour_energy(raw: DataFrame) -> DataFrame:
    return hourly_from_cumulative(session_hour_max(raw))


def ingest(spark: SparkSession, cfg: dict[str, Any], force: bool = False) -> DataFrame:
    out = Path(cfg["paths"]["interim"]) / "session_hour.parquet"
    if out.exists() and not force:
        log.info("Using cached %s", out)
        return spark.read.parquet(str(out))
    groups = sorted({r["site_group"] for r in cfg["regions"].values()})
    log.info("Reading ACN time series from %s for %s ...", cfg["paths"]["acn_root"], groups)
    from src.ingest.repair import file_list

    raw = read_raw(spark, file_list(cfg, groups))
    # stage 1: one pass over ~240M raw readings -> (session, hour) maxima, materialised as Parquet
    tmp = Path(cfg["paths"]["interim"]) / "session_hour_max.parquet"
    session_hour_max(raw).coalesce(8).write.mode("overwrite").parquet(str(tmp))
    # stage 2: cheap window on the small table
    sh = hourly_from_cumulative(spark.read.parquet(str(tmp)))
    sh.repartition(8).write.mode("overwrite").parquet(str(out))
    log.info("Wrote %s", out)
    return spark.read.parquet(str(out))
