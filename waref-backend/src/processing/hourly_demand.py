"""Preprocessing: session-hour energy -> complete hourly demand series per region (PySpark).

Key step for a sane R^2: build a *complete* hourly calendar per region and left-join, so hours
with no charging are 0 kWh instead of missing (missing hours silently shift every lag feature).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

log = logging.getLogger(__name__)


def build_hourly(spark: SparkSession, session_hour: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    group_to_region = {v["site_group"]: k for k, v in cfg["regions"].items()}
    mapping = F.create_map(*[x for kv in group_to_region.items() for x in (F.lit(kv[0]), F.lit(kv[1]))])
    sh = session_hour.withColumn("region", mapping[F.col("site_group")])

    demand = sh.groupBy("region", "hour_utc").agg(
        F.sum("kwh").alias("kwh"),
        F.countDistinct("session_id").alias("active_sessions"),
        F.countDistinct(F.when(F.col("was_charging") == 1, F.col("session_id"))).alias("charging_sessions"),
    )

    # complete calendar per region (UTC hours)
    bounds = demand.groupBy("region").agg(F.min("hour_utc").alias("t0"), F.max("hour_utc").alias("t1"))
    cal = bounds.select(
        "region",
        F.explode(F.sequence("t0", "t1", F.expr("INTERVAL 1 HOUR"))).alias("hour_utc"),
    )
    hourly = (
        cal.join(demand, ["region", "hour_utc"], "left")
        .fillna({"kwh": 0.0, "active_sessions": 0, "charging_sessions": 0})
        .withColumn("hour_local", F.from_utc_timestamp("hour_utc", cfg["local_tz"]))
    )
    return hourly


def per_site_hourly(session_hour: DataFrame) -> DataFrame:
    return session_hour.groupBy("site_group", "site", "hour_utc").agg(F.sum("kwh").alias("kwh"))


def run(spark: SparkSession, session_hour: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    out = Path(cfg["paths"]["processed"])
    hourly = build_hourly(spark, session_hour, cfg)
    hourly.write.mode("overwrite").partitionBy("region").parquet(str(out / "hourly_demand.parquet"))
    per_site_hourly(session_hour).write.mode("overwrite").parquet(str(out / "hourly_demand_by_site.parquet"))
    log.info("Wrote hourly demand tables to %s", out)
    return spark.read.parquet(str(out / "hourly_demand.parquet"))
