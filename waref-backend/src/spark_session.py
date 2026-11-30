"""SparkSession builder (single shared session)."""
from __future__ import annotations

import os
import sys
from typing import Any

from pyspark.sql import SparkSession

_SPARK: SparkSession | None = None
_JAVA_OPTS = (
    "--add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED "
    "--add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED "
    "-Dio.netty.tryReflectionSetAccessible=true"
)


def get_spark(cfg: dict[str, Any] | None = None, app_name: str = "WAREF") -> SparkSession:
    global _SPARK
    if _SPARK is not None:
        return _SPARK
    scfg = (cfg or {}).get("spark", {})
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    _SPARK = (
        SparkSession.builder.appName(app_name)
        .master(scfg.get("master", "local[*]"))
        .config("spark.driver.memory", scfg.get("driver_memory", "4g"))
        .config("spark.sql.shuffle.partitions", str(scfg.get("shuffle_partitions", 8)))
        .config("spark.sql.session.timeZone", scfg.get("timezone", "UTC"))
        .config("spark.sql.files.maxPartitionBytes", str(64 * 1024 * 1024))
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", str(scfg.get("arrow", False)).lower())
        # needed for Arrow (pandas <-> Spark) on Java 17/21
        .config("spark.driver.extraJavaOptions", _JAVA_OPTS)
        .config("spark.executor.extraJavaOptions", _JAVA_OPTS)
        .getOrCreate()
    )
    _SPARK.sparkContext.setLogLevel("ERROR")
    return _SPARK


def stop_spark() -> None:
    global _SPARK
    if _SPARK is not None:
        _SPARK.stop()
        _SPARK = None


# --------------------------------------------------------------------------------------
# Timezone-safe pandas <-> Spark conversion.
# Without Arrow, PySpark converts TimestampType using the *OS* timezone of the Python
# process (e.g. IST on an Indian laptop), which would silently shift every hour.
# We therefore move timestamps across the boundary as ISO strings and let Spark parse
# them in its session timezone (UTC).
# --------------------------------------------------------------------------------------
def to_pandas(sdf):
    """Spark DataFrame -> pandas, timestamp columns as naive pandas datetimes (wall clock as stored)."""
    import pandas as pd
    from pyspark.sql import functions as F
    from pyspark.sql.types import TimestampType

    ts_cols = [f.name for f in sdf.schema.fields if isinstance(f.dataType, TimestampType)]
    for c in ts_cols:
        sdf = sdf.withColumn(c, F.date_format(c, "yyyy-MM-dd HH:mm:ss"))
    pdf = sdf.toPandas()
    for c in ts_cols:
        pdf[c] = pd.to_datetime(pdf[c])
    return pdf


def from_pandas(spark, pdf):
    """pandas -> Spark DataFrame, datetime columns parsed as UTC-session timestamps."""
    import pandas as pd
    from pyspark.sql import functions as F

    pdf = pdf.copy()
    ts_cols = [c for c in pdf.columns if pd.api.types.is_datetime64_any_dtype(pdf[c])]
    for c in ts_cols:
        pdf[c] = pdf[c].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    sdf = spark.createDataFrame(pdf)
    for c in ts_cols:
        sdf = sdf.withColumn(c, F.to_timestamp(c))
    return sdf
