"""Create Gold v5 = Gold v4 + seasonal_traffic_ratio.

Place in src/data/ and run from the project root, after
historical_traffic_ratio_v8.py:

    python .\\src\\data\\join_traffic_ratio_v8.py

Gold v4 is never modified. The final folder appears only after the row count
and the new column have been verified.
"""
import os
import shutil
import sys
from pathlib import Path

GOLD_V4 = "data/gold/trips_features_v4"
GOLD_V5 = "data/gold/trips_features_v5"
RATIO = "data/reference/historical_traffic_ratio_v8"
FEATURE = "seasonal_traffic_ratio"


def main():
    root = Path.cwd().resolve()
    source, output = root / GOLD_V4, root / GOLD_V5
    building = output.with_name(output.name + "_building")
    if output.exists():
        raise SystemExit(f"Already exists: {output}")
    for path in (source, root / RATIO):
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")

    size = sum(f.stat().st_size for f in source.rglob("*") if f.is_file())
    free = shutil.disk_usage(output.parent).free
    print(f"Gold v4: {size / 2**30:.1f} GiB, free: {free / 2**30:.1f} GiB")
    if free < 1.3 * size + 2 * 2**30:
        raise SystemExit("Not enough free disk space for Gold v5.")

    from pyspark.sql import SparkSession, functions as F

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Gold-V5")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "America/New_York")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        gold = spark.read.parquet(str(source))
        if FEATURE in gold.columns:
            raise SystemExit(f"{FEATURE} is already in Gold v4.")
        t = F.col("tpep_pickup_datetime")
        ratio = spark.read.parquet(str(root / RATIO)).select(
            F.col("target_date").alias("_date"),
            F.col("time_block").alias("_block"),
            FEATURE,
        )
        if ratio.count() != ratio.select("_date", "_block").distinct().count():
            raise ValueError("Duplicate keys in the ratio table.")

        (
            gold.withColumn("_date", F.date_format(t, "yyyy-MM-dd"))
            .withColumn("_block", F.floor(F.hour(t) / 4).cast("int"))
            .join(F.broadcast(ratio), ["_date", "_block"], "left")
            .select(*gold.columns, FEATURE)
            .write.mode("overwrite").parquet(str(building))
        )

        expected = gold.count()
        check = spark.read.parquet(str(building)).agg(
            F.count("*").alias("rows"),
            F.count(FEATURE).alias("filled"),
            F.min(FEATURE).alias("low"),
            F.max(FEATURE).alias("high"),
        ).first()
        print(f"Gold v4 rows: {expected:,}")
        print(f"Gold v5 rows: {check['rows']:,}")
        print(f"Rows with a ratio: {check['filled']:,}")
        print(f"Ratio range: {check['low']:.3f} to {check['high']:.3f}")
        if not check["rows"] == check["filled"] == expected:
            raise ValueError("Row count changed or ratios are missing.")
    finally:
        spark.stop()

    os.replace(building, output)
    print("Saved:", output)


if __name__ == "__main__":
    main()
