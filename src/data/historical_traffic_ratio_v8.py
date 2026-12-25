"""Build the seasonal traffic ratio (V8) reference table.

Place in src/data/ and run from the project root:

    python .\\src\\data\\historical_traffic_ratio_v8.py

For each trip of year Y:   actual duration / usual duration
where "usual" is the median of that route, hour and day type over year Y.
The city-wide average of this ratio, by day and four-hour block, shows how
slow the city was. A trip on date D then receives the average level over
21 days centred on D - 364 days, using the PREVIOUS calendar year only:

    2025 trips use 2024 history,  2026 trips use 2025 history.
"""
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

OUTPUT = "data/reference/historical_traffic_ratio_v8"
HOURLY = "data/reference/historical_duration_hourly_v6"
SOURCES = {
    2024: "data/warmup/silver/trips_2024",
    2025: "data/silver/trips_stage3_strict_v4",
}
BLOCKS = 6
HALF_WINDOW = 10
KEYS = ["PULocationID", "DOLocationID", "pickup_hour", "day_type"]


def yearly_levels(spark, root, year):
    """Sum of log(actual / usual) and trip count per day and block."""
    from pyspark.sql import functions as F

    first = date(year, 1, 1)
    size = (date(year + 1, 1, 1) - first).days
    totals = np.zeros((size, BLOCKS))
    counts = np.zeros((size, BLOCKS))
    t = F.col("tpep_pickup_datetime")

    # The reference labelled January Y+1 covers exactly the whole year Y.
    usual = (
        spark.read.parquet(str(root / HOURLY / f"target_month={year + 1}-01"))
        .filter("hourly_trip_count >= 30")
        .select(*KEYS, "hourly_historical_duration")
    )
    ratio = F.col("duration_seconds") / F.col("hourly_historical_duration")
    rows = (
        spark.read.parquet(str(root / SOURCES[year]))
        .filter(
            (t >= f"{year}-01-01") & (t < f"{year + 1}-01-01")
            & F.col("duration_seconds").between(60, 10800)
        )
        .withColumn("pickup_hour", F.hour(t))
        .withColumn(
            "day_type",
            F.when(F.dayofweek(t).isin(1, 7), "Weekend").otherwise("Weekday"),
        )
        .join(F.broadcast(usual), KEYS)
        .groupBy(
            F.datediff(t, F.lit(first.isoformat())).alias("day"),
            F.floor(F.col("pickup_hour") / 4).cast("int").alias("block"),
        )
        .agg(
            F.sum(F.log(
                F.greatest(F.lit(0.2), F.least(F.lit(5.0), ratio))
            )).alias("total"),
            F.count("*").alias("trips"),
        )
        .collect()
    )
    for row in rows:
        totals[row["day"], row["block"]] = row["total"]
        counts[row["day"], row["block"]] = row["trips"]
    return totals, counts


def ratio_rows(year, totals, counts):
    """Rows for every target date of year + 1."""
    source_first = date(year, 1, 1)
    last_index = len(totals) - 1
    rows = []
    target = date(year + 1, 1, 1)
    while target.year == year + 1:
        centre = (target - timedelta(days=364) - source_first).days
        low = min(max(centre - HALF_WINDOW, 0), last_index)
        high = min(max(centre + HALF_WINDOW, 0), last_index)
        for block in range(BLOCKS):
            trips = counts[low:high + 1, block].sum()
            if trips <= 0:
                raise ValueError(f"No history for {target}, block {block}.")
            rows.append((
                target.isoformat(), block,
                float(np.exp(totals[low:high + 1, block].sum() / trips)),
                int(trips),
                (source_first + timedelta(days=low)).isoformat(),
                (source_first + timedelta(days=high)).isoformat(),
            ))
        target += timedelta(days=1)
    return rows


def main():
    root = Path.cwd().resolve()
    output = root / OUTPUT
    building = output.with_name(output.name + "_building")
    if output.exists():
        raise SystemExit(f"Already exists: {output}")

    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Traffic-Ratio-V8")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.session.timeZone", "America/New_York")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        rows = []
        for year in SOURCES:
            print(f"Measuring {year} traffic levels...", flush=True)
            rows += ratio_rows(year, *yearly_levels(spark, root, year))

        table = spark.createDataFrame(rows, schema=(
            "target_date string, time_block int, "
            "seasonal_traffic_ratio double, history_trip_count long, "
            "history_start string, history_end string"
        ))
        table.coalesce(1).write.mode("overwrite").parquet(str(building))
        if spark.read.parquet(str(building)).count() != len(rows):
            raise ValueError("The written table is incomplete.")
    finally:
        spark.stop()

    (building / "_reference_manifest.json").write_text(json.dumps({
        "feature": "seasonal_traffic_ratio",
        "keys": ["target_date", "time_block"],
        "block_hours": 4, "window_days": 2 * HALF_WINDOW + 1,
        "offset_days": 364, "sources": SOURCES, "usual_duration": HOURLY,
        "history_policy": "previous calendar year only",
        "timezone": "America/New_York",
    }, indent=2), encoding="utf-8")
    os.replace(building, output)

    print("\nAVERAGE SEASONAL RATIO (1.00 = usual, higher = slower)")
    print("month      2025 trips  2026 trips")
    for month in range(1, 13):
        values = [
            np.mean([r[2] for r in rows if r[0][:7] == f"{y}-{month:02d}"])
            for y in (2025, 2026)
        ]
        print(f"{month:02d}         {values[0]:10.3f}  {values[1]:10.3f}")
    print("Saved:", output)


if __name__ == "__main__":
    main()
