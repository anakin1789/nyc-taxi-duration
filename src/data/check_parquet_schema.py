from pathlib import Path
from collections import defaultdict
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("TaxiSchemaCheck")
    .getOrCreate()
)

files = sorted(Path("data/bronze").rglob("yellow_tripdata_*.parquet"))

print(f"\nTotal Parquet files: {len(files)}")

schema_groups = defaultdict(list)

for file in files:
    df = spark.read.parquet(str(file.resolve()))

    schema = tuple(
        (field.name, field.dataType.simpleString())
        for field in df.schema.fields
    )

    schema_groups[schema].append(file.name)
    print(f"Checked: {file.name}")

print(f"\nDifferent schemas found: {len(schema_groups)}")

for i, (schema, names) in enumerate(schema_groups.items(), 1):
    print(f"\n--- Schema {i} ({len(names)} files) ---")
    print("Months:", ", ".join(n[16:23] for n in names))
    for column, dtype in schema:
        print(f"  {column}: {dtype}")

spark.stop()