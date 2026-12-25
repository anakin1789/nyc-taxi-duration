
from pathlib import Path
from urllib.request import urlretrieve

BASE_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data"
)

OUTPUT = Path("data/warmup/bronze/2024")

OUTPUT.mkdir(parents=True, exist_ok=True)


def valid_parquet(path):

    if not path.exists() or path.stat().st_size < 8:
        return False

    with path.open("rb") as file:
        start = file.read(4)
        file.seek(-4, 2)
        end = file.read(4)

    return start == b"PAR1" and end == b"PAR1"


for month in range(1, 13):

    filename = f"yellow_tripdata_2024-{month:02d}.parquet"

    url = f"{BASE_URL}/{filename}"

    destination = OUTPUT / filename

    temporary = OUTPUT / f"{filename}.part"

    if valid_parquet(destination):
        print(f"[SKIPPED] {filename}")
        continue

    print(f"[DOWNLOADING] {filename}", flush=True)

    try:

        urlretrieve(url, temporary)

        if not valid_parquet(temporary):
            raise ValueError("Invalid Parquet file")

        temporary.replace(destination)

        size_mb = destination.stat().st_size / 1024**2

        print(f"[SUCCESS] {filename}: {size_mb:.2f} MB")

    except Exception as error:

        temporary.unlink(missing_ok=True)

        print(f"[ERROR] {filename}: {error}")


files = [
    path for path in OUTPUT.glob("*.parquet")
    if valid_parquet(path)
]

print("\n=== DOWNLOAD SUMMARY ===")

print("Valid files:", len(files))

print(
    "Total size (GB):",
    round(
        sum(f.stat().st_size for f in files) / 1024**3,
        3
    )
)

assert len(files) == 12, "Some monthly files are missing."

print("2024 dataset download completed.")
