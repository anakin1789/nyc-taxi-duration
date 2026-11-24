
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd

# 1. Find the taxi-zone shapefile
files = list(Path("data").rglob("taxi_zones.shp"))

if not files:
    raise FileNotFoundError("taxi_zones.shp not found")

zones = gpd.read_file(files[0])

# 2. Project to a metric coordinate system
zones = zones.to_crs("EPSG:32618")

zones = zones[["LocationID", "geometry"]].copy()

assert zones["LocationID"].is_unique

# 3. Calculate projected centroids and zone areas
centroids = zones.geometry.centroid

x = centroids.x.to_numpy()
y = centroids.y.to_numpy()

area_km2 = zones.geometry.area.to_numpy() / 1_000_000

# Equivalent circular radius
radius = np.sqrt(area_km2 / np.pi)

ids = zones["LocationID"].astype(int).to_numpy()
n = len(ids)

# 4. Distances for all pickup/drop-off zone pairs
dx = (x[:, None] - x[None, :]) / 1000
dy = (y[:, None] - y[None, :]) / 1000

# Manhattan L1 distance (km)
manhattan = np.abs(dx) + np.abs(dy)

# Projected straight-line distance (km)
straight = np.sqrt(dx**2 + dy**2)

# 5. Effective distance including zone sizes
effective = np.sqrt(
    straight**2
    + (
        radius[:, None]**2
        + radius[None, :]**2
    ) / 2
)

# 6. Create zone-pair reference
result = pd.DataFrame({
    "PULocationID": np.repeat(ids, n),
    "DOLocationID": np.tile(ids, n),
    "manhattan_distance_km": manhattan.ravel(),
    "effective_distance_km": effective.ravel()
})

assert not result.duplicated(
    ["PULocationID", "DOLocationID"]
).any()

assert result[
    ["manhattan_distance_km", "effective_distance_km"]
].notna().all().all()

# 7. Save without modifying Gold
output = Path(
    "data/reference/zone_pair_distances_v4_2.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(output, index=False)

print("Total zone pairs:", len(result))

print("\n=== SAME-ZONE EXAMPLE ===")
print(
    result[
        (result["PULocationID"] == 236) &
        (result["DOLocationID"] == 236)
    ].to_string(index=False)
)

print("\nSaved:", output)
