
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd

# 1. Locate the existing taxi-zone shapefile
files = list(Path("data").rglob("taxi_zones.shp"))

if not files:
    raise FileNotFoundError(
        "taxi_zones.shp not found under data/"
    )

shapefile = files[0]
print("Reading:", shapefile)

zones = gpd.read_file(shapefile)

if zones.crs is None:
    raise ValueError("Shapefile has no CRS")

if "LocationID" not in zones.columns:
    raise ValueError("Missing LocationID column")

# 2. Project coordinates into meters (UTM Zone 18N)
zones = zones.to_crs("EPSG:32618")

# 3. Calculate geometry features
results = []

for _, row in zones.iterrows():

    geometry = row.geometry

    if geometry is None or geometry.is_empty:
        continue

    centroid = geometry.centroid

    # Area of zone
    area_km2 = geometry.area / 1_000_000

    # Convex hull contains the extreme boundary points
    hull = geometry.convex_hull

    vertices = np.array(
        hull.exterior.coords
    )[:-1, :2]

    # Maximum centroid-to-boundary distance
    radius_km = np.max(
        np.sqrt(
            (vertices[:, 0] - centroid.x) ** 2 +
            (vertices[:, 1] - centroid.y) ** 2
        )
    ) / 1000

    # Maximum separation between boundary points
    differences = (
        vertices[:, None, :] -
        vertices[None, :, :]
    )

    diameter_km = np.max(
        np.linalg.norm(differences, axis=2)
    ) / 1000

    results.append({
        "LocationID": int(row["LocationID"]),
        "zone_area_km2": float(area_km2),
        "zone_radius_km": float(radius_km),
        "zone_diameter_km": float(diameter_km)
    })

# 4. Build a reference table
result = pd.DataFrame(results)

assert result["LocationID"].is_unique
assert (result[
    ["zone_area_km2", "zone_radius_km",
     "zone_diameter_km"]
] >= 0).all().all()

# 5. Save separately from existing reference files
output = "data/reference/taxi_zone_geometry_v4.csv"

result.to_csv(output, index=False)

print("\n=== ZONE GEOMETRY RESULTS ===")
print(result.head(10).to_string(index=False))
print("\nTotal zones:", len(result))
print("Saved:", output)
