
import geopandas as gpd
from pathlib import Path

# Read the official NYC taxi-zone shapefile
shapefile_path = (
    "data/reference/taxi_zones/taxi_zones/taxi_zones.shp"
)

zones = gpd.read_file(shapefile_path)

# Inspect the coordinate reference system
print("Original CRS:", zones.crs)
print("Number of zones:", len(zones))

# Compute centroids in the original projected CRS
# Then convert coordinates to latitude/longitude
centroids = zones.geometry.centroid.to_crs(epsg=4326)

# Create a reference table
zones["latitude"] = centroids.y
zones["longitude"] = centroids.x

zone_centers = zones[
    ["LocationID", "latitude", "longitude"]
].copy()

# Save as CSV for our Spark pipeline
output_path = Path(
    "data/reference/taxi_zone_centroids.csv"
)

zone_centers.to_csv(output_path, index=False)

print("\n=== TAXI ZONE CENTROIDS ===")
print(zone_centers.head(10))

print("\nSaved to:", output_path)
