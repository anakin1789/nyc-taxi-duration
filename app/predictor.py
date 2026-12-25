"""Turn a trip request into model features and a predicted duration.

Uses only the small files in app/artifacts/: no Spark and no trip data.
Route history is frozen at 1 January 2026, exactly as in the evaluation.
"""
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ARTIFACTS = Path(__file__).parent / "artifacts"
FIRST_YEAR, LAST_YEAR = 2022, 2030
TESTED = (datetime(2026, 1, 1), datetime(2026, 10, 1))
FEATURES = [
    "pickup_hour_precise", "is_rush_hour", "hour_sin_precise",
    "hour_cos_precise", "is_cross_borough", "is_airport_pickup",
    "is_airport_dropoff", "estimated_distance_km",
    "distance_reference_missing", "is_same_zone", "distance_rush_hour_km",
    "rolling_historical_distance_km", "rolling_distance_available",
    "rolling_historical_duration", "rolling_duration_available",
    "manhattan_distance_km", "effective_distance_km", "daily_traffic_index",
    "day_type_traffic_index", "weekly_traffic_index",
    "distance_traffic_interaction", "traffic_history_available",
    "hourly_historical_duration", "hourly_duration_available",
    "pickup_day_of_week", "PULocationID", "DOLocationID", "pickup_borough",
    "dropoff_borough", "seasonal_traffic_ratio", "seasonal_adjusted_duration",
]


def season_day(when):
    """Row of the seasonal table: the same calendar day in 2026.

    The city's yearly rhythm is assumed to repeat in other years.
    """
    day = min(when.day, 28) if when.month == 2 else when.day
    return datetime(2026, when.month, day).timetuple().tm_yday - 1


def period(when):
    """How far a date is from what the model was trained and tested on."""
    if TESTED[0] <= when < TESTED[1]:
        return "tested"
    if when.year == 2025:
        return "training"
    return "later" if when >= TESTED[1] else "earlier"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


class FeatureBuilder:
    def __init__(self, meta, tables):
        self.zones = {int(k): v for k, v in meta["zones"].items()}
        self.codes = {
            name: {label: i for i, label in enumerate(labels)}
            for name, labels in meta["labels"].items()
        }
        self.tables = tables

    def code(self, name, value):
        # Categories unseen in training share one extra code.
        codes = self.codes[name]
        return codes.get(str(value), len(codes))

    def row(self, pickup, dropoff, when):
        if not FIRST_YEAR <= when.year <= LAST_YEAR:
            raise ValueError(
                f"Choose a date from {FIRST_YEAR} to {LAST_YEAR}."
            )
        if pickup not in self.zones or dropoff not in self.zones:
            raise ValueError("Unknown taxi zone.")
        start, end, table = self.zones[pickup], self.zones[dropoff], self.tables

        hour = when.hour + when.minute / 60 + when.second / 3600
        weekday = when.isoweekday() % 7 + 1  # Spark: Sunday = 1
        weekend = weekday in (1, 7)
        rush = not weekend and (7 <= when.hour <= 9 or 16 <= when.hour <= 19)

        located = start["lat"] is not None and end["lat"] is not None
        distance = haversine_km(
            start["lat"], start["lon"], end["lat"], end["lon"]
        ) if located else 0.0

        past_km = table["distance"][pickup, dropoff]
        past_4h = table["duration_4h"][pickup, dropoff, when.hour // 4]
        past_1h = table["duration_1h"][
            pickup, dropoff, when.hour, int(weekend)
        ]
        traffic = table["traffic"][
            weekday, (when.hour * 60 + when.minute) // 15
        ]
        has_traffic = not np.isnan(traffic[2])
        traffic = np.where(np.isnan(traffic), 1.0, traffic)
        ratio = np.float32(
            table["seasonal"][season_day(when), when.hour // 4]
        )

        fallback = 0.0 if np.isnan(past_4h) else float(past_4h)
        usual = fallback if np.isnan(past_1h) else float(past_1h)
        angle = 2 * math.pi * hour / 24
        values = {
            "pickup_hour_precise": hour,
            "is_rush_hour": rush,
            "hour_sin_precise": math.sin(angle),
            "hour_cos_precise": math.cos(angle),
            "is_cross_borough": start["borough"] != end["borough"],
            "is_airport_pickup": "airport" in start["name"].lower(),
            "is_airport_dropoff": "airport" in end["name"].lower(),
            "estimated_distance_km": distance,
            "distance_reference_missing": not located,
            "is_same_zone": pickup == dropoff and located,
            "distance_rush_hour_km": distance * rush,
            "rolling_historical_distance_km":
                distance if np.isnan(past_km) else past_km,
            "rolling_distance_available": not np.isnan(past_km),
            "rolling_historical_duration": fallback,
            "rolling_duration_available": not np.isnan(past_4h),
            "manhattan_distance_km": table["manhattan"][pickup, dropoff],
            "effective_distance_km": table["effective"][pickup, dropoff],
            "daily_traffic_index": traffic[0],
            "day_type_traffic_index": traffic[1],
            "weekly_traffic_index": traffic[2],
            "distance_traffic_interaction": distance * traffic[2],
            "traffic_history_available": has_traffic,
            "hourly_historical_duration": usual,
            "hourly_duration_available": not np.isnan(past_1h),
            "pickup_day_of_week": self.code("pickup_day_of_week", weekday),
            "PULocationID": self.code("PULocationID", pickup),
            "DOLocationID": self.code("DOLocationID", dropoff),
            "pickup_borough": self.code("pickup_borough", start["borough"]),
            "dropoff_borough": self.code("dropoff_borough", end["borough"]),
            "seasonal_traffic_ratio": ratio,
            "seasonal_adjusted_duration": ratio * np.float32(usual),
        }
        return np.array([values[f] for f in FEATURES], dtype=np.float32)


class Predictor:
    def __init__(self, folder=ARTIFACTS):
        import lightgbm as lgb

        if not (folder / "meta.json").exists():
            raise RuntimeError(
                "app/artifacts is missing. Run: python app/build_bundle.py"
            )
        self.meta = json.loads(
            (folder / "meta.json").read_text(encoding="utf-8")
        )
        with np.load(folder / "tables.npz") as saved:
            tables = {k: saved[k] for k in saved.files}
        self.builder = FeatureBuilder(self.meta, tables)
        self.models = [
            lgb.Booster(model_file=str(folder / f"lightgbm_{m}.txt"))
            for m in ("l1", "l2")
        ]

    def seconds(self, rows):
        X = np.vstack(rows)
        predicted = np.mean([m.predict(X) for m in self.models], axis=0)
        return np.maximum(predicted, 60.0)

    def likely_range(self, seconds):
        """Where 8 in 10 comparable validation trips really ended up."""
        spread = self.meta["spread"]
        band = int(np.searchsorted(spread["edges"], seconds))
        return seconds * spread["low"][band], seconds * spread["high"][band]

    def predict(self, pickup, dropoff, when: datetime):
        rows = [self.builder.row(pickup, dropoff, when)] + [
            self.builder.row(
                pickup, dropoff, when.replace(hour=h, minute=0, second=0)
            ) for h in range(24)
        ]
        estimates = self.seconds(rows)
        estimate = float(estimates[0])
        low, high = self.likely_range(estimate)
        f = dict(zip(FEATURES, map(float, rows[0])))
        known = f["hourly_duration_available"] == 1
        broader = f["rolling_duration_available"] == 1
        return {
            "seconds": round(estimate),
            "low_seconds": round(low),
            "high_seconds": round(high),
            "usual_seconds":
                round(f["hourly_historical_duration"])
                if known or broader else None,
            "usual_basis":
                "hour" if known else "four_hours" if broader else None,
            "distance_km": round(f["rolling_historical_distance_km"], 1),
            "distance_is_driven": f["rolling_distance_available"] == 1,
            "season_percent":
                round(100 * (f["seasonal_traffic_ratio"] - 1), 1),
            "by_hour": [round(float(s)) for s in estimates[1:]],
            "period": period(when),
        }

    def leave_by(self, pickup, dropoff, arrive: datetime, step=5):
        """Latest departure that would be on time for 9 in 10 similar trips."""
        times = [
            arrive - timedelta(minutes=step * k) for k in range(1, 73)
        ]
        estimates = self.seconds(
            [self.builder.row(pickup, dropoff, t) for t in times]
        )
        for when, estimate in zip(times, estimates):
            high = self.likely_range(float(estimate))[1]
            if when + timedelta(seconds=high) <= arrive:
                trip = self.predict(pickup, dropoff, when)
                trip["leave_at"] = when.isoformat()
                trip["margin_seconds"] = round(
                    (arrive - when).total_seconds() - trip["seconds"]
                )
                return trip
        raise ValueError("This trip is too long to plan.")
