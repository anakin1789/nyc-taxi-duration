
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path("reports/traffic_v5")

daily = pd.read_csv(
    folder / "daily_traffic.csv"
)

weekly = pd.read_csv(
    folder / "weekly_traffic.csv"
)

day_type = pd.read_csv(
    folder / "weekday_weekend_traffic.csv"
)

# Convert interval number into decimal hours
daily["hour"] = daily["time_interval"] / 4
weekly["hour"] = weekly["time_interval"] / 4
day_type["hour"] = day_type["time_interval"] / 4


# =====================================================
# 1. COMPLETE 24-HOUR TRAFFIC PROFILE
# =====================================================

plt.figure(figsize=(14, 6))

plt.plot(
    daily["hour"],
    daily["traffic_index"],
    color="royalblue",
    linewidth=2
)

peak = daily.loc[
    daily["traffic_index"].idxmax()
]

plt.scatter(
    peak["hour"],
    peak["traffic_index"],
    color="red",
    s=80,
    label="Maximum traffic index"
)

plt.xticks(range(0, 25))
plt.xlabel("Pickup hour")
plt.ylabel("Historical traffic index")
plt.title("NYC Traffic Intensity - 24 Hours")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    folder / "daily_traffic_profile.png",
    dpi=200
)

plt.show()


# =====================================================
# 2. WEEKDAY VS WEEKEND
# =====================================================

plt.figure(figsize=(14, 6))

for name, group in day_type.groupby("day_type"):

    group = group.sort_values("hour")

    plt.plot(
        group["hour"],
        group["traffic_index"],
        linewidth=2,
        label=name
    )

plt.xticks(range(0, 25))
plt.xlabel("Pickup hour")
plt.ylabel("Traffic index")
plt.title("Weekday vs Weekend Traffic")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    folder / "weekday_weekend_profile.png",
    dpi=200
)

plt.show()


# =====================================================
# 3. WEEKLY TRAFFIC HEATMAP
# =====================================================

matrix = weekly.pivot(
    index="day_of_week",
    columns="time_interval",
    values="traffic_index"
)

matrix = matrix.reindex(
    index=[2, 3, 4, 5, 6, 7, 1],
    columns=range(96)
)

plt.figure(figsize=(16, 6))

plt.imshow(
    matrix,
    aspect="auto",
    cmap="YlOrRd"
)

plt.yticks(
    range(7),
    [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]
)

plt.xticks(
    range(0, 96, 4),
    [f"{h:02d}:00" for h in range(24)],
    rotation=45
)

plt.colorbar(label="Traffic index")
plt.xlabel("Pickup time")
plt.title("Historical Weekly Traffic Intensity")
plt.tight_layout()

plt.savefig(
    folder / "weekly_traffic_heatmap.png",
    dpi=200
)

plt.show()


# =====================================================
# 4. DAILY PEAK AND MINIMUM
# =====================================================

print("\n=== TRAFFIC PEAKS FOR EACH DAY ===")

days = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday"
}

def format_time(interval):

    minutes = int(interval) * 15

    return f"{minutes // 60:02d}:{minutes % 60:02d}"


for day, group in weekly.groupby("day_of_week"):

    maximum = group.loc[
        group["traffic_index"].idxmax()
    ]

    minimum = group.loc[
        group["traffic_index"].idxmin()
    ]

    print(f"\n{days[day]}")

    print(
        "Highest traffic:",
        format_time(maximum["time_interval"]),
        round(maximum["traffic_index"], 4)
    )

    print(
        "Lowest traffic:",
        format_time(minimum["time_interval"]),
        round(minimum["traffic_index"], 4)
    )
