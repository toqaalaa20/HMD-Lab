"""Read-only access to the local travel data."""

import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

from .domain import Cost, Leg

DATA = Path(__file__).parent / "data"
LABELS = {"recorded", "historical", "estimate", "placeholder"}


def read(folder: Path, name: str) -> list[dict]:
    with open(folder / name, newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def cost(row: dict, column: str) -> Cost:
    label = row["label"]
    if label not in LABELS:
        raise ValueError(f"unknown price label {label!r} in {row}")
    if label in ("recorded", "historical") and not (row["checked_on"] and row["source"]):
        raise ValueError(f"a {label} price needs a source and a date: {row}")
    return Cost(float(row[column]), label, row["source"], row["checked_on"])


class Store:
    def __init__(self, folder: Path = DATA) -> None:
        self.connections: dict[tuple, list[dict]] = defaultdict(list)
        timetable = read(folder, "connections.csv")
        for row in timetable:
            self.connections[row["from"], row["to"], int(row["weekday"])].append(row)
        self.timetable_sampled = date.fromisoformat(timetable[0]["sampled_from"])
        self.fares = {(r["origin"], r["destination"]): cost(r, "one_way_eur") for r in read(folder, "fares.csv")}
        self.stays = {(r["city"], r["room_type"]): cost(r, "price_per_night_eur") for r in read(folder, "stays.csv")}
        daily = read(folder, "daily_costs.csv")
        self.food = {r["city"]: cost(r, "food_per_day_eur") for r in daily}
        self.activity_cost = {r["city"]: cost(r, "activities_per_day_eur") for r in daily}
        self.attractions: dict[str, list[dict]] = defaultdict(list)
        for row in read(folder, "attractions.csv"):
            self.attractions[row["city"]].append({**row, "free": row["free"] == "1"})

    def legs(self, start: str, end: str, day: date) -> list[Leg]:
        """Typical direct buses for that weekday, earliest first."""
        found = [
            Leg(start, end, day, r["departs"], r["arrives"], int(r["minutes"]), r["from_stop"], r["to_stop"])
            for r in self.connections[start, end, day.weekday()]
        ]
        return sorted(found, key=lambda leg: (leg.departs, leg.minutes))
