"""Extract the direct FlixBus connections StudentTrip needs from the GTFS feed.

    python -m studenttrip.build_timetable path/to/flixbus-gtfs.zip

Writes data/connections.csv. The feed is published at
https://transport.data.gouv.fr/resources/11681 under the ODbL licence.
A connection is kept for a weekday if it runs in at least MIN_WEEKS of the
SAMPLE_WEEKS full weeks that start on the first Monday covered by the feed
(or on --from-date).
"""

import argparse
import csv
import io
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

DATA = Path(__file__).parent / "data"
SAMPLE_WEEKS = 4
MIN_WEEKS = 3
MAX_HOURS = 8

ORIGINS = ["Trento", "Verona", "Bologna", "Milan"]
# City-centre or main coach stops. Airport stops are left out on purpose.
STOPS = {
    "Bologna": ["Bologna (central bus station)"],
    "Florence": ["Florence (Villa Costanza)", "Florence (Guidoni Tram T2)", "Florence (Piazzale Montelungo)"],
    "Geneva": ["Geneva (central bus station)"],
    "Innsbruck": ["Innsbruck Südbahnstraße"],
    "Ljubljana": ["Ljubljana bus station"],
    "Lucerne": ["Luzern (Landenberg)"],
    "Lyon": ["Lyon (Gerland Bus Station)", "Lyon (Bellecour)"],
    "Milan": ["Milan (Lampugnano bus station)", "Milan (San Donato M3)", "Milan (Sesto S.G. 1° Maggio M1)"],
    "Munich": ["Munich central bus station", "Munich Fröttmaning"],
    "Nice": ["Nice (Vauban Bus Station)"],
    "Rome": ["Rome Tiburtina Bus station", "Rome Anagnina"],
    "Trento": ["Trento (Lungadige San Nicolò)"],
    "Venice": ["Venice (Tronchetto)", "Venice Mestre (Stazione FS)"],
    "Verona": ["Verona (Porta Nuova)"],
    "Zurich": ["Zurich Bus Station"],
}
DESTINATIONS = [city for city in STOPS if city != "Trento"]


CITY_OF_STOP = {name: city for city, names in STOPS.items() for name in names}


def rows(archive: zipfile.ZipFile, name: str):
    with archive.open(name) as raw:
        yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))


def minutes(gtfs_time: str) -> int:
    hours, mins, _ = gtfs_time.split(":")
    return int(hours) * 60 + int(mins)


def service_days(archive: zipfile.ZipFile, first: date) -> dict[str, set[date]]:
    """Dates on which each service runs. One extra day on each side, because UTC
    departures close to midnight fall on another local date."""
    window = [first + timedelta(days=n) for n in range(-1, 7 * SAMPLE_WEEKS + 1)]
    names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    active: dict[str, set[date]] = defaultdict(set)
    for row in rows(archive, "calendar.txt"):
        start = datetime.strptime(row["start_date"], "%Y%m%d").date()
        end = datetime.strptime(row["end_date"], "%Y%m%d").date()
        for day in window:
            if start <= day <= end and row[names[day.weekday()]] == "1":
                active[row["service_id"]].add(day)
    for row in rows(archive, "calendar_dates.txt"):
        day = datetime.strptime(row["date"], "%Y%m%d").date()
        if day in window:
            change = active[row["service_id"]]
            change.add(day) if row["exception_type"] == "1" else change.discard(day)
    return active


def build(feed: Path, first: date | None) -> list[dict]:
    with zipfile.ZipFile(feed) as archive:
        if first is None:
            start = next(rows(archive, "feed_info.txt"))["feed_start_date"]
            first = datetime.strptime(start, "%Y%m%d").date()
            first += timedelta(days=(7 - first.weekday()) % 7)
        agency_zone = ZoneInfo(next(rows(archive, "agency.txt"))["agency_timezone"])
        stops = {
            row["stop_id"]: (CITY_OF_STOP[row["stop_name"]], row["stop_name"], ZoneInfo(row["stop_timezone"]))
            for row in rows(archive, "stops.txt")
            if row["stop_name"] in CITY_OF_STOP
        }
        active = service_days(archive, first)
        trip_service = {row["trip_id"]: row["service_id"] for row in rows(archive, "trips.txt")}
        calls = defaultdict(list)
        for row in rows(archive, "stop_times.txt"):
            if row["stop_id"] in stops:
                calls[row["trip_id"]].append(row)

    window = {first + timedelta(days=n) for n in range(7 * SAMPLE_WEEKS)}
    seen: dict[tuple, set[date]] = defaultdict(set)
    for trip_id, visits in calls.items():
        visits.sort(key=lambda row: int(row["stop_sequence"]))
        for i, start in enumerate(visits):
            for end in visits[i + 1 :]:
                a, a_stop, a_zone = stops[start["stop_id"]]
                b, b_stop, b_zone = stops[end["stop_id"]]
                if a == b or not (a in ORIGINS and b in DESTINATIONS or b in ORIGINS and a in DESTINATIONS):
                    continue
                if start["pickup_type"] == "1" or end["drop_off_type"] == "1":
                    continue
                duration = minutes(end["arrival_time"]) - minutes(start["departure_time"])
                if not 0 < duration <= MAX_HOURS * 60:
                    continue
                for day in active.get(trip_service[trip_id], ()):
                    midnight = datetime(day.year, day.month, day.day, tzinfo=agency_zone)
                    out = (midnight + timedelta(minutes=minutes(start["departure_time"]))).astimezone(a_zone)
                    back = (midnight + timedelta(minutes=minutes(end["arrival_time"]))).astimezone(b_zone)
                    # Overnight buses are left out: every plan arrives on the day it leaves.
                    if out.date() in window and out.date() == back.date():
                        key = (a, b, out.weekday(), f"{out:%H:%M}", f"{back:%H:%M}", duration, a_stop, b_stop)
                        seen[key].add(out.date())

    fields = ["from", "to", "weekday", "departs", "arrives", "minutes", "from_stop", "to_stop"]
    kept = [dict(zip(fields, key)) for key, days in sorted(seen.items()) if len(days) >= MIN_WEEKS]
    for row in kept:
        row["sampled_from"] = first.isoformat()
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("feed", type=Path)
    parser.add_argument("--from-date", type=date.fromisoformat, help="a Monday inside the feed's validity")
    args = parser.parse_args()
    result = build(args.feed, args.from_date)
    with open(DATA / "connections.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    routes = {(row["from"], row["to"]) for row in result if row["from"] in ORIGINS}
    print(f"{len(result)} connections, {len(routes)} routes from {', '.join(ORIGINS)}")


if __name__ == "__main__":
    main()
