"""Search, costing and repair of trips. No language model is involved here."""

import math
from dataclasses import dataclass, replace
from datetime import timedelta
from itertools import combinations
from typing import Any

from .domain import DESTINATIONS, Cost, Leg, Plan, When
from .store import Store

MIN_HOURS_DAY_TRIP = 4
MAX_BUDGET_INCREASE = 0.5
# Latest arrival and earliest departure that still leave time for each part of the day.
PARTS = {"morning": ("10:30", "12:00"), "afternoon": ("15:30", "16:30"), "evening": ("20:30", "21:30")}


@dataclass(frozen=True)
class Constraints:
    origin: str
    budget: float
    nights: tuple[int, ...]
    when: When
    destination: str | None = None
    interests: tuple[str, ...] = ()
    max_hours: float | None = None
    room_type: str | None = None  # None: no preference, planned as a dorm bed
    cheap_transport: bool = False


@dataclass(frozen=True)
class Relaxation:
    changes: tuple[tuple[str, Any], ...]  # ((slot, new value), ...)
    example: Plan


def clock(text: str) -> int:
    hours, minutes = text.split(":")
    return int(hours) * 60 + int(minutes)


def departure_day(when: When, nights: int):
    """Weekend trips leave on Friday for two nights or more, otherwise on Saturday."""
    if when.weekend and nights <= 1:
        return when.day + timedelta(days=1)
    return when.day


class Planner:
    def __init__(self, store: Store):
        self.store = store

    # Building one plan

    def build(self, c: Constraints, destination: str, nights: int, free_activities: bool = False) -> Plan | None:
        if destination == c.origin or (c.origin, destination) not in self.store.fares:
            return None
        day = departure_day(c.when, nights)
        legs = self._pick_legs(c, destination, day, nights)
        if legs is None:
            return None
        out, back = legs
        room = c.room_type or "dorm"
        return Plan(
            origin=c.origin,
            destination=destination,
            nights=nights,
            room_type=room,
            out=out,
            back=back,
            activities=self._activities(destination, nights, out, back, c.interests, free_activities),
            free_activities=free_activities,
            costs=self._costs(c.origin, destination, nights, room, free_activities),
        )

    def _pick_legs(self, c: Constraints, destination: str, day, nights: int) -> tuple[Leg, Leg] | None:
        limit = c.max_hours * 60 if c.max_hours else math.inf
        outs = [leg for leg in self.store.legs(c.origin, destination, day) if leg.minutes <= limit]
        backs = [
            leg for leg in self.store.legs(destination, c.origin, day + timedelta(days=nights)) if leg.minutes <= limit
        ]
        outs = [leg for leg in outs if leg.departs >= "06:00"]
        if not outs or not backs:
            return None
        if nights == 0:
            pairs = [(o, b) for o in outs for b in backs if clock(b.departs) - clock(o.arrives) >= MIN_HOURS_DAY_TRIP * 60]
            return max(pairs, key=lambda p: clock(p[1].departs) - clock(p[0].arrives), default=None)
        # Fast buses first; avoid leaving late on the way out or before noon on the way back.
        out = min(outs, key=lambda leg: leg.minutes + 120 * (leg.departs > "18:00"))
        back = min(backs, key=lambda leg: leg.minutes + 120 * (leg.departs < "12:00"))
        return out, back

    def _costs(self, origin: str, destination: str, nights: int, room: str, free: bool) -> dict[str, Cost]:
        store = self.store
        days = nights + 1
        times = lambda cost, n: replace(cost, amount=cost.amount * n)
        return {
            "transport": times(store.fares[origin, destination], 2),
            "accommodation": times(store.stays[destination, room], nights),
            "food": times(store.food[destination], days),
            "activities": times(store.activity_cost[destination], 0 if free else days),
        }

    @staticmethod
    def _free_slots(nights: int, out: Leg, back: Leg) -> list[tuple[int, str]]:
        slots = []
        for day in range(nights + 1):
            for part, (latest_arrival, earliest_departure) in PARTS.items():
                if day == 0 and out.arrives > latest_arrival:
                    continue
                if day == nights and back.departs < earliest_departure:
                    continue
                slots.append((day + 1, part))
        return slots

    def _activities(
        self, city: str, nights: int, out: Leg, back: Leg, interests: tuple, free: bool, avoid: frozenset = frozenset()
    ) -> tuple:
        pool = [a for a in self.store.attractions[city] if a["name"] not in avoid and (a["free"] or not free)]
        usual = {"morning": ("culture", "nature"), "afternoon": ("culture", "nature"), "evening": ("nightlife", "food")}
        chosen = []
        for day, part in self._free_slots(nights, out, back):
            wrong_time = "day" if part == "evening" else "evening"
            open_now = [a for a in pool if a["best_time"] != wrong_time]
            if not open_now:
                continue
            best = min(open_now, key=lambda a: (a["category"] not in interests, a["category"] not in usual[part]))
            pool.remove(best)
            chosen.append((day, part, best["name"]))
        return tuple(chosen)

    # Searching

    def fits(self, plan: Plan, c: Constraints) -> bool:
        return plan.total <= c.budget

    def search(self, c: Constraints, exclude: frozenset = frozenset()) -> list[Plan]:
        """Best plan per destination that meets every constraint, best first."""
        results = []
        for city in [c.destination] if c.destination else DESTINATIONS:
            if city in exclude and city != c.destination:
                continue
            plans = [self.build(c, city, n) for n in c.nights]
            plans = [p for p in plans if p and self.fits(p, c)]
            if plans:
                results.append(max(plans, key=lambda p: self.score(p, c)))
        return sorted(results, key=lambda p: self.score(p, c), reverse=True)

    def score(self, plan: Plan, c: Constraints) -> float:
        """The best trip within the budget is not simply the cheapest one."""
        categories = [a["category"] for a in self.store.attractions[plan.destination]]
        match = sum(categories.count(i) for i in c.interests) / len(categories)
        hours = (plan.out.minutes + plan.back.minutes) / 60
        transport = plan.costs["transport"].amount * (0.05 if c.cheap_transport else 0.01)
        return 3 * match + 1.5 * plan.nights - 0.15 * hours - transport - 0.005 * plan.total

    # Repairing a request that cannot be met

    def relaxations(self, c: Constraints, soft: set[str], refused: set[str], exclude: frozenset) -> list[Relaxation]:
        """Changes that make a trip possible: one slot at a time, two only if no single one works."""
        options = {slot: values for slot, values in self._loosened(c).items() if slot not in refused}
        for size in (1, 2):
            found = []
            for slots in combinations(options, size):
                if candidate := self._loosen(c, slots, options, exclude):
                    found.append(candidate)
            if found:
                return sorted(found, key=lambda r: self._price(c, r, soft))
        return []

    @staticmethod
    def _loosened(c: Constraints) -> dict[str, list]:
        """For each slot, the weaker values to try, smallest change first."""
        options: dict[str, list] = {"budget": [math.inf]}
        if min(c.nights) > 0:
            options["nights"] = [(n,) for n in range(min(c.nights) - 1, -1, -1)]
        if c.max_hours:
            options["max_travel_hours"] = [None]
        if c.destination:
            options["destination"] = [None]
        if c.room_type == "private":
            options["room_type"] = ["dorm"]
        if not c.when.weekend:
            friday = c.when.day + timedelta(days=(4 - c.when.day.weekday()) % 7)
            options["depart_date"] = [When(friday, weekend=True)]
        return options

    def _loosen(self, c: Constraints, slots: tuple, options: dict, exclude: frozenset) -> Relaxation | None:
        # The budget goes last, so that it only rises by what the other changes still need.
        ordered = sorted(slots, key=lambda s: s == "budget")
        attempts = [()]
        for slot in ordered:
            attempts = [(*done, (slot, value)) for done in attempts for value in options[slot]]
        for changes in attempts:
            loose = apply(c, dict(changes))
            found = self.search(loose, exclude)
            if not found:
                continue
            settled = dict(changes)
            if "budget" in settled:
                found.sort(key=lambda p: p.total)
                settled["budget"] = float(math.ceil(found[0].total / 5) * 5)
                if settled["budget"] > c.budget * (1 + MAX_BUDGET_INCREASE):
                    continue
            if "max_travel_hours" in settled:
                longest = max(found[0].out.minutes, found[0].back.minutes)
                settled["max_travel_hours"] = math.ceil(longest / 30) / 2
            return Relaxation(tuple(settled.items()), found[0])
        return None

    @staticmethod
    def _price(c: Constraints, relaxation: Relaxation, soft: set[str]) -> tuple:
        """Order of proposals: soft requirements first, then the smallest change."""
        size = 0.0
        for slot, value in relaxation.changes:
            if slot == "budget":
                size += (value - c.budget) / 20
            elif slot == "nights":
                size += min(c.nights) - value[0]
            elif slot == "max_travel_hours":
                size += value - c.max_hours
            else:
                size += {"room_type": 0.8, "depart_date": 1.5, "destination": 2.5}[slot]
        return sum(slot not in soft for slot, _ in relaxation.changes), size

    # Changing one part and keeping the rest

    def change_room(self, plan: Plan, room: str) -> Plan:
        costs = self._costs(plan.origin, plan.destination, plan.nights, room, plan.free_activities)
        return replace(plan, room_type=room, costs={**plan.costs, "accommodation": costs["accommodation"]})

    def change_bus(self, plan: Plan, leg: str, direction: str, max_hours: float | None) -> Plan | None:
        """The next earlier or later bus. Activities that no longer fit are dropped, never swapped."""
        current = plan.out if leg == "outbound" else plan.back
        limit = max_hours * 60 if max_hours else math.inf
        others = [x for x in self.store.legs(current.start, current.end, current.day) if x.minutes <= limit]
        earlier = [x for x in others if x.departs < current.departs]
        later = [x for x in others if x.departs > current.departs]
        if direction == "earlier":
            choice = earlier[-1:]
        elif direction == "later":
            choice = later[:1]
        else:
            choice = later[:1] or earlier[-1:]
        if not choice:
            return None
        out, back = (choice[0], plan.back) if leg == "outbound" else (plan.out, choice[0])
        if plan.nights == 0 and clock(back.departs) - clock(out.arrives) < MIN_HOURS_DAY_TRIP * 60:
            return None
        return self.keep_activities(replace(plan, out=out, back=back), plan)

    def cheaper_versions(self, plan: Plan) -> list[Plan]:
        """The same trip made cheaper, smallest sacrifice first."""
        free = self.change_activities(plan, (), True)
        versions = [free] if free else []
        if plan.nights and plan.room_type == "private":
            dorm = self.change_room(plan, "dorm")
            versions += [dorm, *([self.change_activities(dorm, (), True)] if free else [])]
        return versions

    def keep_activities(self, plan: Plan, old: Plan) -> Plan:
        """Carry over the old activities that the new buses still leave time for."""
        possible = self._free_slots(plan.nights, plan.out, plan.back)
        return replace(plan, activities=tuple(a for a in old.activities if (a[0], a[1]) in possible))

    def change_activities(self, plan: Plan, interests: tuple, cheaper: bool) -> Plan | None:
        avoid = frozenset() if cheaper or interests else frozenset(name for _, _, name in plan.activities)
        free = plan.free_activities or cheaper
        new = self._activities(plan.destination, plan.nights, plan.out, plan.back, interests, free, avoid)
        if not new or (new == plan.activities and free == plan.free_activities):
            return None
        costs = self._costs(plan.origin, plan.destination, plan.nights, plan.room_type, free)
        return replace(
            plan, activities=new, free_activities=free, costs={**plan.costs, "activities": costs["activities"]}
        )


def apply(c: Constraints, changes: dict[str, Any]) -> Constraints:
    names = {"max_travel_hours": "max_hours", "depart_date": "when"}
    return replace(c, **{names.get(slot, slot): value for slot, value in changes.items()})
