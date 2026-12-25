"""Dialogue state tracking: what is known, offered, refused and still open."""

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from . import normalise
from .domain import REQUIRED_SLOTS, SLOTS, NLUResult, Plan, SlotValue, When
from .planner import Constraints


@dataclass
class Pending:
    """A yes/no question the system has asked."""

    kind: str  # relax | overwrite | replan
    updates: dict[str, SlotValue]
    plan: Plan | None = None  # the finished plan a "yes" would select, if there is one


@dataclass
class DialogueState:
    today: date
    slots: dict[str, SlotValue] = field(default_factory=dict)
    offers: list[Plan] = field(default_factory=list)  # the last list shown, in order
    shown: set[str] = field(default_factory=set)  # destinations offered so far
    refused_destinations: set[str] = field(default_factory=set)
    refused_relaxations: set[str] = field(default_factory=set)  # slots the user will not bend
    plan: Plan | None = None
    pending: Pending | None = None
    turn: int = 0

    # Reading

    def value(self, slot: str) -> Any:
        return self.slots[slot].value if slot in self.slots else None

    def missing(self) -> list[str]:
        return [slot for slot in REQUIRED_SLOTS if slot not in self.slots]

    @property
    def when(self) -> When:
        return self.value("depart_date") or When(normalise.next_weekend(self.today), weekend=True)

    def constraints(self, updates: dict[str, SlotValue] | None = None) -> Constraints:
        merged = {**self.slots, **(updates or {})}
        get = lambda slot: merged[slot].value if slot in merged else None
        return Constraints(
            origin=get("origin"),
            budget=get("budget"),
            nights=get("nights"),
            when=get("depart_date") or self.when,
            destination=get("destination"),
            interests=get("interests") or (),
            max_hours=get("max_travel_hours"),
            room_type=get("room_type"),
            cheap_transport=bool(get("cheap_transport")),
        )

    def soft_slots(self) -> set[str]:
        return {name for name, slot in self.slots.items() if slot.strength == "soft"}

    # Interpreting a turn

    def read(self, nlu: NLUResult) -> tuple[dict[str, SlotValue], set[str], list[normalise.Unclear]]:
        """Normalise the slots of this turn: new or changed values, restated slots, unclear values."""
        updates, restated, problems = {}, set(), []
        for name in SLOTS:
            if name not in nlu.slots:
                continue
            try:
                new = normalise.slot(name, nlu.slots[name], self.today)
            except normalise.Unclear as problem:
                problems.append(problem)
                continue
            old = self.slots.get(name)
            if old is None or old.value != new.value:
                updates[name] = new
                continue
            restated.add(name)
            if new.strength == "hard" and old.strength == "soft":
                self.slots[name] = new  # "€120 is my limit" after "around €120"
        return updates, restated, problems

    # Writing

    def commit(self, updates: dict[str, SlotValue]) -> None:
        if updates:
            # Offers made under the old requirements can no longer be selected.
            self.offers, self.shown = [], set()
        self.slots.update(updates)
        for name in updates:
            self.refused_relaxations.discard(name)
        if "destination" in updates:
            self.refused_destinations.discard(updates["destination"].value)

    def offer(self, plans: list[Plan]) -> None:
        self.offers = plans
        self.shown |= {plan.destination for plan in plans}

    def select(self, plan: Plan) -> None:
        self.plan = plan
        self.pending = None
        self.offers = []
        if self.value("destination") not in (None, plan.destination):
            del self.slots["destination"]  # the user picked an alternative to the city they first named

    def refuse_offers(self, plans: list[Plan]) -> None:
        self.refused_destinations |= {plan.destination for plan in plans}
        self.offers = [plan for plan in self.offers if plan not in plans]

    def as_dict(self) -> dict:
        """Printable form, shown after every turn in debug mode and in the web page."""

        def show(value: Any) -> Any:
            if isinstance(value, When):
                return f"weekend of {value.day}" if value.weekend else str(value.day)
            return list(value) if isinstance(value, tuple) else value

        return {
            "slots": {
                name: {"value": show(s.value), "strength": s.strength, "status": s.status}
                for name, s in self.slots.items()
            },
            "missing": self.missing(),
            "offers": [f"{p.destination}, {p.nights} night(s), €{p.total:.0f}" for p in self.offers],
            "refused": {
                "destinations": sorted(self.refused_destinations),
                "relaxations": sorted(self.refused_relaxations),
            },
            "pending": None if self.pending is None else {
                "kind": self.pending.kind,
                "updates": {name: show(s.value) for name, s in self.pending.updates.items()},
            },
            "plan": None if self.plan is None else {
                "destination": self.plan.destination,
                "transport": f"{self.plan.out.day} {self.plan.out.departs}, back {self.plan.back.day} {self.plan.back.departs}",
                "accommodation": f"{self.plan.nights} night(s), {self.plan.room_type}",
                "activities": [name for _, _, name in self.plan.activities],
                "total": self.plan.total,
            },
        }
