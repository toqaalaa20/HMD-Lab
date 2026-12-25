"""Vocabulary of the system: intents, slots, actions and the objects passed between components."""

from dataclasses import dataclass, field
from datetime import date
from typing import Any

ORIGINS = ["Trento", "Verona", "Bologna", "Milan"]
DESTINATIONS = [
    "Bologna", "Florence", "Geneva", "Innsbruck", "Ljubljana", "Lucerne", "Lyon",
    "Milan", "Munich", "Nice", "Rome", "Venice", "Verona", "Zurich",
]
INTERESTS = ["culture", "nature", "food", "nightlife"]
ROOM_TYPES = ["dorm", "private"]
MAX_NIGHTS = 3

INTENTS = [
    "plan_trip", "change_plan", "more_options", "ask_info", "compare_options",
    "select_option", "affirm", "deny", "out_of_scope",
]
REQUIRED_SLOTS = ["origin", "budget", "nights"]
SLOTS = REQUIRED_SLOTS + [
    "depart_date", "destination", "interests", "max_travel_hours", "room_type", "cheap_transport",
]
# Not trip requirements: they say what a message refers to.
HELPERS = ["option_ref", "plan_part", "direction", "leg", "info_topic"]
PLAN_PARTS = ["destination", "transport", "accommodation", "activities"]
DIRECTIONS = ["cheaper", "earlier", "later", "different"]
LEGS = ["outbound", "return"]
INFO_TOPICS = ["transport", "cost", "accommodation", "itinerary", "destinations", "requirements"]

ACTIONS = [
    "request_slot", "clarify", "confirm_change", "offer_trips", "propose_relaxation",
    "compare_trips", "present_itinerary", "report_change", "inform", "fallback",
]


@dataclass(frozen=True)
class When:
    """A departure day. For a weekend, `day` is its Friday and the planner picks the day."""

    day: date
    weekend: bool = False


@dataclass(frozen=True)
class SlotValue:
    value: Any
    strength: str = "hard"  # hard | soft: soft requirements are the first to be relaxed
    status: str = "confirmed"  # confirmed | tentative | dontcare


@dataclass(frozen=True)
class Cost:
    amount: float
    # recorded: a price someone looked up, with its date. historical: a published median.
    # estimate: our own figure. placeholder: a stand-in that must be replaced.
    label: str
    source: str
    checked_on: str = ""


@dataclass(frozen=True)
class Leg:
    start: str
    end: str
    day: date
    departs: str
    arrives: str
    minutes: int
    start_stop: str
    end_stop: str


@dataclass(frozen=True)
class Plan:
    origin: str
    destination: str
    nights: int
    room_type: str
    out: Leg
    back: Leg
    activities: tuple  # ((day number, part of day, attraction name), ...)
    free_activities: bool
    costs: dict = field(hash=False)  # transport | accommodation | food | activities -> Cost

    @property
    def total(self) -> float:
        return sum(cost.amount for cost in self.costs.values())

    @property
    def key(self) -> tuple:
        """What makes two offers the same trip in the user's eyes."""
        return self.destination, self.nights, self.room_type


@dataclass
class NLUResult:
    intents: list[str]
    slots: dict[str, Any] = field(default_factory=dict)  # as the user said them
    helpers: dict[str, Any] = field(default_factory=dict)
    failed: bool = False
    raw: str = ""  # model output, kept for error analysis


@dataclass
class Action:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    rule: str = ""  # the policy rule that chose it
