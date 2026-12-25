"""Turn the words the NLU copied from the user into values the planner can use.

Every function returns a value or raises Unclear with the reason, which the policy
turns into a clarification question.
"""

import re
from datetime import date, timedelta
from typing import Any

from .domain import DESTINATIONS, INTERESTS, MAX_NIGHTS, ORIGINS, SlotValue, When

NUMBERS = {
    "zero": 0, "no": 0, "a": 1, "an": 1, "one": 1, "two": 2, "couple": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
CITY_ALIASES = {
    "milano": "Milan", "firenze": "Florence", "roma": "Rome", "venezia": "Venice", "münchen": "Munich",
    "munchen": "Munich", "zürich": "Zurich", "genève": "Geneva", "geneve": "Geneva", "luzern": "Lucerne",
    "trient": "Trento", "nizza": "Nice", "lione": "Lyon", "lubiana": "Ljubljana",
}
SOFT = re.compile(r"\b(around|about|roughly|approximately|ish|maybe|perhaps|ideally|preferably|prefer|probably|if possible|or so)\b|~", re.I)
ANY = re.compile(r"\b(any|anywhere|anything|whatever|don'?t care|do not care|no preference|flexible|doesn'?t matter)\b", re.I)
INTEREST_WORDS = {
    "culture": r"cultur\w*|museums?|art|histor\w*|architecture|city|cities|sightseeing|churches",
    "nature": r"natur\w*|outdoors?|mountains?|hik\w+|lakes?|parks?|views?|beach\w*|sea",
    "food": r"food|eat\w*|cuisine|restaurants?|markets?|gastronom\w*",
    "nightlife": r"nightlife|part(?:y|ies|ying)|clubs?|clubbing|bars?|pubs?",
}


class Unclear(ValueError):
    def __init__(self, reason: str, **details: Any):
        super().__init__(reason)
        self.reason = reason
        self.details = details


def find_number(text: str) -> float | None:
    match = re.search(r"\d+(?:[.,]\d+)?", text)
    if match:
        return float(match.group().replace(",", "."))
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in NUMBERS:
            return NUMBERS[word]
    return None


def city(text: str, allowed: list[str], slot: str) -> str:
    lowered = text.lower()
    for alias, name in CITY_ALIASES.items():
        if re.search(rf"\b{alias}\b", lowered) and name in allowed:
            return name
    for name in allowed:
        if name == "Nice" and "Nice" not in text and lowered.strip() != "nice":
            continue  # "a nice city" is not the city
        if re.search(rf"\b{name.lower()}\b", lowered):
            return name
    raise Unclear("unsupported_city", slot=slot, value=text, options=allowed)


def budget(text: str) -> float:
    lowered = text.lower()
    amount = re.search(r"\d+(?:[.,]\d+)?", lowered)
    if not amount:
        raise Unclear("vague_budget", slot="budget", value=text)
    value = float(amount.group().replace(",", "."))
    if re.search(r"\bper (day|night)\b|\ba (day|night)\b", lowered):
        raise Unclear("budget_per_day", slot="budget", value=text)
    if not 10 <= value <= 2000:
        raise Unclear("vague_budget", slot="budget", value=text)
    return value


def nights(text: str) -> tuple[int, ...]:
    """Allowed numbers of nights: "two or three days" is (1, 2)."""
    lowered = text.lower()
    if re.search(r"\bday ?trip\b|\bjust (?:for )?(?:the|a) day\b|\bno (?:over)?nights?\b", lowered):
        return (0,)
    words = re.findall(r"\d+|[a-z]+", lowered)
    found = [int(w) if w.isdigit() else NUMBERS[w] for w in words if w.isdigit() or w in NUMBERS]
    if not found:
        raise Unclear("vague_nights", slot="nights", value=text)
    if "day" in lowered and "night" not in lowered:
        found = [n - 1 for n in found]
    low, high = min(found), max(found)
    if low < 0 or high > MAX_NIGHTS:
        raise Unclear("nights_out_of_range", slot="nights", value=text)
    return tuple(range(low, high + 1))


def upcoming(today: date, weekday: int) -> date:
    return today + timedelta(days=(weekday - today.weekday()) % 7)


def depart_date(text: str, today: date) -> When:
    lowered = text.lower()
    if match := re.search(r"(\d{4})-(\d{2})-(\d{2})", lowered):
        return _future(int(match[1]), int(match[2]), int(match[3]), today, text)
    month = "(" + "|".join(MONTHS) + r")[a-z]*"
    if match := re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {month}", lowered):
        return _future(None, MONTHS.index(match[2]) + 1, int(match[1]), today, text)
    if match := re.search(rf"\b{month} (\d{{1,2}})(?:st|nd|rd|th)?\b", lowered):
        return _future(None, MONTHS.index(match[1]) + 1, int(match[2]), today, text)
    if match := re.search(r"\b(\d{1,2})[/.](\d{1,2})\b", lowered):
        return _future(None, int(match[2]), int(match[1]), today, text)
    friday = upcoming(today, 4)
    if match := re.search(r"\bin (\w+) weeks?\b|\bin (\w+) weekends?\b", lowered):
        count = find_number(match.group())
        if count:
            return When(friday + timedelta(weeks=int(count)), weekend=True)
    if "after next" in lowered:
        return When(friday + timedelta(weeks=2 if friday == today else 1), weekend=True)
    if "this weekend" in lowered:
        return When(friday, weekend=True)
    if "weekend" in lowered:
        return When(next_weekend(today), weekend=True)
    if "tomorrow" in lowered:
        return When(today + timedelta(days=1))
    for index, name in enumerate(WEEKDAYS):
        if name in lowered:
            day = upcoming(today, index)
            return When(day if day > today else day + timedelta(weeks=1))
    raise Unclear("vague_date", slot="depart_date", value=text)


def next_weekend(today: date) -> date:
    """Friday of the next weekend that has not started yet."""
    friday = upcoming(today, 4)
    return friday if friday > today else friday + timedelta(weeks=1)


def _future(year: int | None, month: int, day: int, today: date, text: str) -> When:
    try:
        result = date(year or today.year, month, day)
        if year is None and result < today:
            result = date(today.year + 1, month, day)
    except ValueError:
        raise Unclear("vague_date", slot="depart_date", value=text) from None
    if result < today:
        raise Unclear("past_date", slot="depart_date", value=text)
    return When(result)


def interests(value: Any) -> tuple[str, ...]:
    text = " ".join(value) if isinstance(value, list) else str(value)
    found = tuple(name for name in INTERESTS if re.search(rf"\b(?:{INTEREST_WORDS[name]})\b", text, re.I))
    if not found:
        raise Unclear("unknown_interest", slot="interests", value=text, options=INTERESTS)
    return found


def max_travel_hours(text: str) -> float:
    value = find_number(text)
    if not value or value > 24:
        raise Unclear("vague_hours", slot="max_travel_hours", value=text)
    return value


def room_type(text: str) -> str:
    lowered = text.lower()
    if re.search(r"private|single|own room|double", lowered):
        return "private"
    if re.search(r"dorm|shared|hostel|bed|cheap", lowered):
        return "dorm"
    raise Unclear("unknown_room", slot="room_type", value=text, options=["dorm", "private"])


def slot(name: str, raw: Any, today: date) -> SlotValue:
    text = raw if isinstance(raw, str) else str(raw)
    if ANY.search(text) and name not in ("origin", "budget"):
        value = tuple(range(1, MAX_NIGHTS)) if name == "nights" else None
        return SlotValue(value, "soft", "dontcare")
    parse = {
        "origin": lambda: city(text, ORIGINS, "origin"),
        "destination": lambda: city(text, DESTINATIONS, "destination"),
        "budget": lambda: budget(text),
        "nights": lambda: nights(text),
        "depart_date": lambda: depart_date(text, today),
        "interests": lambda: interests(raw),
        "max_travel_hours": lambda: max_travel_hours(text),
        "room_type": lambda: room_type(text),
        "cheap_transport": lambda: text.lower() not in ("false", "no", "none"),
    }
    value = parse[name]()
    soft = bool(SOFT.search(text)) or name in ("interests", "cheap_transport")
    return SlotValue(value, "soft" if soft else "hard", "tentative" if SOFT.search(text) else "confirmed")
