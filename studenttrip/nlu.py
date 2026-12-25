"""Natural language understanding: one user message in, intents and raw slot values out.

The NLU copies the user's words ("around 120"); normalise.py interprets them.
QwenNLU is the system's NLU. RuleNLU is a keyword baseline that also lets the
dialogue run on a laptop without the model.
"""

import json
import re
from typing import Any

from .domain import (
    DESTINATIONS, DIRECTIONS, HELPERS, INFO_TOPICS, INTENTS, LEGS, ORIGINS, PLAN_PARTS, SLOTS, Action, NLUResult,
)
from .llm import LanguageModel
from .normalise import CITY_ALIASES, INTEREST_WORDS, MONTHS, WEEKDAYS
from .state import DialogueState

PROMPT = """You are the language understanding module of StudentTrip, a planner for short budget trips by bus.
Read the user's last message and output one JSON object: {"intents": [...], "slots": {...}, "helpers": {...}}

intents, one or more of:
- plan_trip: wants a trip, or gives requirements for one
- change_plan: wants to change a requirement given before, or a part of the trip
- more_options: wants other suggestions
- ask_info: asks a question about buses, costs, rooms, the itinerary or the destinations
- compare_options: wants two trips compared
- select_option: picks one of the offered trips
- affirm: says yes to the system's question
- deny: says no, or rejects the suggestion
- out_of_scope: anything else, such as booking, flights, or topics that are not trip planning

slots, only those said in this message, copied in the user's own words:
- origin: city they leave from
- destination: city they want to go to
- budget: total money, with words such as "around" kept
- nights: length, for example "two or three days" or "1 night"
- depart_date: when they leave, for example "next weekend" or "15 January"
- interests: list with any of culture, nature, food, nightlife
- max_travel_hours: longest acceptable bus ride
- room_type: dorm or private
- cheap_transport: true if they want to spend little on transport

helpers, only when they apply:
- option_ref: the offered trip or trips they mention, for example "the second one"
- plan_part: destination, transport, accommodation or activities
- direction: cheaper, earlier, later or different
- leg: outbound or return
- info_topic: transport, cost, accommodation, itinerary, destinations or requirements

Do not guess values. Leave out what the user did not say. Output only the JSON object."""

EXAMPLES = [
    ("none", "Hi, I'd like to go away next weekend, leaving from Bologna",
     {"intents": ["plan_trip"], "slots": {"origin": "Bologna", "depart_date": "next weekend"}, "helpers": {}}),
    ("What's your total budget per person?", "about 180 and I love museums",
     {"intents": ["plan_trip"], "slots": {"budget": "about 180", "interests": ["culture"]}, "helpers": {}}),
    ("Would staying 1 night work?", "no, I really need two nights",
     {"intents": ["deny"], "slots": {"nights": "two nights"}, "helpers": {}}),
    ("Which one would you like? 1. Nice 2. Lyon", "the second one, but in a private room",
     {"intents": ["select_option", "change_plan"], "slots": {"room_type": "private"}, "helpers": {"option_ref": "second", "plan_part": "accommodation"}}),
    ("Here is your Lyon trip.", "is there a later bus back?",
     {"intents": ["change_plan"], "slots": {}, "helpers": {"plan_part": "transport", "direction": "later", "leg": "return"}}),
    ("Here is your Lyon trip.", "Actually I can only spend 150",
     {"intents": ["change_plan"], "slots": {"budget": "150"}, "helpers": {}}),
    ("Which one would you like? 1. Nice 2. Lyon", "how much is the bus to Lyon?",
     {"intents": ["ask_info"], "slots": {"destination": "Lyon"}, "helpers": {"info_topic": "cost"}}),
    ("Here is your Lyon trip.", "can you reserve the hostel for me?",
     {"intents": ["out_of_scope"], "slots": {}, "helpers": {}}),
]


def context(state: DialogueState, last_reply: str) -> str:
    """What the model needs in order to read "yes" or "the second one"."""
    text = last_reply or "none"
    if state.offers:
        text += " Offered: " + " ".join(f"{i}. {p.destination}" for i, p in enumerate(state.offers, 1))
    if state.plan:
        text += f" Selected trip: {state.plan.destination}."
    return text


def validate(data: Any) -> NLUResult:
    """Check the model's JSON. Unknown keys and values are dropped; a broken structure raises ValueError."""
    if not isinstance(data, dict):
        raise ValueError("not an object")
    intents = data.get("intents")
    if isinstance(intents, str):
        intents = [intents]
    if not isinstance(intents, list):
        raise ValueError("no intents")
    intents = [i for i in intents if i in INTENTS]
    if not intents:
        raise ValueError("no known intent")
    empty = (None, "", [], "null", "none", False)
    slots = data.get("slots") if isinstance(data.get("slots"), dict) else {}
    helpers = data.get("helpers") if isinstance(data.get("helpers"), dict) else {}
    slots = {k: v for k, v in slots.items() if k in SLOTS and v not in empty}
    helpers = {k: v for k, v in helpers.items() if k in HELPERS and v not in empty}
    allowed = {"plan_part": PLAN_PARTS, "direction": DIRECTIONS, "leg": LEGS, "info_topic": INFO_TOPICS}
    helpers = {k: v for k, v in helpers.items() if k not in allowed or v in allowed[k]}
    return NLUResult(intents, slots, helpers)


class QwenNLU:
    def __init__(self, model: LanguageModel, few_shot: bool = True):
        self.model = model
        self.prompt = PROMPT
        if few_shot:
            shots = [f"System said: {s}\nUser: {u}\n{json.dumps(o)}" for s, u, o in EXAMPLES]
            self.prompt += "\n\nExamples:\n\n" + "\n\n".join(shots)

    def parse(self, text: str, state: DialogueState, last_reply: str = "", last_action: Action | None = None) -> NLUResult:
        request = f"System said: {context(state, last_reply)}\nUser: {text}"
        raw = ""
        for reminder in ("", "\nAnswer with one valid JSON object and nothing else."):
            raw = self.model.generate(self.prompt, request + reminder)
            try:
                result = validate(json.loads(raw[raw.index("{") : raw.rindex("}") + 1]))
                result.raw = raw
                return result
            except ValueError:  # includes JSONDecodeError and a missing brace
                continue
        return NLUResult([], failed=True, raw=raw)


class RuleNLU:
    """Keyword baseline."""

    CITIES = "|".join([*sorted({*ORIGINS, *DESTINATIONS}), *CITY_ALIASES])

    def parse(self, text: str, state: DialogueState, last_reply: str = "", last_action: Action | None = None) -> NLUResult:
        low = text.lower().replace("’", "'")
        asked = last_action.args.get("slot") if last_action and last_action.name in ("request_slot", "clarify") else None
        has = lambda pattern: re.search(rf"\b(?:{pattern})\b", low) is not None

        slots = self._slots(low, text, asked)
        helpers: dict[str, Any] = {}
        intents = []

        if has("bus|buses|transport|ride") and has("earlier|later|another|different|change|other"):
            helpers["plan_part"] = "transport"
            if has("back|return|home"):
                helpers["leg"] = "return"
        elif has("room|hostel|bed|sleep|stay|accommodation") and (state.plan or "room_type" in slots) and has(
            "cheaper|change|different|switch|instead|prefer|want|private|dorm"
        ):
            helpers["plan_part"] = "accommodation"
        elif has("activit(?:y|ies)|museums?|things to do") and has("cheaper|change|different|swap|replace|other|free|instead"):
            helpers["plan_part"] = "activities"
        elif has("(?:another|different|other|new) (?:city|destination|place)|somewhere else"):
            helpers["plan_part"] = "destination"
        for direction, words in (("cheaper", "cheaper|less expensive|free"), ("earlier", "earlier"), ("later", "later")):
            if has(words):
                helpers["direction"] = direction

        question = "?" in text or has("how|what|when|which|where|do you|is there")
        topics = [
            ("cost", "how much|costs?|price"), ("transport", "how long|bus|buses|transport"),
            ("accommodation", "hostel|sleep|room|accommodation"), ("itinerary", "itinerary|what can i do|day by day|what would i do"),
            ("destinations", "which cities|where can i go|which destinations"), ("requirements", "what do you know|so far"),
        ]
        topic = next((name for name, words in topics if has(words)), None)

        if has(r"book|reserve|pay|flights?|plane|weather|joke|visa|homework|recipe|president|football"):
            intents.append("out_of_scope")
        if has("compare|difference between|versus|vs") or (
            has("or") and len(set(re.findall(rf"\b(?:{self.CITIES})\b", text, re.I))) == 2 and "origin" not in slots
        ):
            intents.append("compare_options")
            helpers["option_ref"] = text
            slots.pop("destination", None)
        elif state.offers and (
            has("first|second|third|last|cheapest|option [123]")
            or (slots.get("destination") in {p.destination for p in state.offers} and not has("cheaper|not|no") and not question)
        ):
            intents.append("select_option")
            helpers["option_ref"] = text
            slots.pop("destination", None)
        elif has("anything else|other options|more options|what else|show me more|others"):
            intents.append("more_options")
        elif question and topic and "plan_part" not in helpers and not (slots.keys() - {"destination"}):
            intents.append("ask_info")
            helpers["info_topic"] = topic

        starts = low.strip(" .,!")
        if re.match(r"(no|nope|nah|not really|i don't like|i don't want|none of)\b", starts):
            intents.append("deny")
        elif re.match(r"(yes|yeah|yep|sure|ok|okay|perfect|great|sounds good|that works|fine|please do|go ahead)\b", starts):
            intents.append("affirm")

        changing = has("actually|instead|change|changed|rather|make it|switch|replace|swap")
        parts = helpers.keys() & {"plan_part", "direction"}
        if (parts or (changing and slots)) and not {"ask_info", "compare_options"} & set(intents):
            intents.append("change_plan")
        elif slots and not {"ask_info", "select_option"} & set(intents):
            intents.append("plan_trip")
        if not intents and has("trip|travel|go somewhere|holiday|getaway|hi|hello|hey"):
            intents.append("plan_trip")
        if intents != ["out_of_scope"] and "out_of_scope" in intents:
            intents.remove("out_of_scope")
        return NLUResult(intents, slots, helpers, failed=not intents)

    def _slots(self, low: str, text: str, asked: str | None) -> dict[str, Any]:
        slots: dict[str, Any] = {}
        find = lambda pattern: re.search(pattern, low)
        soft = r"(?:around |about |roughly |maybe |up to |under |max(?:imum)? )?"

        if match := find(rf"\b(?:from|leaving|departing|live in|i'm in)(?: from)? ({self.CITIES.lower()})\b"):
            slots["origin"] = match[1]
        elif match := re.search(r"\b(?:travelling|traveling|leaving|departing|start(?:ing)?) from ([A-Z]\w+)", text):
            slots["origin"] = match[1]
        rest = low.replace(match[0].lower(), " ") if match else low
        cities = re.findall(rf"\b({self.CITIES.lower()})\b", rest)
        if "Nice" not in text and not find(r"\b(?:to|in) nice\b"):
            cities = [city for city in cities if city != "nice"]
        cities = [city.title() for city in cities]
        if cities and asked == "origin" and "origin" not in slots:
            slots["origin"] = cities.pop(0)
        elif asked == "origin" and "origin" not in slots and (match := re.fullmatch(r"\W*(?:from )?([a-z]+)(?:, [a-z]+)?\W*", low)):
            slots["origin"] = match[1]
        if cities:
            slots["destination"] = cities[0]
        elif match := re.search(r"\b(?:to|visit|see) ([A-Z][a-z]+)\b", text):
            slots["destination"] = match[1]

        if match := find(rf"{soft}(?:€ ?\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)? ?(?:€|euros?\b|eur\b))(?: (?:a|per) (?:day|night))?"):
            slots["budget"] = match[0]
        elif match := find(rf"\b(?:budget|spend|afford|limit)\b[^.?!\d]*?({soft}\d{{2,4}})\b"):
            slots["budget"] = match[1]
        elif asked == "budget" and (match := find(rf"{soft}\d{{2,4}}\b")):
            slots["budget"] = match[0]

        number = r"(?:\d+|one|two|three|four|five|six|seven|a couple of|a)"
        if match := find(rf"\b(?:{number}(?: ?(?:or|to|-) ?{number})? (?:days?|nights?)|day ?trip|(?:just|for) the day)\b"):
            if not find(r"\bper day\b|\ba day\b") or "trip" in match[0]:
                slots["nights"] = match[0]
        elif asked == "nights" and (match := find(rf"\b{number}(?: ?(?:or|to|-) ?{number})?\b")):
            slots["nights"] = match[0]

        month = "(?:" + "|".join(MONTHS) + ")[a-z]*"
        dates = (
            rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?(?: of)? {month}|{month} \d{{1,2}}|\d{{4}}-\d\d-\d\d|tomorrow"
            rf"|(?:this|next) weekend|weekend after next|in \w+ weeks?|(?:this |next |on )?(?:{'|'.join(WEEKDAYS)}))\b"
        )
        if match := find(dates):
            slots["depart_date"] = match[0]

        likes = [name for name, words in INTEREST_WORDS.items() if find(rf"\b(?:{words})\b")]
        if "sleep" in low or find(r"(?:another|different|other|new|which) (?:city|cities)"):
            likes = [name for name in likes if name != "culture"]
        if likes:
            slots["interests"] = likes

        if match := find(r"\b(?:max(?:imum)?|at most|under|up to|no more than|less than|longer than) (?:\w+ )?(\w+) hours?\b|\b(\w+) hours? (?:max|at most)"):
            slots["max_travel_hours"] = match[1] or match[2]
        if match := find(r"\bprivate|own room|\bdorm\b|shared room"):
            slots["room_type"] = match[0]
        if find(r"(?:not|don't|little|less).{0,30}(?:transport|travel costs|bus)|cheap (?:transport|bus)"):
            slots["cheap_transport"] = True
        return slots
