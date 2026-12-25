"""Response generation.

A reply has two parts. `message` is the conversational text: a template writes it and
Qwen may reword it, but only if the reworded text passes the fact check. `details` is
the table of costs, times and activities, always printed exactly as Python computed it.
"""

import re
from dataclasses import dataclass

from .domain import DESTINATIONS, INTERESTS, ORIGINS, Action, Plan
from .llm import LanguageModel

LABEL_NOTES = {
    "recorded": "looked up by hand on the date shown, may have changed",
    "historical": "a published typical price, not a live one",
    "estimate": "our own estimate",
    "placeholder": "a made-up stand-in until a real price is recorded",
}
QUESTIONS = {
    "origin": "Where will you be travelling from? I cover Trento, Verona, Bologna and Milan.",
    "budget": "What's your total budget per person, with everything included?",
    "nights": "How long would you like to be away? I can plan anything from a day trip to three nights.",
}
SLOT_NAMES = {
    "origin": "departure city", "budget": "budget", "nights": "length", "depart_date": "date",
    "destination": "destination", "interests": "interests", "max_travel_hours": "longest bus ride",
    "room_type": "room", "cheap_transport": "cheap transport",
}


@dataclass
class Reply:
    message: str
    details: str = ""
    source: str = "template"  # template | model | template_after_failed_check

    def __str__(self) -> str:
        return f"{self.message}\n\n{self.details}" if self.details else self.message


# Small formatters


def euros(amount: float) -> str:
    return f"€{amount:.0f}" if float(amount).is_integer() else f"€{amount:.2f}"


def length(nights: int) -> str:
    return "a day trip" if nights == 0 else f"{nights} night{'s' if nights > 1 else ''}"


def duration(minutes: int) -> str:
    return f"{minutes // 60}h{minutes % 60:02d}"


def date_text(day) -> str:
    return f"{day:%a} {day.day} {day:%b %Y}"


def listed(items: list[str], word: str = "and") -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {word} {items[-1]}"


def value_text(slot: str, value) -> str:
    if value is None:
        return "no preference"
    if slot == "budget":
        return euros(value)
    if slot == "nights":
        return listed([length(n) for n in value], "or")
    if slot == "depart_date":
        return ("the weekend of " if value.weekend else "") + date_text(value.day)
    if slot == "max_travel_hours":
        return f"{value:g} hours each way"
    if slot == "interests":
        return listed(list(value))
    if slot == "room_type":
        return "a dorm bed" if value == "dorm" else "a private room"
    if slot == "cheap_transport":
        return "yes" if value else "no"
    return str(value)


def room_text(plan: Plan) -> str:
    return "no overnight stay" if plan.nights == 0 else value_text("room_type", plan.room_type)


def price_notes(plans: list[Plan], only: tuple = ("transport", "accommodation", "food", "activities")) -> str:
    labels = {}
    for plan in plans:
        for part, cost in plan.costs.items():
            if cost.amount and part in only:
                labels.setdefault(cost.label, {}).setdefault(part, cost)
    lines = []
    for label, parts in labels.items():
        dates = sorted({cost.checked_on for cost in parts.values() if cost.checked_on})
        when = f", {listed(dates)}" if dates else ""
        lines.append(f"[{label}{when}] {', '.join(parts)}: {LABEL_NOTES[label]}")
    return "\n".join(lines)


def cost_lines(plan: Plan) -> str:
    lines = [f"  {part:<14}{euros(cost.amount):>7}  [{cost.label}]" for part, cost in plan.costs.items() if cost.amount]
    return "\n".join([*lines, f"  {'total':<14}{euros(plan.total):>7}"])


def bus_lines(plan: Plan) -> str:
    return "\n".join(
        f"  {name}: {date_text(leg.day)}, {leg.departs} {leg.start_stop} to {leg.arrives} {leg.end_stop} ({duration(leg.minutes)})"
        for name, leg in (("Out ", plan.out), ("Back", plan.back))
    )


class TemplateNLG:
    """Writes every reply without a language model."""

    def __init__(self, timetable_sampled):
        self.timetable_note = (
            f"Bus times are typical ones from the FlixBus timetable of {timetable_sampled:%B %Y}; "
            "check them for your date before you book."
        )

    def reply(self, action: Action) -> Reply:
        result = getattr(self, f"_{action.name}")(**action.args)
        return result if isinstance(result, Reply) else Reply(result)

    def _request_slot(self, slot, known):
        heard = [f"{SLOT_NAMES[n]}: {value_text(n, s.value)}" for n, s in known.items() if s.value is not None]
        prefix = f"Got it ({'; '.join(heard)}). " if heard else ""
        return prefix + QUESTIONS[slot]

    def _clarify(self, reason, slot=None, value=None, options=None, offers=None):
        offered = listed([p.destination for p in offers], "or") if offers else ""
        if reason == "unsupported_city":
            role = "leave from" if slot == "origin" else "plan trips to"
            return f"I don't cover {value}. I can {role} {listed(options, 'or')}. Which one suits you?"
        return {
            "vague_budget": "What's the most you want to spend, in euros, for the whole trip?",
            "budget_per_day": "Is there a total for the whole trip? I need one amount that covers everything.",
            "vague_nights": "How many nights would you like to stay: a day trip, 1, 2 or 3?",
            "nights_out_of_range": "I only plan short trips, up to 3 nights. How many nights should I plan?",
            "vague_date": "Which day or weekend would you like to leave?",
            "past_date": "That date has already passed. When would you like to leave?",
            "unknown_interest": f"I can look for {listed(INTERESTS, 'or')}. Which do you prefer?",
            "vague_hours": "How many hours on the bus are fine for you, each way?",
            "unknown_room": "Would you like a dorm bed or a private room?",
            "same_city": f"You would be leaving from {value}, so it can't be the destination too. Where would you like to go?",
            "which_option": f"Which one do you mean: {offered}?",
            "compare_two": "Which two destinations should I compare?",
            "which_part": "Which part should I change: the destination, the bus, the room or the activities?",
        }[reason]

    def _confirm_change(self, reason, changes=(), plan=None, new=None, unrepaired=None, budget=None):
        if reason == "contradiction":
            parts = [f"{SLOT_NAMES[s]} from {value_text(s, old)} to {value_text(s, to)}" for s, old, to in changes]
            return f"Earlier you told me something else. Shall I change your {listed(parts)}?"
        if reason == "new_destination":
            return Reply(
                f"That would replace your {plan.destination} trip ({euros(plan.total)}) with {new.destination}, "
                f"{length(new.nights)}, for {euros(new.total)}. Shall I switch?",
                f"{cost_lines(new)}\n{price_notes([new])}",
            )
        if reason == "repair":
            cuts = ["only free activities"] if new.free_activities and not plan.free_activities else []
            cuts += ["a dorm bed"] if new.room_type != plan.room_type else []
            return Reply(
                f"Your {plan.destination} trip would cost {euros(unrepaired)}, over the new {euros(budget)}. "
                f"With {listed(cuts)} it comes to {euros(new.total)}. Shall I change it that way?",
                f"{cost_lines(new)}\n{price_notes([new])}",
            )
        wanted = listed([f"{SLOT_NAMES[s]} ({value_text(s, to)})" for s, _, to in changes])
        if reason == "over_budget":
            why = f"it would then cost {euros(new.total)}, which is over your budget"
        else:
            why = "I have no direct bus that fits"
        return (
            f"Your {plan.destination} trip doesn't work with the new {wanted}: {why}. "
            "Shall I drop it and look for other trips?"
        )

    def _offer_trips(self, plans, constraints, assumed, keeping):
        names = listed([p.destination for p in plans])
        cheapest = min(plans, key=lambda p: p.total)
        if len(plans) == 1:
            plan = plans[0]
            found = f"{plan.destination} fits" if constraints.destination else f"The one trip I found that fits is {plan.destination}"
            message = f"{found}: {length(plan.nights)} for about {euros(plan.total)} of your {euros(constraints.budget)}."
        else:
            message = f"These fit your {euros(constraints.budget)}: {names}. I'd pick {plans[0].destination}"
            message += self._reason(plans[0], cheapest, constraints) + "."
        if keeping:
            message += f" Your {keeping.destination} trip stays until you choose another."
        assumptions = []
        if "depart_date" in assumed:
            assumptions.append(f"you leave on {value_text('depart_date', constraints.when)}")
        if "room_type" in assumed and any(p.nights for p in plans):
            assumptions.append("a dorm bed is fine")
        if assumptions:
            message += f" I assumed {listed(assumptions)}."
        message += " Shall I plan it?" if len(plans) == 1 else " Which one would you like?"
        if not constraints.interests and len(plans) > 1:
            message += " You can also tell me if you prefer culture, nature, food or nightlife."
        rows = [
            f"{i}. {p.destination}: {length(p.nights)}, {room_text(p)}, bus {duration(p.out.minutes)} out, about {euros(p.total)}\n"
            f"   transport {euros(p.costs['transport'].amount)}, bed {euros(p.costs['accommodation'].amount)}, "
            f"food {euros(p.costs['food'].amount)}, activities {euros(p.costs['activities'].amount)}"
            for i, p in enumerate(plans, 1)
        ]
        return Reply(message, "\n".join([*rows, price_notes(plans)]))

    @staticmethod
    def _reason(best: Plan, cheapest: Plan, constraints) -> str:
        if best is cheapest:
            return ", which is also the cheapest"
        extra = f", although {cheapest.destination} is {euros(best.total - cheapest.total)} cheaper"
        return (f" for {listed(list(constraints.interests))}" if constraints.interests else "") + extra

    def _propose_relaxation(self, changes, example, constraints=None, changing_plan=False):
        if not changes:
            return (
                "I can't find a trip without changing something you've asked to keep. "
                "If you give me a new budget, length, date or destination, I'll look again. Which can you change?"
            )
        steps = {
            "budget": lambda old, new: f"raise the budget from {euros(old)} to {euros(new)}",
            "nights": lambda old, new: "make it a day trip" if new == (0,) else f"stay {value_text('nights', new)}",
            "max_travel_hours": lambda old, new: f"accept a bus ride of up to {new:g} hours",
            "room_type": lambda old, new: "take a dorm bed instead of a private room",
            "destination": lambda old, new: f"go to {example.destination} instead of {old}",
            "depart_date": lambda old, new: f"leave on {value_text('depart_date', new)}",
        }
        step = listed([steps[slot](old, new) for slot, old, new in changes])
        if changing_plan:
            return Reply(
                f"That change brings the {example.destination} trip to {euros(example.total)}, over your budget. Would you {step}?",
                f"{cost_lines(example)}\n{price_notes([example])}",
            )
        asked = [value_text("nights", constraints.nights)]
        if constraints.destination:
            asked.append(f"in {constraints.destination}")
        if constraints.room_type == "private":
            asked.append("in a private room")
        if constraints.max_hours:
            asked.append(f"with at most {constraints.max_hours:g} hours on the bus")
        return Reply(
            f"I can't fit {' '.join(asked)} from {constraints.origin} into {euros(constraints.budget)}. "
            f"If you {step}, {example.destination} comes to about {euros(example.total)}. Would that work?",
            f"{cost_lines(example)}\n{price_notes([example])}",
        )

    def _compare_trips(self, plans, budget):
        a, b = plans
        cheap, dear = sorted(plans, key=lambda p: p.total)
        fast, slow = sorted(plans, key=lambda p: p.out.minutes)
        message = f"{cheap.destination} is {euros(dear.total - cheap.total)} cheaper" if cheap.total < dear.total else "Both cost the same"
        if fast.out.minutes < slow.out.minutes:
            message += f", and the bus to {fast.destination} is {duration(slow.out.minutes - fast.out.minutes)} shorter"
        message += "."
        for plan in plans:
            if budget and plan.total > budget:
                message += f" {plan.destination} is over your {euros(budget)}."
        rows = [
            ("", a.destination, b.destination),
            ("length", length(a.nights), length(b.nights)),
            ("bus out", duration(a.out.minutes), duration(b.out.minutes)),
            *((part, euros(a.costs[part].amount), euros(b.costs[part].amount)) for part in a.costs),
            ("total", euros(a.total), euros(b.total)),
        ]
        table = "\n".join(f"  {x:<14}{y:>12}{z:>12}" for x, y, z in rows)
        return Reply(message + " Which one would you like?", f"{table}\n{price_notes(plans)}")

    def _itinerary(self, plan: Plan) -> str:
        days = []
        for day in range(1, plan.nights + 2):
            items = [f"{part}: {name}" for d, part, name in plan.activities if d == day]
            days.append(f"  Day {day}: {'; '.join(items) or 'travel'}")
        return "\n".join(
            [bus_lines(plan), f"  Room: {room_text(plan)}", *days, cost_lines(plan), price_notes([plan]), self.timetable_note]
        )

    def _present_itinerary(self, plan):
        return Reply(
            f"Here is your {plan.destination} trip: {length(plan.nights)}, about {euros(plan.total)} in total. "
            "Would you like to change the bus, the room, the activities or anything else?",
            self._itinerary(plan),
        )

    def _report_change(self, old, new, requirements=()):
        changed, kept = [], []
        for name, same, text in [
            ("destination", old.destination == new.destination, new.destination),
            ("length", old.nights == new.nights, length(new.nights)),
            ("bus", (old.out, old.back) == (new.out, new.back),
             f"out {date_text(new.out.day)} at {new.out.departs}, back {date_text(new.back.day)} at {new.back.departs}"),
            ("room", old.room_type == new.room_type or not new.nights, room_text(new)),
            ("activities", (old.activities, old.free_activities) == (new.activities, new.free_activities),
             "free ones only" if new.free_activities else listed([n for _, _, n in new.activities]) if new.activities else "none"),
        ]:
            (kept.append(name) if same else changed.append(f"{name} ({text})"))
        if changed:
            message = f"Done. Changed: {', '.join(changed)}."
            if kept:
                message += f" Unchanged: {', '.join(kept)}."
        else:
            noted = listed([f"{SLOT_NAMES[s]} ({value_text(s, v)})" for s, v in requirements])
            message = f"Noted the new {noted}. Your {new.destination} trip still works, so I left it as it is."
        if old.total != new.total:
            message += f" The total goes from {euros(old.total)} to {euros(new.total)}."
        else:
            message += f" The total stays at {euros(new.total)}."
        return Reply(message, self._itinerary(new))

    def _inform(self, topic, plans=None, plan=None, part=None, slots=None, offers=None, city=None, origin=None, wanted=None):
        if topic == "transport":
            return Reply("Here are the buses.", "\n".join(
                [f"{p.destination}\n{bus_lines(p)}\n  Return fare {euros(p.costs['transport'].amount)} [{p.costs['transport'].label}]" for p in plans]
                + [price_notes(plans, ("transport",)), self.timetable_note]))
        if topic == "cost":
            return Reply("Here is what each part costs per person.", "\n".join(
                [f"{p.destination}, {length(p.nights)}\n{cost_lines(p)}" for p in plans] + [price_notes(plans)]))
        if topic == "accommodation":
            lines = [f"{p.destination}: {room_text(p)}, {euros(p.costs['accommodation'].amount)} for {length(p.nights)} [{p.costs['accommodation'].label}]" for p in plans]
            return Reply("I plan with a typical price per city, so I can't name a hostel or check availability.", "\n".join([*lines, price_notes(plans, ("accommodation",))]))
        if topic == "destinations":
            return f"I can plan trips to {listed(DESTINATIONS)}, leaving from {listed(ORIGINS, 'or')}."
        if topic == "requirements":
            known = [f"{SLOT_NAMES[n]}: {value_text(n, s.value)}" for n, s in slots.items()]
            return f"So far I have {'; '.join(known)}." if known else "I don't have any of your requirements yet. " + QUESTIONS["origin"]
        if topic == "no_route":
            return f"I have no direct bus from {origin} to {city} in my timetable, so I can't plan that one."
        if topic == "kept":
            return Reply(f"Okay, your {plan.destination} trip stays as it was, at {euros(plan.total)}.", price_notes([plan]))
        if topic == "closing":
            return Reply(
                f"Great, your {plan.destination} plan is ready at about {euros(plan.total)}. "
                "I can't book it, so check the bus and bed prices before you pay.",
                price_notes([plan]),
            )
        if topic == "no_more_options":
            shown = f" The last ones were {listed([p.destination for p in offers])}." if offers else ""
            return f"I have no other trips that meet everything you asked for.{shown} You could pick one or change a requirement."
        if topic == "cheapest_already":
            return {
                "transport": "I only have one fare per route, so I can't make the bus cheaper.",
                "accommodation": "You already have the cheapest room type I know of.",
                "destination": "I have nothing cheaper that meets your other requirements.",
            }[part]
        if topic == "no_alternative":
            missing = f"no {wanted}" if wanted else f"no alternative for the {part}"
            return f"I have {missing} that fits, so your {plan.destination} trip stays as it is."
        raise ValueError(topic)

    def _fallback(self, reason, missing, plan):
        next_step = QUESTIONS[missing[0]] if missing else (
            f"Is there anything to change in your {plan.destination} trip?" if plan else "Shall we go on with your trip?")
        if reason == "out_of_scope":
            return f"I can't help with that. I only plan short budget trips, and I can't book anything. {next_step}"
        return f"Sorry, I didn't understand that. {next_step}"


# Rewording with Qwen

REWRITE_PROMPT = """You are StudentTrip, a friendly travel planner for students.
Reword the draft reply so it sounds natural in the conversation. Rules:
- Keep every fact, number, price, date and place exactly as written. Add nothing new.
- Keep the question at the end, if there is one, and ask nothing else.
- At most 70 words, plain text, no lists, no emojis.
Output only the reworded reply."""

FIGURE = re.compile(r"\d+(?:[.:h]\d+)*")
KNOWN_CITIES = sorted(set(ORIGINS + DESTINATIONS) | {
    "Paris", "Barcelona", "Madrid", "Berlin", "Vienna", "Prague", "Budapest", "Amsterdam", "Lisbon", "London",
    "Naples", "Turin", "Salzburg", "Zagreb", "Brussels", "Athens", "Krakow", "Marseille",
})
NUMBER_WORDS = re.compile(r"\b(two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|hundred)\b", re.I)


def unsupported_facts(text: str, draft: str) -> list[str]:
    """Figures, number words and cities that the rewording added or lost. Empty means it is faithful."""

    def facts(source: str) -> set[str]:
        cities = {city for city in KNOWN_CITIES if re.search(rf"\b{city}\b", source, re.I)}
        words = {word.lower() for word in NUMBER_WORDS.findall(source)}
        return set(FIGURE.findall(source)) | words | cities

    return sorted(facts(text) ^ facts(draft))


class QwenNLG:
    """Lets the model reword the template's message, and falls back to it when a fact changes."""

    def __init__(self, model: LanguageModel, template: TemplateNLG):
        self.model = model
        self.template = template

    def reply(self, action: Action, user: str = "") -> Reply:
        reply = self.template.reply(action)
        text = self.model.generate(REWRITE_PROMPT, f"User said: {user}\nDraft reply: {reply.message}", max_new_tokens=200)
        text = text.strip().strip('"')
        asks = "?" in reply.message
        if not text or unsupported_facts(text, reply.message) or asks != ("?" in text):
            reply.source = "template_after_failed_check"
            return reply
        return Reply(text, reply.details, "model")
