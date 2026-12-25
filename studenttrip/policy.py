"""Dialogue manager: an ordered list of rules that picks the next system action.

`step` reads the NLU result of one turn, updates the state and returns one Action.
Action.rule names the rule that fired, so every decision can be traced.
"""

import math
import re
from dataclasses import replace

from . import normalise
from .domain import DESTINATIONS, Action, NLUResult, Plan, SlotValue
from .planner import Constraints, Planner
from .state import DialogueState, Pending

MAX_OFFERS = 3
ORDINALS = [r"first|1(?:st)?|one", r"second|2(?:nd)?|two", r"third|3(?:rd)?|three"]


class DialogueManager:
    def __init__(self, planner: Planner):
        self.planner = planner

    def step(self, state: DialogueState, nlu: NLUResult) -> Action:
        state.turn += 1
        intents = set(nlu.intents)
        if nlu.failed or not intents:
            return self._fallback(state, "not_understood")
        if intents == {"out_of_scope"}:
            return self._fallback(state, "out_of_scope")

        subject = None
        if "ask_info" in intents and not intents & {"plan_trip", "change_plan"}:
            # "How long is the bus to Munich?" is about Munich, it does not choose it.
            nlu = replace(nlu, slots=dict(nlu.slots))
            subject = self._city(nlu.slots.pop("destination", None))
        updates, restated, problems = state.read(nlu)

        if state.pending:
            action = self._answer_pending(state, nlu, intents, updates, restated)
            if action:
                return action
            # Resolved or superseded: anything new in this message is handled below.

        chosen = None
        if "select_option" in intents and state.offers and "change_plan" not in intents:
            reference = nlu.helpers.get("option_ref") or nlu.slots.get("destination")
            chosen = self._resolve(state, reference)
            if not chosen and (city := self._city(reference)):
                updates.setdefault("destination", SlotValue(city))  # a city that was not on the list
            if chosen:
                updates.pop("destination", None)
            elif "destination" not in updates:
                return Action("clarify", {"reason": "which_option", "offers": state.offers}, "selection_unresolved")

        if problems:
            problem = problems[0]
            if not state.plan:
                self._commit_unless_conflicting(state, updates, intents)
            return Action("clarify", {"reason": problem.reason, **problem.details}, "value_unclear")
        c = state.constraints(updates)
        if c.origin and c.origin == c.destination:
            return Action("clarify", {"reason": "same_city", "slot": "destination", "value": c.origin}, "same_city")

        if chosen:
            state.pending = None
            state.select(chosen)
            if updates:
                return self._revise(state, updates)
            return Action("present_itinerary", {"plan": chosen}, "option_selected")

        if "compare_options" in intents:
            return self._compare(state, nlu)
        if "change_plan" in intents and (nlu.helpers.get("plan_part") or nlu.helpers.get("direction")):
            if action := self._change_part(state, nlu.helpers, updates):
                return action
        if updates:
            return self._new_information(state, updates, intents)
        if "ask_info" in intents:
            return self._inform(state, nlu.helpers.get("info_topic"), subject)
        if "more_options" in intents and not state.missing():
            return self._offer(state, exclude=state.shown, rule="more_requested")
        if "affirm" in intents:
            if state.plan and not state.offers:
                return Action("inform", {"topic": "closing", "plan": state.plan}, "plan_accepted")
            if len(state.offers) == 1:
                state.select(state.offers[0])
                return Action("present_itinerary", {"plan": state.plan}, "single_offer_accepted")
            if state.offers:
                return Action("clarify", {"reason": "which_option", "offers": state.offers}, "yes_to_several_offers")
        if "deny" in intents:
            return self._reject(state, nlu)
        return self._continue(state)

    # Answers to a yes/no question

    def _answer_pending(self, state, nlu, intents, updates, restated) -> Action | None:
        pending = state.pending
        # "I need two nights" in reply to "would one night work?" is a no.
        refused = "deny" in intents or bool(restated & set(pending.updates))
        refused = refused or (pending.kind == "relax" and "more_options" in intents)
        if "affirm" in intents:
            state.pending = None
            if pending.plan:
                old = state.plan
                state.commit(pending.updates)
                state.select(pending.plan)
                # "Yes, but at most 120 euros": what comes on top must fit the new plan too.
                extra = {name: new for name, new in updates.items() if new.value != state.value(name)}
                if extra:
                    return self._revise(state, extra)
                return Action("report_change", {"old": old, "new": state.plan}, "change_confirmed")
            state.commit({**pending.updates, **updates})
            if pending.kind == "replan":
                state.plan = None
                state.offers = []
            return self._offer(state, rule=f"{pending.kind}_accepted") if not state.missing() else self._continue(state)
        if refused:
            state.pending = None
            if pending.kind == "relax":
                # "No, €120 is my limit" refuses this proposal and rules out touching the budget.
                state.refused_relaxations |= set(pending.updates) | restated
            if updates or nlu.helpers.get("plan_part"):
                return None
            if state.plan:
                return Action("inform", {"topic": "kept", "plan": state.plan}, "change_refused")
            if pending.kind == "relax":
                return self._relax(state, frozenset(state.refused_destinations), "relaxation_refused")
            return self._continue(state)
        if updates or intents & {"select_option", "change_plan"}:
            state.pending = None
        return None

    # New or changed requirements

    def _new_information(self, state, updates, intents) -> Action:
        if state.plan:
            return self._revise(state, updates)
        conflicts = self._commit_unless_conflicting(state, updates, intents)
        if conflicts:
            state.pending = Pending("overwrite", conflicts)
            changes = [(name, state.value(name), new.value) for name, new in conflicts.items()]
            return Action("confirm_change", {"reason": "contradiction", "changes": changes}, "hard_value_contradicted")
        return self._continue(state)

    @staticmethod
    def _commit_unless_conflicting(state, updates, intents) -> dict[str, SlotValue]:
        """Store the updates, except those that contradict a hard requirement without saying so."""
        conflicts = {}
        if not intents & {"change_plan", "deny"}:
            conflicts = {
                name: new for name, new in updates.items()
                if name in state.slots and state.slots[name].strength == "hard"
                and state.slots[name].status == "confirmed" and new.status != "dontcare"
            }
        state.commit({name: new for name, new in updates.items() if name not in conflicts})
        return conflicts

    def _revise(self, state, updates) -> Action:
        """Fit new requirements to the selected plan, touching only the parts they affect."""
        old = state.plan
        c = state.constraints(updates)
        new = self._revised_plan(old, c, set(updates))
        if new and new.total > c.budget:
            if "budget" not in updates and new.destination == old.destination:
                return self._ask_for_budget(state, updates, new)
            for repaired in self.planner.cheaper_versions(new):
                if repaired.total <= c.budget and repaired.destination == old.destination:
                    if repaired.room_type != old.room_type:
                        updates = {**updates, "room_type": SlotValue(repaired.room_type)}
                    state.pending = Pending("replan", updates, repaired)
                    args = {"reason": "repair", "plan": old, "new": repaired, "unrepaired": new.total, "budget": c.budget}
                    return Action("confirm_change", args, "plan_can_be_repaired")
        if new is None or new.total > c.budget:
            state.pending = Pending("replan", updates)
            changes = [(name, state.value(name), value.value) for name, value in updates.items()]
            args = {"reason": "over_budget" if new else "no_connection", "changes": changes, "plan": old, "new": new}
            return Action("confirm_change", args, "plan_would_break")
        if new.destination != old.destination:
            state.pending = Pending("replan", updates, new)
            return Action("confirm_change", {"reason": "new_destination", "plan": old, "new": new}, "trip_would_be_replaced")
        state.commit(updates)
        state.select(new)
        changes = [(name, value.value) for name, value in updates.items()]
        return Action("report_change", {"old": old, "new": new, "requirements": changes}, "plan_revised")

    def _revised_plan(self, old: Plan, c: Constraints, changed: set[str]) -> Plan | None:
        nights = old.nights if old.nights in c.nights else max(c.nights)
        destination = c.destination if "destination" in changed and c.destination else old.destination
        limit = (c.max_hours or math.inf) * 60
        too_long = max(old.out.minutes, old.back.minutes) > limit
        moved = (
            destination != old.destination or nights != old.nights or c.origin != old.origin
            or "depart_date" in changed or too_long
        )
        plan = old
        if moved:
            room = replace(c, room_type=c.room_type if "room_type" in changed else old.room_type)
            plan = self.planner.build(room, destination, nights, old.free_activities)
            if plan and destination == old.destination and nights == old.nights:
                plan = self.planner.keep_activities(plan, old)
        elif "room_type" in changed:
            plan = self.planner.change_room(old, c.room_type or "dorm")
        if plan and "interests" in changed and destination == old.destination:
            plan = self.planner.change_activities(plan, c.interests, False) or plan
        return plan

    def _change_part(self, state, helpers, updates) -> Action | None:
        """Change one named part. Returns None if the ordinary update rules can do the job."""
        part, direction = helpers.get("plan_part"), helpers.get("direction") or "different"
        plan = state.plan
        if plan is None:
            if direction == "cheaper" and state.offers and not updates:
                return self._cheaper_trips(state, min(p.total for p in state.offers), state.shown)
            return None
        if part is None:
            if updates:
                return None
            if direction == "cheaper":
                return Action("clarify", {"reason": "which_part"}, "cheaper_part_unknown")
            part = "transport" if direction in ("earlier", "later") else "destination"
        own_slot = {"accommodation": "room_type", "activities": "interests"}.get(part)
        if updates.keys() - {own_slot}:
            return None
        if part == "destination":
            if direction == "cheaper":
                return self._cheaper_trips(state, plan.total, {plan.destination})
            state.refused_destinations.add(plan.destination)
            state.slots.pop("destination", None)
            return self._offer(state, rule="other_destination_requested")
        if part == "accommodation":
            if "room_type" in updates:
                return None
            room = "dorm" if direction == "cheaper" or plan.room_type == "private" else "private"
            if room == plan.room_type:
                return Action("inform", {"topic": "cheapest_already", "part": part, "plan": plan}, "no_cheaper_room")
            new = self.planner.change_room(plan, room)
            updates = {**updates, "room_type": SlotValue(room)}
        elif part == "transport":
            if direction == "cheaper":
                return Action("inform", {"topic": "cheapest_already", "part": part, "plan": plan}, "one_fare_per_route")
            new = self.planner.change_bus(plan, helpers.get("leg") or "outbound", direction, state.value("max_travel_hours"))
        else:
            wanted = updates["interests"].value if "interests" in updates else ()
            new = self.planner.change_activities(plan, wanted or (), direction == "cheaper")
        if new is None:
            wanted = f"{direction} bus" if part == "transport" else None
            args = {"topic": "no_alternative", "part": part, "plan": plan, "wanted": wanted}
            return Action("inform", args, "part_has_no_alternative")
        if new.total > state.value("budget"):
            return self._ask_for_budget(state, updates, new)
        state.commit(updates)
        state.select(new)
        return Action("report_change", {"old": plan, "new": new, "requirements": []}, "part_replaced")

    @staticmethod
    def _ask_for_budget(state, updates, new: Plan) -> Action:
        """The changed plan is possible but too expensive: offer to raise the budget for it."""
        budget = float(math.ceil(new.total / 5) * 5)
        state.pending = Pending("replan", {**updates, "budget": SlotValue(budget)}, new)
        args = {"changes": [("budget", state.value("budget"), budget)], "example": new, "changing_plan": True}
        return Action("propose_relaxation", args, "change_exceeds_budget")

    # Offers

    def _continue(self, state) -> Action:
        if missing := state.missing():
            return Action("request_slot", {"slot": missing[0], "known": dict(state.slots)}, "required_slot_missing")
        if state.plan:
            return Action("present_itinerary", {"plan": state.plan}, "plan_selected")
        return self._offer(state, rule="requirements_complete")

    def _offer(self, state, rule: str, exclude: set[str] = frozenset()) -> Action:
        excluded = frozenset(state.refused_destinations | set(exclude))
        c = state.constraints()
        plans = self.planner.search(c, excluded)
        if exclude and all(p.destination in exclude for p in plans):
            return Action("inform", {"topic": "no_more_options", "offers": state.offers}, "options_exhausted")
        if not plans:
            if state.plan:
                return Action("inform", {"topic": "no_alternative", "part": "destination", "plan": state.plan}, "part_has_no_alternative")
            return self._relax(state, excluded, "nothing_fits")
        state.offer(plans[:MAX_OFFERS])
        args = {"plans": state.offers, "constraints": c, "assumed": self._assumed(state), "keeping": state.plan}
        return Action("offer_trips", args, rule)

    def _cheaper_trips(self, state, below: float, exclude: set[str]) -> Action:
        c = state.constraints()
        plans = self.planner.search(replace(c, destination=None), frozenset(state.refused_destinations | exclude))
        plans = sorted((p for p in plans if p.total < below), key=lambda p: p.total)
        if not plans:
            return Action("inform", {"topic": "cheapest_already", "part": "destination", "plan": state.plan}, "no_cheaper_trip")
        state.offer(plans[:MAX_OFFERS])
        args = {"plans": state.offers, "constraints": c, "assumed": self._assumed(state), "keeping": state.plan}
        return Action("offer_trips", args, "cheaper_requested")

    def _relax(self, state, exclude: frozenset, rule: str) -> Action:
        c = state.constraints()
        found = self.planner.relaxations(c, state.soft_slots(), state.refused_relaxations, exclude)
        if not found:
            args = {"changes": [], "example": None, "constraints": c}
            return Action("propose_relaxation", args, "no_relaxation_left")
        best = found[0]
        updates = {
            name: SlotValue(value, "hard" if value is not None else "soft", "confirmed" if value is not None else "dontcare")
            for name, value in best.changes
        }
        state.offers = []
        state.pending = Pending("relax", updates)
        old = {"max_travel_hours": c.max_hours, "depart_date": c.when}
        changes = [(name, old.get(name, getattr(c, name, None)), value) for name, value in best.changes]
        return Action("propose_relaxation", {"changes": changes, "example": best.example, "constraints": c}, rule)

    @staticmethod
    def _assumed(state) -> list[str]:
        return [slot for slot in ("depart_date", "room_type") if slot not in state.slots]

    def _reject(self, state, nlu) -> Action:
        if state.offers:
            named = self._resolve(state, nlu.helpers.get("option_ref"))
            state.refuse_offers([named] if named else list(state.offers))
            return self._offer(state, rule="offers_rejected")
        if state.plan:
            return Action("clarify", {"reason": "which_part"}, "plan_rejected")
        return self._continue(state)

    # Questions and comparisons

    def _compare(self, state, nlu) -> Action:
        text = " ".join(str(x) for x in (nlu.helpers.get("option_ref"), nlu.slots.get("destination")) if x)
        plans = self._resolve_all(state, text)
        for city in DESTINATIONS:
            if city.lower() in text.lower() and city not in {p.destination for p in plans}:
                if plan := self._plan_for(state, city):
                    plans.append(plan)
        if len(plans) < 2:
            plans += [p for p in state.offers if p not in plans]
        if len(plans) < 2:
            if state.missing():
                return self._continue(state)
            return Action("clarify", {"reason": "compare_two", "offers": state.offers}, "comparison_needs_two")
        return Action("compare_trips", {"plans": plans[:2], "budget": state.value("budget")}, "comparison_requested")

    def _inform(self, state, topic, city) -> Action:
        topic = topic or "requirements"
        if topic in ("requirements", "destinations"):
            return Action("inform", {"topic": topic, "slots": dict(state.slots)}, "question_answered")
        if city:
            plan = self._plan_for(state, city)
            if plan is None:
                if "origin" not in state.slots:
                    return Action("request_slot", {"slot": "origin", "known": {}}, "question_needs_origin")
                return Action("inform", {"topic": "no_route", "city": city, "origin": state.value("origin")}, "question_answered")
            plans = [plan]
        else:
            plans = [state.plan] if state.plan else state.offers
        if not plans:
            return self._continue(state)
        if topic == "itinerary" and len(plans) == 1:
            return Action("present_itinerary", {"plan": plans[0]}, "itinerary_requested")
        if topic == "itinerary":
            return Action("clarify", {"reason": "which_option", "offers": plans}, "itinerary_needs_choice")
        return Action("inform", {"topic": topic, "plans": plans}, "question_answered")

    def _fallback(self, state, reason: str) -> Action:
        return Action("fallback", {"reason": reason, "missing": state.missing(), "plan": state.plan}, reason)

    # References

    @staticmethod
    def _city(text) -> str | None:
        try:
            return normalise.city(str(text), DESTINATIONS, "destination") if text else None
        except normalise.Unclear:
            return None

    def _plan_for(self, state, city: str) -> Plan | None:
        for plan in [state.plan, *state.offers]:
            if plan and plan.destination == city:
                return plan
        if "origin" not in state.slots:
            return None
        c = state.constraints()
        return self.planner.build(c, city, max(c.nights or (1,)))

    @staticmethod
    def _resolve_all(state, text) -> list[Plan]:
        text = str(text or "").lower()
        found = [p for p in state.offers if p.destination.lower() in text]
        if found:
            return found
        if re.search(r"cheap", text) and state.offers:
            return [min(state.offers, key=lambda p: p.total)]
        if re.search(r"\blast\b", text) and state.offers:
            return state.offers[-1:]
        # "the second one": drop the trailing "one", which is not a number here.
        text = re.sub(r"\b(first|second|third|last|that|this) one\b", r"\1", text)
        return [p for p, words in zip(state.offers, ORDINALS) if re.search(rf"\b(?:{words})\b", text)]

    def _resolve(self, state, text) -> Plan | None:
        found = self._resolve_all(state, text)
        if len(found) == 1:
            return found[0]
        return state.offers[0] if not found and not text and len(state.offers) == 1 else None
