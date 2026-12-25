"""Run with: python -m pytest studenttrip"""

import csv
import json
from datetime import date

import pytest

from studenttrip.agent import Agent, make_agent
from studenttrip.domain import NLUResult, When
from studenttrip.evaluate import FROZEN, TODAY, load_scenarios, run
from studenttrip.nlg import QwenNLG, TemplateNLG, unsupported_facts
from studenttrip.nlu import QwenNLU
from studenttrip.normalise import Unclear, slot
from studenttrip.planner import Constraints, Planner
from studenttrip.policy import DialogueManager
from studenttrip.state import DialogueState
from studenttrip.store import Store


class ScriptedModel:
    """Stands in for Qwen: returns prepared answers in order."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def generate(self, system, user, max_new_tokens=256):
        self.requests.append(user)
        return self.answers.pop(0)


@pytest.fixture(scope="module")
def store():
    return Store(FROZEN)


@pytest.fixture
def agent():
    return make_agent(today=TODAY, data=FROZEN)


def say(agent, intents, slots=None, **helpers):
    return agent.respond("", NLUResult(intents.split(), slots or {}, helpers))


def selected_plan(agent, budget="340"):
    say(agent, "plan_trip", {"origin": "Verona", "destination": "Munich", "budget": budget, "nights": "2 nights"})
    say(agent, "affirm")
    return agent.state.plan


# Normalisation


@pytest.mark.parametrize("name, raw, value", [
    ("nights", "two or three days", (1, 2)),
    ("nights", "3 nights", (3,)),
    ("nights", "a day trip", (0,)),
    ("budget", "around €120", 120),
    ("origin", "Milano", "Milan"),
    ("interests", ["museums", "hiking"], ("culture", "nature")),
    ("depart_date", "next weekend", When(date(2027, 1, 1), weekend=True)),
    ("depart_date", "this weekend", When(date(2026, 12, 25), weekend=True)),
    ("depart_date", "15 January", When(date(2027, 1, 15))),
    ("depart_date", "January 15th", When(date(2027, 1, 15))),
    ("depart_date", "in 2 weeks", When(date(2027, 1, 8), weekend=True)),
])
def test_values_are_normalised(name, raw, value):
    assert slot(name, raw, TODAY).value == value


def test_hedged_values_are_soft_and_tentative():
    hedged, plain = slot("budget", "around 120", TODAY), slot("budget", "120", TODAY)
    assert (hedged.strength, hedged.status) == ("soft", "tentative")
    assert (plain.strength, plain.status) == ("hard", "confirmed")


@pytest.mark.parametrize("name, raw", [
    ("budget", "cheap"), ("budget", "30 a day"), ("nights", "6 nights"), ("origin", "Paris"),
    ("destination", "a nice city"), ("depart_date", "31 February"),
])
def test_unclear_values_are_reported(name, raw):
    with pytest.raises(Unclear):
        slot(name, raw, TODAY)


# Planning


def test_every_offer_meets_every_constraint(store):
    c = Constraints("Milan", 260, (1, 2), When(date(2027, 1, 1), True), max_hours=5)
    plans = Planner(store).search(c)
    assert plans
    for plan in plans:
        assert plan.total == sum(cost.amount for cost in plan.costs.values()) <= 260
        assert plan.nights in (1, 2)
        assert max(plan.out.minutes, plan.back.minutes) <= 300
        assert (plan.back.day - plan.out.day).days == plan.nights


def test_day_trip_leaves_time_at_the_destination(store):
    plan = Planner(store).build(Constraints("Trento", 100, (0,), When(date(2027, 1, 1), True)), "Verona", 0)
    assert plan.out.day == plan.back.day == date(2027, 1, 2)
    assert int(plan.back.departs[:2]) - int(plan.out.arrives[:2]) >= 4


def test_relaxation_really_makes_a_trip_possible(store):
    planner = Planner(store)
    c = Constraints("Trento", 120, (2,), When(date(2027, 1, 1), True))
    assert not planner.search(c)
    options = planner.relaxations(c, set(), set(), frozenset())
    assert [r.changes for r in options] == [(("nights", (1,)),), (("budget", 160.0),)]
    assert all(r.example.total <= dict(r.changes).get("budget", 120) for r in options)


def test_soft_requirements_are_relaxed_first(store):
    c = Constraints("Trento", 120, (2,), When(date(2027, 1, 1), True))
    first = Planner(store).relaxations(c, {"budget"}, set(), frozenset())[0]
    assert dict(first.changes).keys() == {"budget"}


def test_prices_without_a_source_date_are_rejected(tmp_path):
    for path in FROZEN.glob("*.csv"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    rows = list(csv.DictReader(open(tmp_path / "fares.csv", encoding="utf-8")))
    rows[0]["label"] = "recorded"
    with open(tmp_path / "fares.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="needs a source and a date"):
        Store(tmp_path)


# Dialogue


@pytest.mark.parametrize("scenario", load_scenarios(), ids=lambda s: s["id"])
def test_policy_on_gold_input(agent, scenario):
    counts, log = run(agent, [scenario], gold=True)
    wrong = [(e["user"], e["action"], e["expected"]["action"], e["failed_checks"]) for e in log
             if e["action"] != e["expected"]["action"] or e["failed_checks"]]
    assert not wrong and counts["solved"] == 1


def test_no_with_a_restated_limit_rules_out_that_limit(agent):
    say(agent, "plan_trip", {"origin": "Trento", "budget": "120", "nights": "2 nights"})
    say(agent, "deny", {"budget": "120"})
    assert agent.state.refused_relaxations == {"nights", "budget"}


def test_question_during_a_proposal_keeps_the_proposal_open(agent):
    say(agent, "plan_trip", {"origin": "Trento", "budget": "120", "nights": "2 nights"})
    assert say(agent, "ask_info", {"destination": "Munich"}, info_topic="transport").action.name == "inform"
    assert say(agent, "affirm").action.name == "offer_trips"
    assert agent.state.value("nights") == (1,)


def test_too_expensive_room_asks_before_raising_the_budget(agent):
    plan = selected_plan(agent, budget="300")
    turn = say(agent, "change_plan", {"room_type": "private"}, plan_part="accommodation")
    assert turn.action.name == "propose_relaxation"
    assert agent.state.plan == plan and agent.state.value("budget") == 300
    say(agent, "affirm")
    assert agent.state.plan.room_type == "private" and agent.state.plan.out == plan.out
    assert agent.state.value("budget") >= agent.state.plan.total


def test_new_destination_needs_confirmation(agent):
    plan = selected_plan(agent)
    assert say(agent, "change_plan", {"destination": "Venice"}).action.name == "confirm_change"
    assert agent.state.plan == plan
    say(agent, "deny")
    assert agent.state.plan == plan and agent.state.value("destination") == "Munich"


def test_old_offers_cannot_be_selected_after_a_new_requirement(agent):
    say(agent, "plan_trip", {"origin": "Milan", "budget": "260", "nights": "2 nights"})
    say(agent, "change_plan", {"nights": "1 night", "room_type": "tent"})
    say(agent, "select_option", option_ref="first")
    assert agent.state.plan is None or agent.state.plan.nights == 1


def test_unsupported_city_is_not_stored(agent):
    turn = say(agent, "plan_trip", {"origin": "Paris", "budget": "120"})
    assert turn.action.name == "clarify" and "Paris" in turn.reply.message
    assert agent.state.value("origin") is None and agent.state.value("budget") == 120


def test_trips_always_show_that_prices_are_placeholders(agent):
    say(agent, "plan_trip", {"origin": "Milan", "budget": "260", "nights": "2 nights"})
    for turn in (say(agent, "ask_info", info_topic="cost"), say(agent, "select_option", option_ref="first"), say(agent, "affirm")):
        assert "[placeholder]" in turn.reply.details


# Model components, with a scripted model


def test_model_output_is_validated():
    answer = 'Sure! {"intents": ["plan_trip", "fly"], "slots": {"budget": "120", "colour": "red", "origin": null}, "helpers": {"plan_part": "hat"}}'
    result = QwenNLU(ScriptedModel(answer)).parse("...", DialogueState(TODAY))
    assert (result.intents, result.slots, result.helpers) == (["plan_trip"], {"budget": "120"}, {})


def test_invalid_model_output_is_retried_once_then_falls_back():
    good = '{"intents": ["affirm"], "slots": {}, "helpers": {}}'
    assert QwenNLU(ScriptedModel("yes", good)).parse("ok", DialogueState(TODAY)).intents == ["affirm"]
    assert QwenNLU(ScriptedModel("yes", '{"intents": [')).parse("ok", DialogueState(TODAY)).failed


@pytest.mark.parametrize("changed", [
    "Verona costs €89 for 1 night. Shall I plan it?",
    "Verona and Lyon cost €99 for 1 night. Shall I plan it?",
    "Verona costs €99. Shall I plan it?",
    "Verona costs €99 for 1 night, five hours away. Shall I plan it?",
])
def test_rewording_with_changed_facts_is_detected(changed):
    draft = "Verona costs €99 for 1 night. Shall I plan it?"
    assert unsupported_facts(changed, draft)
    assert not unsupported_facts("How about Verona: 1 night for €99?", draft)


def test_full_turn_with_a_model(store):
    model = ScriptedModel(
        json.dumps({"intents": ["plan_trip"], "slots": {"origin": "Trento", "budget": "120", "nights": "one night"}, "helpers": {}}),
        "Verona it is, only €1 for everything!",
    )
    template = TemplateNLG(store.timetable_sampled)
    agent = Agent(QwenNLU(model), QwenNLG(model, template), DialogueManager(Planner(store)), TODAY)
    turn = agent.respond("One night from Trento, 120 euros")
    assert turn.action.name == "offer_trips"
    assert turn.reply.source == "template_after_failed_check" and "€99" in turn.reply.message
