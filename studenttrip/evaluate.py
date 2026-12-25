"""Run the scripted scenarios and score each component.

    python -m studenttrip.evaluate --nlu gold    # policy and state only
    python -m studenttrip.evaluate --nlu rules   # keyword baseline
    python -m studenttrip.evaluate --nlu qwen    # the real system, needs a GPU

Every run starts from the same date, so results can be repeated. In each dialogue a
later turn depends on the earlier ones: an early mistake also costs later turns.
"""

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from .agent import Agent, make_agent
from .domain import NLUResult
from .normalise import Unclear, slot

# A frozen copy of the travel data. The scenarios depend on its prices, so new fares
# in studenttrip/data must not change the scores.
FROZEN = Path(__file__).parent / "evaluation"

TODAY = date(2026, 12, 25)


def normalised(slots: dict) -> set[tuple]:
    pairs = set()
    for name, raw in slots.items():
        try:
            pairs.add((name, slot(name, raw, TODAY).value))
        except Unclear:
            pairs.add((name, f"unclear: {raw}"))
    return pairs


def failed_checks(checks: dict, agent: Agent, before: dict) -> list[str]:
    """Conditions on the state after a turn, beyond the choice of action."""
    state, plan, problems = agent.state, agent.state.plan, []
    for name, wanted in checks.get("state", {}).items():
        value = state.value(name)
        value = list(value) if isinstance(value, tuple) else value
        if value != wanted:
            problems.append(f"slot {name} is {value}, expected {wanted}")
    for name, wanted in checks.get("plan", {}).items():
        if plan is None or getattr(plan, name) != wanted:
            problems.append(f"plan {name} is {getattr(plan, name, None)}, expected {wanted}")
    kept = checks.get("kept", [])
    for name in kept:
        if plan is None or before["plan"] is None or getattr(plan, name) != getattr(before["plan"], name):
            problems.append(f"{name} should not have changed")
    if checks.get("same_plan") and plan != before["plan"]:
        problems.append("the plan should not have changed")
    if checks.get("no_repeats") and {p.destination for p in state.offers} & before["offered"]:
        problems.append("a rejected destination was offered again")
    if checks.get("new_proposal"):
        now = set(state.pending.updates) if state.pending else set()
        if not now or now == before["proposed"]:
            problems.append("the refused proposal was repeated")
    if plan and not state.pending and state.value("budget") and plan.total > state.value("budget"):
        problems.append("the plan is over the budget")
    return problems


def run(agent: Agent, scenarios: list[dict], gold: bool) -> tuple[dict, list[dict]]:
    counts, log = Counter(), []
    for scenario in scenarios:
        agent.reset()
        solved = True
        for turn in scenario["turns"]:
            state = agent.state
            before = {
                "plan": state.plan,
                "offered": {p.destination for p in state.offers},
                "proposed": set(state.pending.updates) if state.pending else set(),
            }
            reference = NLUResult(turn["intents"], turn["slots"], turn["helpers"])
            result = agent.respond(turn["user"], reference if gold else None)

            wanted, found = normalised(turn["slots"]), normalised(result.nlu.slots)
            problems = failed_checks(turn.get("checks", {}), agent, before)
            counts["turns"] += 1
            counts["intent"] += set(result.nlu.intents) == set(turn["intents"])
            counts["slot_hit"] += len(wanted & found)
            counts["slot_wanted"] += len(wanted)
            counts["slot_found"] += len(found)
            counts["action"] += result.action.name == turn["action"]
            counts["model_reply"] += result.reply.source == "model"
            counts["blocked_reply"] += result.reply.source == "template_after_failed_check"
            solved &= result.action.name == turn["action"] and not problems
            log.append({
                "scenario": scenario["id"], **result.trace(), "reply": str(result.reply),
                "expected": {k: turn[k] for k in ("intents", "slots", "helpers", "action")}, "failed_checks": problems,
            })
        counts["solved"] += solved
        counts["dialogues"] += 1
    return counts, log


def report(counts: dict, gold: bool) -> str:
    share = lambda a, b: f"{100 * a / b:.0f}% ({a}/{b})" if b else "n/a"
    lines = []
    if not gold:
        lines += [
            f"intents exactly right   {share(counts['intent'], counts['turns'])}",
            f"slot precision          {share(counts['slot_hit'], counts['slot_found'])}",
            f"slot recall             {share(counts['slot_hit'], counts['slot_wanted'])}",
            f"slot F1                 {share(2 * counts['slot_hit'], counts['slot_found'] + counts['slot_wanted'])}",
        ]
    lines += [
        f"next action right       {share(counts['action'], counts['turns'])}",
        f"dialogues fully right   {share(counts['solved'], counts['dialogues'])}",
    ]
    if counts["model_reply"] + counts["blocked_reply"]:
        lines.append(f"rewordings kept         {share(counts['model_reply'], counts['model_reply'] + counts['blocked_reply'])}")
    return "\n".join(lines)


def load_scenarios() -> list[dict]:
    return json.loads((FROZEN / "scenarios.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nlu", choices=["gold", "rules", "qwen"], default="rules")
    parser.add_argument("--log", type=Path, help="write one JSON line per turn, for error analysis")
    args = parser.parse_args()
    model = None
    if args.nlu == "qwen":
        from .llm import Qwen

        model = Qwen()
    agent = make_agent(model, TODAY, FROZEN)
    counts, log = run(agent, load_scenarios(), args.nlu == "gold")
    print(report(counts, args.nlu == "gold"))
    for entry in log:
        if entry["action"] != entry["expected"]["action"] or entry["failed_checks"]:
            print(f"- {entry['scenario']}: {entry['user']!r} gave {entry['action']}, expected "
                  f"{entry['expected']['action']} {'; '.join(entry['failed_checks'])}")
    if args.log:
        with open(args.log, "w", encoding="utf-8") as out:
            out.writelines(json.dumps(entry, ensure_ascii=False, default=str) + "\n" for entry in log)


if __name__ == "__main__":
    main()
