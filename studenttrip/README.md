# StudentTrip

A dialogue system that plans short bus trips within a student budget. You leave from Trento, Verona, Bologna or Milan, to one of 14 cities, for up to three nights.

> **The bus fares and bed prices are placeholders.** Replace them before using the system with anyone (see [Data](#data)). Every reply that shows costs also shows where they come from.

## Run it

From the root of the repository:

```bash
python -m studenttrip --nlu rules --web    # keyword NLU and template replies, no model or GPU
python -m studenttrip --web                # Qwen3 understands and rewords, needs the GPU setup of the lab
python -m studenttrip --debug              # terminal, prints the NLU output, the rule and the state
```

The web page runs on http://localhost:8000 and shows the tracked state next to the chat. The version without the model needs only Python 3.10 or later.

## How a turn works

| Step | File | What it does |
| --- | --- | --- |
| NLU | `nlu.py` | Qwen returns intents and slots as JSON, in the user's own words. Invalid JSON is retried once |
| Normalisation | `normalise.py` | "around 120" becomes 120, soft and tentative |
| State | `state.py` | Requirements, offers, refusals, the open yes/no question, the selected plan |
| Policy | `policy.py` | Ordered rules choose one of ten actions. `Action.rule` names the rule |
| Planner | `planner.py` | Searches, adds up costs, finds the smallest change when nothing fits, replaces one part of a plan |
| NLG | `nlg.py` | A template writes the message and Qwen rewords it. A rewording that adds or loses a figure or a known city is discarded |

The model never chooses a trip or adds up a price. The intents, slots and actions are listed in `domain.py`.

## Data

| File in `data/` | Content | Status |
| --- | --- | --- |
| `connections.csv` | Direct buses by weekday, in local time | Real: FlixBus GTFS feed of 17 May 2026, four weeks from 18 May. **Rebuild it from the current feed** |
| `fares.csv` | 41 one-way fares | Placeholder: €5 + €3.50 per hour |
| `stays.csv` | Price per night, dorm and private | Placeholder: three price tiers |
| `daily_costs.csv` | Food and activities per day | Our own estimate |
| `attractions.csv` | Nine per city | Written from general knowledge, not checked against OpenStreetMap or Wikidata |

To record a real fare, change the amount, set `label` to `recorded`, and fill in `source` and `checked_on`. Use `historical` for a published typical price. A `recorded` or `historical` price without a source and a date stops the program.

To rebuild the timetable, download the [FlixBus feed](https://transport.data.gouv.fr/resources/11681) and run `python -m studenttrip.build_timetable feed.zip`. New routes also need a row in `fares.csv`.

Timetable data © FlixBus, under the [ODbL](https://opendatacommons.org/licenses/odbl/1-0/). `connections.csv` is derived from it and is under the same licence.

## Evaluate it

```bash
python -m pytest studenttrip                          # needs pytest
python -m studenttrip.evaluate --nlu gold             # policy and state on correct NLU input
python -m studenttrip.evaluate --nlu rules
python -m studenttrip.evaluate --nlu qwen --log run.jsonl
```

There are 12 scripted dialogues with 39 user turns, in `evaluation/scenarios.json`. That folder has its own frozen copy of the data, so recording real fares does not change the scores.

The gold and rules runs score 100%, but **these are regression checks, not results**: the rules, the scenarios and the expected actions were written together. A result for the report needs unseen dialogues labelled by someone else.

## Not in the MVP

- Any measurement with the real Qwen3 model.
- The comparison of action selection by history + LLM, state + LLM and state + rules. Only the last one exists.
- Trains, overnight buses, connections and groups. Naples and Zagreb were dropped because the sampled timetable has no same-day bus out on Friday and back on Sunday.
