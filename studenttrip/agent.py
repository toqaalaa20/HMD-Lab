"""Connects NLU, state tracking, policy and NLG into one dialogue."""

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from .domain import Action, NLUResult
from .llm import LanguageModel
from .nlg import QwenNLG, Reply, TemplateNLG
from .nlu import QwenNLU, RuleNLU
from .planner import Planner
from .policy import DialogueManager
from .state import DialogueState
from .store import DATA, Store

GREETING = (
    "Hi, I'm StudentTrip. I plan short bus trips within a student budget. "
    "Tell me where you leave from, how much you can spend and how long you'd like to be away."
)


@dataclass
class Turn:
    user: str
    nlu: NLUResult
    action: Action
    reply: Reply
    state: dict

    def trace(self) -> dict:
        """JSON-friendly record of why the system said what it said."""
        nlu = asdict(self.nlu)
        return {
            "user": self.user, "nlu": nlu, "action": self.action.name, "rule": self.action.rule,
            "reply_source": self.reply.source, "state": self.state,
        }


class Agent:
    def __init__(self, nlu, nlg, manager: DialogueManager, today: date | None = None):
        self.nlu, self.nlg, self.manager = nlu, nlg, manager
        self.today = today or date.today()
        self.reset()

    def reset(self) -> None:
        self.state = DialogueState(self.today)
        self.last_action: Action | None = None
        self.last_reply = GREETING

    def respond(self, user: str, nlu: NLUResult | None = None) -> Turn:
        """`nlu` replaces the NLU component, to test the rest of the system on gold input."""
        parsed = nlu or self.nlu.parse(user, self.state, self.last_reply, self.last_action)
        action = self.manager.step(self.state, parsed)
        reply = self.nlg.reply(action, user) if isinstance(self.nlg, QwenNLG) else self.nlg.reply(action)
        self.last_action, self.last_reply = action, reply.message
        return Turn(user, parsed, action, reply, self.state.as_dict())


def make_agent(model: LanguageModel | None = None, today: date | None = None, data: Path = DATA) -> Agent:
    """With a model: Qwen understands and words the replies. Without: keyword rules and templates."""
    store = Store(data)
    template = TemplateNLG(store.timetable_sampled)
    manager = DialogueManager(Planner(store))
    if model is None:
        return Agent(RuleNLU(), template, manager, today)
    return Agent(QwenNLU(model), QwenNLG(model, template), manager, today)
