"""Chat with StudentTrip in the terminal or in the browser.

    python -m studenttrip --nlu rules          # no model needed
    python -m studenttrip                      # Qwen3, needs a GPU
    python -m studenttrip --web                # chat page that also shows the tracked state
"""

import argparse
import json

from .agent import GREETING, make_agent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nlu", choices=["qwen", "rules"], default="qwen", help="rules also replaces Qwen's rewording by templates")
    parser.add_argument("--web", action="store_true", help="serve the chat page on localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--debug", action="store_true", help="print the NLU output, the rule and the state after every turn")
    args = parser.parse_args()

    model = None
    if args.nlu == "qwen":
        from .llm import Qwen

        model = Qwen()
    agent = make_agent(model)
    if args.web:
        from .web import serve

        serve(agent, args.port)
        return

    print(f"StudentTrip: {GREETING}\n(type 'exit' to stop, 'restart' to begin again)")
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in {"exit", "quit"}:
            break
        if user.lower() == "restart":
            agent.reset()
            print(f"\nStudentTrip: {GREETING}")
            continue
        if not user:
            continue
        turn = agent.respond(user)
        if args.debug:
            print(json.dumps(turn.trace(), indent=2, ensure_ascii=False, default=str))
        print(f"\nStudentTrip: {turn.reply}")


if __name__ == "__main__":
    main()
