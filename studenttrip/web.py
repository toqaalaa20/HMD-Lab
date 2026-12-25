"""A local chat page. It serves one conversation at a time, for demos and user tests."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .agent import GREETING, Agent

PAGE = Path(__file__).parent / "chat.html"


def serve(agent: Agent, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self.send(PAGE.read_bytes(), "text/html")
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            # Requiring JSON keeps other websites open in the same browser from posting here.
            if self.headers.get("Content-Type") != "application/json":
                self.send(b"expected JSON", "text/plain", 415)
                return
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
            if self.path == "/restart":
                agent.reset()
                answer = {"message": GREETING, "details": "", "state": agent.state.as_dict()}
            elif self.path == "/message" and str(data.get("text", "")).strip():
                turn = agent.respond(str(data["text"]).strip())
                answer = {"message": turn.reply.message, "details": turn.reply.details, **turn.trace()}
            else:
                self.send(b"not found", "text/plain", 404)
                return
            self.send(json.dumps(answer, ensure_ascii=False, default=str).encode(), "application/json")

        def log_message(self, *args) -> None:
            pass

    print(f"Open http://localhost:{port} (Ctrl+C to stop)")
    try:
        HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
