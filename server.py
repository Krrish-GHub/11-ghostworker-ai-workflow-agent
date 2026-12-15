"""HTTP server for GhostWorker AI Workflow Agent."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ml_engine import GhostWorkerAgent, screen_data_url

ROOT = Path(__file__).resolve().parent
AGENT = GhostWorkerAgent()

DEFAULT_DEMO = [
    {"action": "type", "element_id": "name_input", "value": "Acme Cloud Ltd"},
    {"action": "type", "element_id": "amount_input", "value": "1450.00"},
    {"action": "click", "element_id": "approve_check", "value": ""},
    {"action": "click", "element_id": "submit_btn", "value": ""},
]

SAMPLE_BATCH = [
    {"name_input": "Northstar Robotics", "amount_input": "2400.00"},
    {"name_input": "Helios Energy", "amount_input": "980.50"},
    {"name_input": "Vanguard Logistics", "amount_input": "3120.00"},
]


class GhostWorkerHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html = (ROOT / "web" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if parsed.path == "/api/state":
            self._send_json(
                {
                    "screen_v1": screen_data_url("v1"),
                    "screen_v2": screen_data_url("v2"),
                    "learned_steps": [
                        {"action": s.action, "element_id": s.element_id, "label": s.label, "box": s.box}
                        for s in AGENT.learned_steps
                    ],
                }
            )
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        if parsed.path == "/api/observe":
            actions = data.get("actions") or DEFAULT_DEMO
            version = str(data.get("version", "v1"))
            self._send_json(AGENT.observe_demonstration(actions, ui_version=version))
            return

        if parsed.path == "/api/drift":
            version = str(data.get("version", "v2"))
            self._send_json(AGENT.detect_ui_drift(target_version=version))
            return

        if parsed.path == "/api/execute":
            records = data.get("records") or SAMPLE_BATCH
            version = str(data.get("version", "v1"))
            self._send_json(AGENT.execute_batch(records, target_version=version))
            return

        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    port = int(os.environ.get("PORT", "8011"))
    server = ThreadingHTTPServer(("127.0.0.1", port), GhostWorkerHandler)
    print(f"GhostWorker running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
