"""Local web page to tag Spanish financial text with both models, side by side.

Usage:
    python web_demo.py                  # loads both models, opens http://127.0.0.1:8000
    python web_demo.py --model own      # only the from-scratch model (no BETO needed)
    python web_demo.py --port 8001 --no-browser

Uses only the standard library HTTP server and the same `extract` function as
inference.py, so the page shows exactly what the command line prints. It listens on
127.0.0.1 only: nothing is reachable from other machines. Stop it with Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from inference import NAMES, extract, load_models, split_text

MAX_BYTES = 20_000  # a few paragraphs; longer inputs belong in inference.py with a file

PAGE = (Path(__file__).resolve().parent / "web" / "index.html").read_text(encoding="utf-8")


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "finner-demo"

    def do_GET(self) -> None:
        if self.path.split("?")[0] not in ("/", "/index.html"):
            self._send_json(404, {"error": "not found"})
            return
        models = [{"id": m, "name": NAMES[m]} for m in self.server.models]
        body = PAGE.replace("__MODELS__", json.dumps(models)).encode("utf-8")
        self._send(200, body, "text/html; charset=utf-8")

    def do_POST(self) -> None:
        if self.path != "/api/tag":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BYTES:
            self._send_json(413, {"error": "text too long for the page; use inference.py"})
            return
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            text = str(payload.get("text", "")).strip()
            choice = str(payload.get("model", "both"))
        except (json.JSONDecodeError, AttributeError):
            self._send_json(400, {"error": "expected JSON with a 'text' field"})
            return
        models = self.server.models if choice == "both" else (choice,)
        if not text or any(m not in self.server.models for m in models):
            self._send_json(400, {"error": "empty text or a model that is not loaded"})
            return
        results, ms = {}, {}
        try:
            for model in models:
                start = time.perf_counter()
                results[model] = extract(text, model)
                ms[model] = round((time.perf_counter() - start) * 1000)
        except ValueError as exc:  # e.g. a sentence longer than BETO's 512 tokens
            self._send_json(400, {"error": str(exc)})
            return
        self._send_json(200, {"sentences": split_text(text), "results": results, "ms": ms})

    def _send_json(self, status: int, data: dict) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass  # keep the terminal quiet during the demo


def make_server(models: tuple[str, ...], port: int = 8000) -> HTTPServer:
    """Load the models once and bind a server to 127.0.0.1 (port 0 = any free port)."""
    load_models(models)
    server = HTTPServer(("127.0.0.1", port), DemoHandler)
    server.models = models
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Local web demo of the financial NER models.")
    parser.add_argument("--model", choices=("own", "beto", "both"), default="both")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()

    models = ("own", "beto") if args.model == "both" else (args.model,)
    print(f"Loading {', '.join(NAMES[m] for m in models)}...", flush=True)
    try:
        load_models(models)
    except OSError:
        raise SystemExit(
            "BETO is not in the local cache: download it once with "
            "HF_HUB_OFFLINE=0 uv run python web_demo.py, or use --model own"
        ) from None
    try:
        server = make_server(models, args.port)
    except OSError:
        raise SystemExit(f"port {args.port} is busy: try --port {args.port + 1}") from None
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Ready at {url} (Ctrl-C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
