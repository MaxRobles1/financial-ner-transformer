"""The local web demo, served with the from-scratch model only (no BETO download needed)."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def base_url():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("web_demo", ROOT / "web_demo.py")
    web_demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(web_demo)
    server = web_demo.make_server(("own",), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _post(url: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_page_lists_only_the_loaded_models(base_url) -> None:
    with urllib.request.urlopen(base_url, timeout=30) as response:
        page = response.read().decode()

    assert "<textarea" in page
    assert '"id": "own"' in page
    assert '"id": "beto"' not in page


def test_api_returns_sentences_and_entities(base_url) -> None:
    status, data = _post(f"{base_url}/api/tag", {"text": "Banxico recortó la tasa a 7.25%."})

    assert status == 200
    assert data["sentences"] == ["Banxico recortó la tasa a 7.25%."]
    found = [(e["type"], e["text"]) for e in data["results"]["own"]]
    assert ("TASA", "7.25%") in found


def test_api_rejects_a_model_that_is_not_loaded(base_url) -> None:
    status, data = _post(f"{base_url}/api/tag", {"text": "Banxico", "model": "beto"})

    assert status == 400
    assert "error" in data
