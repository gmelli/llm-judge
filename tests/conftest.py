"""A local stand-in for the provider APIs.

The provider tests run the real SDKs against this server, so an SDK release that
drops a parameter, or a default model that has been shut down, fails here instead
of in a user's program. Nothing leaves the machine.
"""

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

# Shut down by the provider. Requests for them fail with a 404.
RETIRED_MODELS = {
    "claude-2.1",
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
    "gpt-4",
    "gpt-4-turbo-preview",
    "gpt-3.5-turbo",
    "gemini-1.5-flash",
    "gemini-2.0-flash-exp",
}

VERDICT = {
    "category_match": True,
    "confidence": 0.9,
    "scores": {"citations": 0.8},
    "reasoning": "Cites sources.",
}


class FakeProviderAPI:
    """What the server received, and what it answers next."""

    def __init__(self):
        self.requests = []
        self.headers = []
        self.text = json.dumps(VERDICT)
        self.stop_reason = None
        self.refusal = None
        self.status = 200
        self.failures = []  # Statuses for the next requests, before the normal answers
        self.gate = None  # A threading.Barrier holds requests until enough are open
        self.delay = 0  # Seconds that each request stays open, after the gate
        self.open = self.most_open = 0
        self.lock = threading.Lock()

    def hold(self):
        """Count the open requests, and keep this one open while the gate is shut."""
        with self.lock:
            self.open += 1
            self.most_open = max(self.most_open, self.open)
        try:
            if self.gate:
                self.gate.wait()
        except threading.BrokenBarrierError:
            self.status = 400
        time.sleep(self.delay)
        with self.lock:
            self.open -= 1

    def rejection(self, path, body):
        """Return (status, message) for a request the real API would refuse."""
        if self.failures:
            return self.failures.pop(0), "passing failure"
        if self.status != 200:
            return self.status, "forced failure"
        if "model" not in body:
            return 404, f"no such path: {path}"
        if body["model"] in RETIRED_MODELS:
            return 404, f"model: {body['model']} not found"
        if path.endswith("/messages"):
            for name in ("temperature", "top_p", "top_k"):
                if name in body:
                    return 400, f"{name}: not supported"
        elif path.endswith(":generateContent"):
            return None
        elif body.get("temperature", 1) != 1:
            return 400, "temperature: only the default (1) is supported"
        elif "max_tokens" in body:
            return 400, "max_tokens: use max_completion_tokens instead"
        return None

    def answer(self, path, body):
        if path.endswith("/messages"):
            return {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                # Current Claude models think first, so text is not the first block.
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "sig"},
                    {"type": "text", "text": self.text},
                ],
                "stop_reason": self.stop_reason or "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 100},
            }
        if path.endswith(":generateContent"):
            if self.refusal:
                return {"promptFeedback": {"blockReason": self.refusal}}
            # Gemini is asked for the same verdict under other names
            text = self.text.replace("category_match", "matches_category")
            text = text.replace('"scores"', '"property_scores"')
            return {
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Let me see.", "thought": True},
                                {"text": text, "thoughtSignature": "c2ln"},
                            ],
                        },
                        "finishReason": self.stop_reason or "STOP",
                    }
                ],
                # Thinking is counted apart from the answer
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "candidatesTokenCount": 60,
                    "thoughtsTokenCount": 40,
                    "totalTokenCount": 1100,
                },
                "modelVersion": body["model"],
            }
        return {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": self.stop_reason or "stop",
                    "message": {
                        "role": "assistant",
                        "content": None if self.refusal else self.text,
                        "refusal": self.refusal,
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "total_tokens": 1100,
            },
        }


@pytest.fixture
def fake_api(monkeypatch):
    api = FakeProviderAPI()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            gemini = re.fullmatch(
                r"/v1beta/models/([^/:]+):generateContent", self.path
            )
            if gemini:
                body["model"] = gemini[1]
            api.requests.append(body)
            api.headers.append(self.headers)
            api.hold()
            rejected = api.rejection(self.path, body)
            if rejected:
                status, message = rejected
                payload = {"type": "error", "error": {"type": "e", "message": message}}
            else:
                status, payload = 200, api.answer(self.path, body)
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("x-should-retry", "false")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 128  # Many requests arrive together

    server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("OPENAI_BASE_URL", f"{url}/v1")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(name, "test-key")
    yield api
    if api.gate:
        api.gate.abort()
    server.shutdown()
    server.server_close()
