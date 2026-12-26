"""The streaming client against a fake server that behaves like a real one, or badly."""

import contextlib
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from harness.engines.openai_server import CompletionClient

PAUSE_S = 0.03


def event(text: str) -> bytes:
    return b"data: " + json.dumps({"choices": [{"text": text}]}).encode() + b"\n\n"


USAGE = (
    b'data: {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 5}}\n\n'
)
DONE = b"data: [DONE]\n\n"
HALF = len(event("c")) // 2
WRITES = {
    # An event without text, two events in one write, and one cut in half by the network.
    "good": [
        event(""),
        event("a"),
        event("b") + event("cd"),
        event("c")[:HALF],
        event("c")[HALF:],
        USAGE + DONE,
    ],
    "error-event": [
        event("a"),
        b'data: {"object": "error", "message": "out of memory"}\n\n',
        DONE,
    ],
    "cut-off": [event("a"), event("b")],
}


class FakeServer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["prompt"] == "refused":
            self.send_error(500)
            return
        assert body["stream"] and body["stream_options"]["include_usage"]
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        # The client leaves after an error.
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            for write in WRITES[body["prompt"]]:
                self.wfile.write(f"{len(write):x}\r\n".encode() + write + b"\r\n")
                time.sleep(PAUSE_S)
            self.wfile.write(b"0\r\n\r\n")

    def log_message(self, *_: object) -> None:
        pass


class StreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.client = CompletionClient(f"http://127.0.0.1:{cls.server.server_port}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def stream(self, prompt: str):
        return self.client.stream({"prompt": prompt}, time.perf_counter())

    def test_arrivals(self) -> None:
        trace = self.stream("good")
        self.assertIsNone(trace.error)
        self.assertEqual((trace.prompt_tokens, trace.output_tokens), (7, 5))
        first, second, third, last = trace.arrivals_s
        self.assertGreaterEqual(
            first, PAUSE_S * 0.9, "the event without text is no output"
        )
        self.assertLess(third - second, PAUSE_S / 3, "written together")
        self.assertGreaterEqual(
            last - third, 1.9 * PAUSE_S, "an event arrives with its second half"
        )
        self.assertGreater(trace.end_s, last)

    def test_failures_are_recorded(self) -> None:
        for prompt, reason, arrivals in (
            ("error-event", "out of memory", 1),
            ("cut-off", "without [DONE]", 2),
            ("refused", "HTTP 500", 0),
        ):
            with self.subTest(prompt):
                trace = self.stream(prompt)
                self.assertIn(reason, trace.error)
                self.assertEqual(len(trace.arrivals_s), arrivals)
