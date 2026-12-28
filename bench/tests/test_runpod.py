"""Pods cost money: these tests are about the ways to leave one running, and about secrets."""

import contextlib
import io
import json
import os
import signal
import tempfile
import unittest
import urllib.error
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

from harness.gpu import load_profiles
from machine import runpod
from machine.runpod import PodConfig, RunPod, existing_pod, new_pod, redacted


class FakeRunPod(RunPod):
    """Answers from a list instead of the network. An exception in it is raised."""

    def __init__(self, *answers) -> None:
        super().__init__("key")
        self.answers = list(answers)
        self.calls: list[str] = []

    def _call(self, method: str, path: str, body: dict | None = None):
        self.calls.append(f"{method} {path}")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return 200, {}, answer


def http_error(code: int, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("url", code, "", None, io.BytesIO(body))


def pod(pod_id: str, status: str = "RUNNING") -> dict:
    return {"id": pod_id, "name": f"obelisk-bench-{pod_id}", "status": status}


REQUEST = {"gpu": {"id": "g"}, "stopAt": "t", "env": {"HF_TOKEN": "hf_secret"}}


class PodTests(unittest.TestCase):
    def setUp(self) -> None:
        self.output = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.output))
        self.enterContext(mock.patch.object(runpod.time, "sleep"))
        hosts = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.object(runpod, "KNOWN_HOSTS", Path(hosts)))
        for sig in (signal.SIGTERM, signal.SIGHUP):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))

    def test_terminated_whatever_happens(self) -> None:
        def fail() -> None:
            raise RuntimeError

        for end in (lambda: None, fail, lambda: os.kill(os.getpid(), signal.SIGTERM)):
            api = FakeRunPod({"id": "p"}, {})
            with (
                contextlib.suppress(RuntimeError, SystemExit),
                new_pod(api, REQUEST, keep=False),
            ):
                end()
            self.assertEqual(api.calls[-1], "DELETE /pods/p")

    def test_keep(self) -> None:
        api = FakeRunPod({"id": "p"})
        with new_pod(api, REQUEST, keep=True):
            pass
        self.assertEqual(api.calls, ["POST /pods"])

    def test_terminate_retries(self) -> None:
        FakeRunPod(urllib.error.URLError("offline"), http_error(500), {}).terminate("p")
        FakeRunPod(http_error(404)).terminate("p")
        with self.assertRaisesRegex(SystemExit, "STILL RUNNING"):
            FakeRunPod(*[http_error(500)] * 6).terminate("p")

    def test_only_own_pods_are_found(self) -> None:
        """What is found may be terminated, and other pods of the account hold other work."""
        own, other = pod("a"), {**pod("b"), "name": "training"}
        self.assertEqual(FakeRunPod({"pods": [own, other]}).find_own("last"), own)
        with self.assertRaisesRegex(SystemExit, "did not create"):
            FakeRunPod({"pods": [own, other]}).find_own("b")
        with self.assertRaisesRegex(SystemExit, "several pods.*a, c"):
            FakeRunPod({"pods": [own, pod("c")]}).find_own("last")

    def test_kept_pod(self) -> None:
        for keep in (True, False):
            api = FakeRunPod({"pods": [pod("p")]}, {}, {})
            with (
                contextlib.suppress(RuntimeError),
                existing_pod(api, "p", stop_at="t", keep=keep),
            ):
                raise RuntimeError
            self.assertEqual("DELETE /pods/p" in api.calls, not keep)

    def test_a_stopped_pod_is_not_used(self) -> None:
        api = FakeRunPod({"pods": [pod("p", "EXITED")]})
        with (
            self.assertRaisesRegex(SystemExit, "lost its disk"),
            existing_pod(api, "p", stop_at="t", keep=False),
        ):
            pass

    def test_secrets_are_not_shown(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, HF_TOKEN="hf_secret"),
        ):
            (Path(tmp) / "key.pub").write_text("ssh-ed25519 AAAA")
            config = PodConfig("h100", "image", "SECURE", 200, 3.0, f"{tmp}/key")
            request = config.request(
                load_profiles()["h100"], datetime(2026, 1, 1, 23, tzinfo=UTC)
            )
        self.assertEqual(request["env"]["HF_TOKEN"], "hf_secret")
        self.assertEqual(request["stopAt"], "2026-01-02T02:00:00Z")
        self.assertNotIn("hf_secret", json.dumps(redacted(request)))
        with self.assertRaises(SystemExit) as refused:
            FakeRunPod(http_error(400, b"bad env hf_secret")).create(request)
        self.assertNotIn("hf_secret", str(refused.exception))
