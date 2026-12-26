"""Pods at RunPod, which are billed by the hour: https://api.runpod.io/v2.

Two things keep a pod from running for longer than it is used. It is terminated when the block
that created it ends, however it ends. And it is created with `stopAt`, for the case that the
laptop disappears. `stopAt` stops a pod but does not terminate it, and a stopped pod can still be
billed for its disk, so terminate it with `cli.py down`.

Pods are named `obelisk-bench-...`, and the tool refuses to terminate any other.
"""

from __future__ import annotations

import json
import os
import signal
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from harness.gpu import GpuProfile, load_profiles

from .remote import SshAddress

API = "https://api.runpod.io/v2"
POD_PREFIX = "obelisk-bench-"


@dataclass(frozen=True)
class PodConfig:
    """configs/runpod.toml."""

    gpu: str
    image: str
    cloud: str
    disk_gb: int
    max_hours: float
    ssh_key: str

    @classmethod
    def load(cls, path: Path) -> PodConfig:
        return cls(**tomllib.loads(path.read_text()))

    @property
    def key_path(self) -> Path:
        return Path(self.ssh_key).expanduser()

    def request(self, profile: GpuProfile, now: datetime) -> dict:
        """The request that creates the pod. Its `env` may hold a token: see `redacted`."""
        env = {"PUBLIC_KEY": self.key_path.with_suffix(".pub").read_text().strip()}
        if token := os.environ.get("HF_TOKEN"):
            env["HF_TOKEN"] = token
        return {
            "name": f"{POD_PREFIX}{now:%Y%m%d-%H%M%S}",
            "image": self.image,
            "gpu": {"id": profile.name, "count": 1, "minCudaVersion": profile.min_cuda},
            "cloud": self.cloud,
            "disk": self.disk_gb,
            "ports": ["22/tcp"],
            "env": env,
            "stopAt": f"{now + timedelta(hours=self.max_hours):%Y-%m-%dT%H:%M:%SZ}",
        }


def redacted(request: dict) -> dict:
    """A pod request that can be printed."""
    return {**request, "env": dict.fromkeys(request["env"], "<set>")}


class RunPod:
    """The part of RunPod's REST API that the benchmark uses."""

    def __init__(self, key: str) -> None:
        self._key = key

    @classmethod
    def from_environment(cls) -> RunPod:
        """Takes the key from RUNPOD_API_KEY or from what `runpodctl config` stored."""
        key = os.environ.get("RUNPOD_API_KEY")
        stored = Path("~/.runpod/config.toml").expanduser()
        if not key and stored.exists():
            config = tomllib.loads(stored.read_text())
            key = config.get("apikey") or config.get("default", {}).get("api_key")
        if not key:
            raise SystemExit(
                "set RUNPOD_API_KEY, or store a key with `runpodctl config`"
            )
        return cls(key)

    def _call(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict, dict | list]:
        request = urllib.request.Request(
            API + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read()
            return (
                response.status,
                dict(response.headers),
                json.loads(raw) if raw else {},
            )

    def gpu_types(self) -> list[dict]:
        _, _, data = self._call("GET", "/catalog/gpus")
        return (
            data
            if isinstance(data, list)
            else data.get("gpus") or data.get("data") or []
        )

    def create(self, request: dict) -> str:
        """Creates a pod and returns its id."""
        try:
            status, headers, data = self._call("POST", "/pods", request)
        except urllib.error.HTTPError as error:
            message = error.read().decode(errors="replace")[:1000]
            for value in request[
                "env"
            ].values():  # in case the answer repeats the request
                message = message.replace(value, "<set>")
            raise SystemExit(
                f"RunPod refuses the pod: HTTP {error.code}: {message}"
            ) from error
        if isinstance(data, dict) and data.get("id"):
            return data["id"]
        if status == 202 and headers.get("Location"):  # queued for capacity
            return headers["Location"].rstrip("/").rsplit("/", 1)[-1]
        # Not the body: it may repeat the environment, and with it the token.
        raise SystemExit(
            f"unexpected answer {status} without a pod id: check the pods in RunPod's console"
        )

    def pod(self, pod_id: str) -> dict:
        data = self._call("GET", f"/pods/{pod_id}")[2]
        assert isinstance(data, dict)
        return data

    def terminate(self, pod_id: str) -> None:
        """Terminates a pod, trying for a while: giving up would leave it billing."""
        for attempt in range(6):
            try:
                self._call("DELETE", f"/pods/{pod_id}")
                return
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return  # gone already
                reason = f"HTTP {error.code}"
            except OSError as error:
                reason = str(error)
            log(f"cannot terminate {pod_id} yet ({reason})")
            time.sleep(5 * 2**attempt)
        raise SystemExit(
            f"POD {pod_id} IS STILL RUNNING AND BILLED: terminate it in RunPod's console"
        )

    def terminate_own(self, pod_id: str) -> None:
        """Terminates a pod by id, if this tool created it."""
        try:
            name = str(self.pod(pod_id).get("name"))
        except urllib.error.HTTPError as error:
            raise SystemExit(
                f"cannot look up pod {pod_id}: HTTP {error.code}"
            ) from error
        if not name.startswith(POD_PREFIX):
            raise SystemExit(
                f"pod {pod_id} is called {name!r}: this tool did not create it and leaves it alone"
            )
        self.terminate(pod_id)

    def wait_for_ssh(
        self, pod_id: str, key: Path, timeout_s: float = 1200
    ) -> SshAddress:
        """Waits until the pod runs and returns its direct address.

        RunPod's ssh proxy carries no stdin, which `RemoteMachine.upload` needs.
        """
        deadline, last = time.monotonic() + timeout_s, None
        while time.monotonic() < deadline:
            try:
                pod = self.pod(pod_id)
            except (
                OSError
            ) as error:  # includes HTTPError; one failed poll is no reason to give up
                log(f"cannot read the state of pod {pod_id}: {error}")
                pod = {}
            status = pod.get("status", last)
            if status != last:
                log(f"pod {pod_id}: {status}")
                last = status
            if status in ("ERROR", "TERMINATED", "EXITED"):
                raise SystemExit(f"pod {pod_id} entered {status}")
            direct = (pod.get("ssh") or {}).get("direct")
            if status == "RUNNING" and direct:
                return SshAddress(f"root@{direct['host']}", int(direct["port"]), key)
            time.sleep(5)
        raise SystemExit(f"pod {pod_id} has no ssh address after {timeout_s:.0f}s")


@contextmanager
def new_pod(api: RunPod, request: dict, *, keep: bool) -> Iterator[str]:
    """Creates a pod for the length of a `with` block. It is terminated however the block ends,
    unless `keep`."""

    def interrupt(*_: object) -> None:
        raise SystemExit("interrupted")

    # By default these signals end Python without running `finally`.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)

    pod_id = api.create(request)
    started = time.monotonic()
    try:
        log(
            f"created pod {pod_id} ({request['gpu']['id']}), stops by itself at {request['stopAt']}"
        )
        yield pod_id
    finally:
        if keep:
            log(
                f"pod {pod_id} is kept and billed. Terminate it with: bench/cli.py down {pod_id}"
            )
        else:
            api.terminate(pod_id)
            log(
                f"terminated pod {pod_id} after {(time.monotonic() - started) / 60:.1f} min"
            )


def check_catalog(api: RunPod, profile: GpuProfile) -> None:
    """Fails if RunPod does not know the GPU, before a pod is created."""
    ids = [gpu.get("id") for gpu in api.gpu_types()]
    if ids and profile.name not in ids:
        known = sorted(p.profile for p in load_profiles().values() if p.name in ids)
        raise SystemExit(
            f"RunPod has no GPU {profile.name!r}. Profiles it has: {known}"
        )


def log(message: str) -> None:
    """Prints a line about what the tool does, as opposed to what the machine prints."""
    print(f"[bench {time.strftime('%H:%M:%S')}] {message}", flush=True)
