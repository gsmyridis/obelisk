"""Pods at RunPod, which are billed by the hour: https://api.runpod.io/v2.

Two things keep a pod from running for longer than it is used. Unless the user keeps it, it is
terminated when the block that uses it ends, however it ends. And it always has a `stopAt`, for the
case that the laptop disappears or a kept pod is forgotten. `stopAt` stops a pod but does not
terminate it. A stopped pod has lost its disk and with it everything installed, so it is of no use
here: terminate it with `cli.py down`.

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

from .display import log
from .remote import SshAddress

API = "https://api.runpod.io/v2"
POD_PREFIX = "obelisk-bench-"
LAST = "last"
"""Stands for the id of the only pod that this tool has running."""

KNOWN_HOSTS = Path("~/.cache/obelisk-bench").expanduser()
"""A file per pod with its host key. The addresses of pods are used again with other host keys, so
those keys must not end up in the user's own known_hosts."""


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
            "stopAt": self.stop_at(now),
        }

    def stop_at(self, now: datetime) -> str:
        """When a pod that is used now stops by itself, in the notation of the API."""
        return f"{now + timedelta(hours=self.max_hours):%Y-%m-%dT%H:%M:%SZ}"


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

    def own_pods(self) -> list[dict]:
        """The pods that this tool created, newest first. Stopped ones are among them."""
        data = self._call("GET", "/pods")[2]
        pods = data if isinstance(data, list) else data.get("pods") or []
        return [
            p
            for p in pods
            if str(p.get("name")).startswith(POD_PREFIX) and p["status"] != "TERMINATED"
        ]

    def find_own(self, pod_id: str) -> dict:
        """One of the pods that this tool created.

        Args:
            pod_id: Its id, or `last` for the only one there is. With several, `last` would be a
                guess about which one to bill or terminate.
        """
        pods = self.own_pods()
        found = pods if pod_id == LAST else [p for p in pods if p["id"] == pod_id]
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            ids = ", ".join(p["id"] for p in found)
            raise SystemExit(f"there are several pods, name one of them: {ids}")
        raise SystemExit(
            "this tool has no pod at RunPod: create one with --new-pod"
            if pod_id == LAST
            else f"this tool did not create a pod {pod_id!r}, or it is gone"
        )

    def set_stop(self, pod_id: str, stop_at: str) -> None:
        """Changes when a running pod stops by itself."""
        self._call("PATCH", f"/pods/{pod_id}", {"stopAt": stop_at})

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


# =======================================================================
# A POD FOR THE LENGTH OF A COMMAND
# =======================================================================


def known_hosts(pod_id: str) -> Path:
    """The file with the host key of a pod, which is trusted on first use."""
    KNOWN_HOSTS.mkdir(parents=True, exist_ok=True)
    return KNOWN_HOSTS / f"known_hosts-{pod_id}"


@contextmanager
def new_pod(api: RunPod, request: dict, *, keep: bool) -> Iterator[str]:
    """Creates a pod for a `with` block, which `_released` ends."""
    _raise_on_signals()
    pod_id = api.create(request)
    with _released(api, pod_id, keep=keep):
        log(
            f"created pod {pod_id} ({request['gpu']['id']}), "
            f"stops by itself at {request['stopAt']}"
        )
        yield pod_id


@contextmanager
def existing_pod(
    api: RunPod, pod_id: str, *, stop_at: str, keep: bool
) -> Iterator[str]:
    """Uses a pod that was kept, and moves the time at which it stops by itself to `stop_at`."""
    pod = api.find_own(pod_id)
    if pod["status"] != "RUNNING":
        raise SystemExit(
            f"pod {pod['id']} is {pod['status']}. A stopped pod has lost its disk, so nothing "
            f"is gained by starting it. Terminate it with: bench/cli.py down {pod['id']}"
        )
    _raise_on_signals()
    api.set_stop(pod["id"], stop_at)
    with _released(api, pod["id"], keep=keep):
        log(f"using pod {pod['id']}{_price(pod)}, stops by itself at {stop_at}")
        yield pod["id"]


@contextmanager
def _released(api: RunPod, pod_id: str, *, keep: bool) -> Iterator[None]:
    """Terminates a pod however the block ends, unless `keep`."""
    try:
        yield
    finally:
        if keep:
            log(f"pod {pod_id} is kept, and billed until it is terminated")
            log(f"  use it again: bench/cli.py run --pod {pod_id}")
            log(f"  terminate it: bench/cli.py down {pod_id}")
        else:
            terminate(api, pod_id)


def terminate(api: RunPod, pod_id: str) -> None:
    """Terminates a pod and forgets its host key."""
    api.terminate(pod_id)
    known_hosts(pod_id).unlink(missing_ok=True)
    log(f"terminated pod {pod_id}")


def describe(pod: dict) -> str:
    """One line about a pod for the user."""
    stop = f", stops by itself at {pod['stopAt']}" if pod.get("stopAt") else ""
    created = pod.get("createdAt", "?")
    return f"{pod['id']}  {pod['status']}{_price(pod)}, created {created}{stop}"


def _price(pod: dict) -> str:
    return f" (${pod['cost']:.2f}/h)" if pod.get("cost") else ""


def _raise_on_signals() -> None:
    """By default these signals end Python without running `finally`."""

    def interrupt(*_: object) -> None:
        raise SystemExit("interrupted")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)


def check_catalog(api: RunPod, profile: GpuProfile) -> None:
    """Fails if RunPod does not know the GPU, before a pod is created."""
    ids = [gpu.get("id") for gpu in api.gpu_types()]
    if ids and profile.name not in ids:
        known = sorted(p.profile for p in load_profiles().values() if p.name in ids)
        raise SystemExit(
            f"RunPod has no GPU {profile.name!r}. Profiles it has: {known}"
        )
