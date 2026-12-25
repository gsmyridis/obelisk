#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Run the decode benchmark on a RunPod GPU pod, fetch the results, terminate the pod.

    uv run bench/launch_runpod.py gpus                      # list GPU type ids
    uv run bench/launch_runpod.py run [--dry-run] [--keep-pod] [--config ...]
                                      [--backends vllm sglang] [--models Qwen/Qwen3-1.7B]
    uv run bench/launch_runpod.py down POD_ID               # terminate a kept pod

Needs RUNPOD_API_KEY, or the key that `runpodctl config` stored (HF_TOKEN optional,
forwarded for gated models).

Flow: compile the megakernels here if Obelisk is benchmarked -> create pod (REST v2)
-> wait for direct SSH -> upload bench/ as a tarball over ssh
-> start remote/run.sh under nohup -> tail its log until ./DONE appears -> download
results/<run-id> -> terminate. The pod is terminated in `finally`, and is also created
with `stopAt` (now + pod.max_hours) so a crashed laptop can't leave an H100 billing.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

from harness.config import Config
from harness.config import load as load_config

API = "https://api.runpod.io/v2"
BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
ARTIFACTS = BENCH / "artifacts"  # megakernels emitted for this run
REMOTE = "/root/obelisk-bench"
UPLOAD = ("harness", "remote", "configs", "artifacts")  # what the pod needs; never results/ or envs/
PACKAGE = "obelisk"  # the engine and the Mojo runtime; the compiler stays here


# ── RunPod REST v2 ──────────────────────────────────────────────────────────
class RunPod:
    def __init__(self, key: str):
        self.key = key

    def call(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict, dict]:
        req = urllib.request.Request(
            API + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                return r.status, dict(r.headers), json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            raise SystemExit(f"RunPod {method} {path}: HTTP {e.code}: {e.read().decode(errors='replace')}") from e

    def gpu_types(self) -> list[dict]:
        _, _, data = self.call("GET", "/catalog/gpus")
        return data if isinstance(data, list) else data.get("gpus") or data.get("data") or []

    def create(self, body: dict) -> str:
        status, headers, data = self.call("POST", "/pods", body)
        if data.get("id"):
            return data["id"]
        if status == 202 and headers.get("Location"):  # queued for capacity
            return headers["Location"].rstrip("/").rsplit("/", 1)[-1]
        raise SystemExit(f"unexpected create response {status}: {data}")

    def get(self, pod_id: str) -> dict:
        return self.call("GET", f"/pods/{pod_id}")[2]

    def terminate(self, pod_id: str) -> None:
        self.call("DELETE", f"/pods/{pod_id}")


# ── SSH (direct TCP; the ssh.runpod.io proxy can't carry stdin/scp) ─────────
class Ssh:
    def __init__(self, host: str, port: int, key: Path, known_hosts: Path):
        self.base = [
            "ssh", "-i", str(key), "-p", str(port),
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30",
            # Trust-on-first-use per pod: a fresh known_hosts file for every run, since
            # pod IPs/ports get recycled with new host keys.
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known_hosts}",
            f"root@{host}",
        ]
        self.pretty = f"ssh -i {key} -p {port} root@{host}"

    def run(self, cmd: str, *, input: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run([*self.base, cmd], input=input, capture_output=True, check=check)

    def wait_ready(self, timeout_s: int = 600) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.run("true", check=False).returncode == 0:
                return
            time.sleep(5)
        raise SystemExit(f"sshd never came up: {self.pretty}")


def wait_for_ssh_endpoint(api: RunPod, pod_id: str, timeout_s: int = 1200) -> tuple[str, int]:
    deadline, last = time.monotonic() + timeout_s, None
    while time.monotonic() < deadline:
        pod = api.get(pod_id)
        status = pod.get("status")
        if status != last:
            log(f"pod {pod_id}: {status}")
            last = status
        if status in ("ERROR", "TERMINATED", "EXITED"):
            raise SystemExit(f"pod entered {status}: {json.dumps(pod, indent=2)}")
        direct = (pod.get("ssh") or {}).get("direct")
        if status == "RUNNING" and direct:
            return direct["host"], int(direct["port"])
        time.sleep(5)
    raise SystemExit("timed out waiting for the pod's SSH endpoint")


# ── steps ───────────────────────────────────────────────────────────────────
def skip_caches(entry: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if "__pycache__" in entry.name or "__mojocache__" in entry.name else entry


def upload(ssh: Ssh) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in UPLOAD:
            if not (BENCH / name).exists():
                continue  # no artifacts without Obelisk
            tar.add(BENCH / name, arcname=name, filter=skip_caches)
        tar.add(REPO / PACKAGE, arcname=PACKAGE, filter=skip_caches)
    # Replace code dirs, keep envs/ and results/ so a kept pod re-runs fast.
    dirs = " ".join(f"{REMOTE}/{d}" for d in (*UPLOAD, PACKAGE))
    ssh.run(f"mkdir -p {REMOTE} && rm -rf {dirs} && tar xzf - -C {REMOTE}", input=buf.getvalue())
    log(f"uploaded {len(buf.getvalue()) / 1e3:.0f} KB")


def follow(ssh: Ssh, poll_s: int = 15) -> int:
    """Stream the remote log until DONE appears; return the remote exit status."""
    offset, failures = 0, 0
    while True:
        r = ssh.run(f"tail -c +{offset + 1} {REMOTE}/run.log 2>/dev/null; "
                    f"echo; echo __DONE__:$(cat {REMOTE}/DONE 2>/dev/null)", check=False)
        if r.returncode != 0:
            failures += 1
            if failures > 20:
                raise SystemExit("lost SSH to the pod")
            time.sleep(poll_s)
            continue
        failures = 0
        # Output is LOG + "\n" (the bare echo) + "__DONE__:<status>\n"; the separator
        # below consumes the echo's newline, so `body` is exactly the new log bytes.
        body, _, marker = r.stdout.rpartition(b"\n__DONE__:")
        if body:
            sys.stdout.write(body.decode(errors="replace"))
            sys.stdout.flush()
            offset += len(body)
        done = marker.strip()
        if done:
            return int(done)
        time.sleep(poll_s)


def fetch(ssh: Ssh, run_id: str) -> Path:
    dest = BENCH / "results"
    dest.mkdir(exist_ok=True)
    r = ssh.run(f"cd {REMOTE} && cp run.log results/{run_id}/ 2>/dev/null; "
                f"tar czf - -C {REMOTE}/results {run_id}", check=False)
    if r.returncode != 0 or not r.stdout:
        log(f"no results to fetch ({r.stderr.decode(errors='replace').strip()})")
        return dest / run_id
    with tarfile.open(fileobj=io.BytesIO(r.stdout), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")  # rejects absolute paths / .. escapes
    return dest / run_id


def emit_obelisk(cfg: Config, args: argparse.Namespace) -> None:
    """Compiles the megakernels this run needs into ARTIFACTS. Fails before anything is billed."""
    selected = [b for b in cfg.select(args.backends) if b.kind == "obelisk"]
    if not selected:
        return
    shutil.rmtree(ARTIFACTS, ignore_errors=True)
    if not any(name in cfg.pod["gpu"] for name in ("H100", "H200")):
        raise SystemExit(f"Obelisk only targets Hopper (sm_90a), and pod.gpu is {cfg.pod['gpu']!r}")
    lock = (REPO / "pixi.lock").read_text()
    for b in selected:
        for package in b.packages:
            name, _, version = package.partition("==")
            if version and f"/{name}-{version}-" not in lock:
                raise SystemExit(f"backend {b.name!r} pins {package}, which is not what pixi.lock has")
    subprocess.run(["cargo", "build", "-p", "obelisk-py"], cwd=REPO, check=True)
    subprocess.run(
        ["pixi", "run", "python", str(BENCH / "obelisk_emit.py"),
         "--models", *(args.models or cfg.workload.models),
         "--batches", *map(str, cfg.workload.batch_sizes),
         "--max-seq-len", str(cfg.workload.max_model_len), "--out", str(ARTIFACTS)],
        cwd=REPO, check=True,
    )


# ── commands ────────────────────────────────────────────────────────────────
def cmd_run(args: argparse.Namespace) -> None:
    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    pod_cfg = cfg.pod
    key_path = Path(pod_cfg.get("ssh_key", "~/.ssh/id_ed25519")).expanduser()
    pub = key_path.with_suffix(".pub").read_text().strip()
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    env = {"PUBLIC_KEY": pub}
    if os.environ.get("HF_TOKEN"):
        env["HF_TOKEN"] = os.environ["HF_TOKEN"]
    gpu = {"id": pod_cfg["gpu"], "count": 1}
    if pod_cfg.get("min_cuda_version"):
        gpu["minCudaVersion"] = pod_cfg["min_cuda_version"]
    body = {
        "name": f"obelisk-bench-{run_id}",
        "image": pod_cfg["image"],
        "gpu": gpu,
        "cloud": pod_cfg.get("cloud", "SECURE"),
        "disk": int(pod_cfg.get("disk_gb", 200)),
        "ports": ["22/tcp"],
        "env": env,
        "stopAt": (datetime.now(UTC) + timedelta(hours=float(pod_cfg.get("max_hours", 3))))
        .isoformat(timespec="seconds").replace("+00:00", "Z"),
    }

    filters = []
    if args.backends:
        filters += ["--backends", *args.backends]
    if args.models:
        filters += ["--models", *args.models]
    remote_config = f"configs/{config_path.name}"
    # `;`, not `&&`: with `&&` the shell backgrounds the whole list and keeps the ssh channel open.
    start = (f"cd {REMOTE}; nohup bash remote/run.sh {shlex.quote(remote_config)} {run_id} "
             f"{shlex.join(filters)} > run.log 2>&1 < /dev/null &")

    if not args.dry_run:
        require_key()
    emit_obelisk(cfg, args)

    if args.dry_run:
        shown = {**body, "env": {k: (v[:24] + "…") for k, v in env.items()}}
        print("POST", API + "/pods")
        print(json.dumps(shown, indent=2))
        print("\nremote:", start)
        return

    api = RunPod(require_key())
    ids = [g.get("id") for g in api.gpu_types()]
    if ids and pod_cfg["gpu"] not in ids:
        raise SystemExit(f"GPU id {pod_cfg['gpu']!r} not in catalog. H100-class ids: "
                         f"{[i for i in ids if i and 'H100' in i] or ids}")

    pod_id = api.create(body)
    log(f"created pod {pod_id} ({pod_cfg['gpu']}), auto-stop at {body['stopAt']}")
    t0 = time.monotonic()
    try:
        host, port = wait_for_ssh_endpoint(api, pod_id)
        with tempfile.TemporaryDirectory() as tmp:
            ssh = Ssh(host, port, key_path, Path(tmp) / "known_hosts")
            ssh.wait_ready()
            log(f"ssh up: {ssh.pretty}")
            upload(ssh)
            ssh.run(start)
            status = follow(ssh)
            run_dir = fetch(ssh, run_id)
            log(f"remote exit status {status}; results in {run_dir.relative_to(BENCH.parent)}")
            if args.keep_pod:
                log(f"pod kept: {ssh.pretty}\n  terminate with: uv run bench/launch_runpod.py down {pod_id}")
    finally:
        if not args.keep_pod:
            api.terminate(pod_id)
            log(f"terminated pod {pod_id} after {(time.monotonic() - t0) / 60:.1f} min")


def cmd_gpus(_: argparse.Namespace) -> None:
    for g in RunPod(require_key()).gpu_types():
        print(json.dumps(g))


def cmd_down(args: argparse.Namespace) -> None:
    RunPod(require_key()).terminate(args.pod_id)
    log(f"terminated {args.pod_id}")


def require_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY")
    stored = Path("~/.runpod/config.toml").expanduser()
    if not key and stored.exists():
        cfg = tomllib.loads(stored.read_text())
        key = cfg.get("apikey") or cfg.get("default", {}).get("api_key")
    if not key:
        raise SystemExit("set RUNPOD_API_KEY, or store a key with `runpodctl config`")
    return key


def log(msg: str) -> None:
    print(f"[launch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", default=str(BENCH / "configs" / "decode.toml"))
    run.add_argument("--backends", nargs="*")
    run.add_argument("--models", nargs="*")
    run.add_argument("--keep-pod", action="store_true", help="don't terminate (debugging); stopAt still applies")
    run.add_argument("--dry-run", action="store_true", help="print the pod request and remote command only")
    run.set_defaults(fn=cmd_run)
    sub.add_parser("gpus").set_defaults(fn=cmd_gpus)
    down = sub.add_parser("down")
    down.add_argument("pod_id")
    down.set_defaults(fn=cmd_down)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
