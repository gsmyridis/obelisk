"""A GPU machine reached over ssh: commands, detached jobs and file transfer.

Everything the benchmark puts on the machine is under $BENCH_DIR (~/obelisk-bench), except the
HuggingFace and uv caches. Commands run in bash in that directory with the variables of `PRELUDE`.

Work that takes minutes runs as a detached job, which survives a lost connection. Its output goes
to a log that the laptop follows, and its exit status to a file.
"""

from __future__ import annotations

import codecs
import io
import shlex
import subprocess
import tarfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

# ~/.local/bin comes first, because that is where a current uv is installed.
# sshd does not hand on the environment that a container was started with, and a pod gets HF_TOKEN
# there. It is read from the first process, so that the token never appears in a command line.
PRELUDE = """\
export BENCH_DIR="${BENCH_DIR:-$HOME/obelisk-bench}"
export HF_HOME="${HF_HOME:-$HOME/hf}" HF_HUB_ENABLE_HF_TRANSFER=0
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export PATH="$HOME/.local/bin:$PATH"
if [ "$(id -u)" = 0 ]; then export SUDO=; else export SUDO="sudo -n"; fi
if [ -z "${HF_TOKEN:-}" ] && [ -r /proc/1/environ ]; then
  HF_TOKEN=$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p')
  if [ -n "$HF_TOKEN" ]; then export HF_TOKEN; else unset HF_TOKEN; fi
fi
if [ -d "$BENCH_DIR" ]; then cd "$BENCH_DIR"; fi
"""


SOCKETS = Path("~/.ssh").expanduser()
"""Where ssh keeps the sockets of shared connections. Not in $TMPDIR: the path of a socket may have
104 characters on macOS, and with ssh's hash of the address that directory exceeds it."""


@dataclass(frozen=True)
class SshAddress:
    """Where to connect. Without a key, ssh's own configuration decides."""

    destination: str
    port: int = 22
    key: Path | None = None

    @classmethod
    def parse(cls, text: str, key: Path | None = None) -> SshAddress:
        """Reads `[user@]host[:port]`."""
        destination, _, port = text.partition(":")
        if (
            not destination
            or destination.startswith("-")
            or (port and not port.isdigit())
        ):
            raise SystemExit(f"{text!r} is not [user@]host[:port]")
        return cls(destination, int(port or 22), key)

    def command(self, *options: str) -> list[str]:
        key = ["-i", str(self.key)] if self.key else []
        return ["ssh", *key, "-p", str(self.port), *options, self.destination]


class RemoteMachine:
    """Runs scripts on a machine through `shell`, a command that takes a bash script as its last
    argument."""

    def __init__(self, shell: Sequence[str], name: str) -> None:
        self._shell = list(shell)
        self.name = name

    @classmethod
    def over_ssh(
        cls, address: SshAddress, known_hosts: Path | None = None
    ) -> RemoteMachine:
        """Args:
        address: The machine.
        known_hosts: A file that starts empty, for a machine whose address was used by others
            before, such as a pod. Its host key is then trusted on first use. Without it, the
            key must be known to ssh already.
        """
        SOCKETS.mkdir(mode=0o700, parents=True, exist_ok=True)
        options = [
            # Every command is an ssh of its own. Sharing one connection saves the handshake,
            # which over a few dozen commands is most of the time of a run without installations.
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={SOCKETS}/bench-%C",
            "-o",
            "ControlPersist=60",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=30",
        ]
        if known_hosts is not None:
            options += [
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                f"UserKnownHostsFile={known_hosts}",
            ]
        return cls(address.command(*options), shlex.join(address.command()))

    # ── commands ────────────────────────────────────────────────────────────

    def run(
        self, script: str, *, input: bytes | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        """Runs a bash script and returns its result, whatever its exit status."""
        # Quoted once more, because sshd passes the command to the user's login shell.
        command = f"bash -c {shlex.quote(PRELUDE + script)}"
        return subprocess.run(
            [*self._shell, command], input=input, capture_output=True, check=False
        )

    def wait_until_reachable(self, timeout_s: float) -> None:
        """Waits for sshd. ssh itself exits with 255 when it cannot connect."""
        deadline = time.monotonic() + timeout_s
        while (done := self.run("true")).returncode != 0:
            if time.monotonic() >= deadline:
                raise SystemExit(f"cannot connect: {self.name}\n{_error(done)}")
            time.sleep(5)

    # ── jobs ────────────────────────────────────────────────────────────────

    def run_job(
        self,
        script: str,
        log: str,
        *,
        on_output: Callable[[str], None],
        longest_pause_s: float = 15,
    ) -> int:
        """Runs a script detached, follows its output, and returns its exit status.

        Args:
            script: A bash script.
            log: The file for its output, relative to the benchmark's directory.
            on_output: Takes the output, in pieces that can end anywhere.
            longest_pause_s: The pause between two looks at the log grows up to this.
        """
        status, pid = f"{log}.status", f"{log}.pid"
        # `;` before nohup, not `&&`: the shell would put the whole list in the background and
        # keep the ssh channel open.
        started = self.run(
            f"mkdir -p {shlex.quote(str(Path(log).parent))}; rm -f {shlex.quote(status)}; "
            f"nohup bash -c {shlex.quote(f'({script}\n); echo $? > {shlex.quote(status)}')} "
            f"> {shlex.quote(log)} 2>&1 < /dev/null & echo $! > {shlex.quote(pid)}"
        )
        if started.returncode != 0:
            raise SystemExit(f"cannot start a job on {self.name}: {_error(started)}")
        return self._follow(log, status, pid, on_output, longest_pause_s)

    def _follow(
        self,
        log: str,
        status: str,
        pid: str,
        on_output: Callable[[str], None],
        longest_pause_s: float,
    ) -> int:
        offset, failures, pause_s = 0, 0, 0.2
        # A look at the log can end in the middle of a character.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            # In this order: a job that is seen dead has written its status, and one that has
            # written its status has written its whole log.
            done = self.run(
                # A container may never reap a dead process, which kill -0 still finds.
                f"pid=$(cat {shlex.quote(pid)}); alive=0; "
                "kill -0 $pid 2>/dev/null && ! grep -qs '^State:.*Z' /proc/$pid/status && alive=1; "
                f'echo "$alive $(cat {shlex.quote(status)} 2>/dev/null)"; '
                f"tail -c +{offset + 1} {shlex.quote(log)}"
            )
            if done.returncode != 0:
                failures += 1
                if failures > 20:
                    raise SystemExit(
                        f"lost the connection to {self.name}; the job goes on, its log is {log}"
                    )
                time.sleep(15)
                continue
            failures = 0
            state, _, output = done.stdout.partition(b"\n")
            offset += len(output)
            on_output(decoder.decode(output))
            alive, _, exit_status = state.decode().partition(" ")
            if exit_status:
                return int(exit_status)
            if alive == "0":
                raise SystemExit(f"the job on {self.name} was killed; its log is {log}")
            time.sleep(pause_s)
            pause_s = min(pause_s * 1.5, longest_pause_s)

    # ── files ───────────────────────────────────────────────────────────────

    def upload(self, sources: Iterable[tuple[Path, str]]) -> None:
        """Replaces files and directories in the benchmark's directory.

        Args:
            sources: What to copy, and its name there.
        """
        archive, names = io.BytesIO(), []
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            for path, name in sources:
                tar.add(path, arcname=name, filter=_without_caches)
                names.append(name)
        done = self.run(
            'set -e; mkdir -p "$BENCH_DIR"; cd "$BENCH_DIR"; '
            f"rm -rf {shlex.join(names)}; tar xzf -",
            input=archive.getvalue(),
        )
        if done.returncode != 0:
            raise SystemExit(f"upload to {self.name} failed: {_error(done)}")

    def download(self, directory: str, into: Path) -> Path:
        """Copies `directory` of the benchmark's directory to `into`, under its own name."""
        parent, name = Path(directory).parent, Path(directory).name
        done = self.run(
            f"tar czf - --exclude='*.log.status' --exclude='*.log.pid' "
            f"-C {shlex.quote(str(parent))} {shlex.quote(name)}"
        )
        if done.returncode != 0 or not done.stdout:
            raise SystemExit(f"nothing to fetch: {_error(done)}")
        into.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(done.stdout), mode="r:gz") as tar:
            tar.extractall(into, filter="data")  # rejects absolute paths and .. escapes
        return into / name


def _without_caches(entry: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(entry.name).parts
    return None if "__pycache__" in parts or "__mojocache__" in parts else entry


def _error(done: subprocess.CompletedProcess[bytes]) -> str:
    return done.stderr.decode(errors="replace").strip()
