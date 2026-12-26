"""`setup` and `run` from the command line to the fetched results, on a "GPU machine"
whose tools are stand-ins. Only ssh and real installations are missing."""

import contextlib
import io
import json
import sys
from pathlib import Path
from unittest import mock

import cli
from harness import run as harness_run
from machine.remote import RemoteMachine
from machine.runpod import RunPod

from .machines import LocalMachineTestCase

STUBS = {
    "nvidia-smi": """
case "$*" in
  *=name,*) echo "NVIDIA H200, 595.1, 143771, 1980, 3201, 700.0" ;;
  *=name*) echo "NVIDIA H200" ;;
  *=memory.used*) echo 4 ;;
  *=driver_version*) echo 595.1 ;;
  *) echo "| Driver Version: 595.1    CUDA Version: 13.2 |" ;;
esac""",
    "df": 'echo header; echo "disk 0 0 999999999 0% /"',
    "uv": f"""
case "$1" in
  --version) echo "uv 0.14.0 (stub)" ;;
  venv) for dir; do :; done; mkdir -p "$dir/bin"; ln -sf {sys.executable} "$dir/bin/python" ;;
esac""",
    # Stands for `hf download MODEL`.
    "uvx": 'for model; do :; done; mkdir -p "$HF_HOME/hub/models--${model//\\//--}"',
}


class CliTests(LocalMachineTestCase):
    def setUp(self) -> None:
        super().setUp()
        tools = self.root / ".local" / "bin"
        tools.mkdir(parents=True)
        for name, script in STUBS.items():
            (tools / name).write_text("#!/bin/bash\n" + script)
            (tools / name).chmod(0o755)
        self.results = self.root / "laptop"
        self.enterContext(
            mock.patch.object(RemoteMachine, "over_ssh", lambda *_: self.machine)
        )
        self.enterContext(mock.patch.object(harness_run, "RESULTS", self.results))

    def cli(self, *argv: str) -> str:
        args = cli.parse_args([*argv, "--workload", "smoke", "--engines", "fake"])
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            args.function(args)
        return shown.getvalue()

    def test_setup_then_run(self) -> None:
        with self.assertRaisesRegex(SystemExit, "missing: harness-python, checkpoint"):
            self.cli("check", "--host", "gpu")
        self.assertFalse(self.bench_dir.exists(), "`check` changes nothing")
        self.assertRegex(
            self.cli("setup", "--host", "gpu"),
            r"harness-python +>= 3\.12 +3\.\d+\.\d+ +installed",
        )
        self.assertNotIn("missing", self.cli("check", "--host", "gpu"))

        self.cli("run", "--host", "gpu")
        (run_dir,) = self.results.iterdir()
        files = {p.name for p in run_dir.iterdir()}
        self.assertLessEqual(
            {"run.log", "summary.md", "metrics.json", "workload.toml", "engines.toml"},
            files,
        )
        self.assertFalse([f for f in files if f.endswith((".status", ".pid"))])
        self.assertEqual(
            json.loads((run_dir / "system.json").read_text())["gpu"]["profile"][
                "profile"
            ],
            "h200",
        )
        (metrics,) = json.loads((run_dir / "metrics.json").read_text())
        self.assertEqual(metrics["batch_sizes"][0]["peak_gpu_memory_bytes"], 4 << 20)

    def test_a_machine_with_another_gpu_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "missing: gpu"):
            self.cli("run", "--host", "gpu", "--gpu", "h100")
        self.assertFalse(self.results.exists())

    def test_dry_run_needs_no_network(self) -> None:
        with (
            mock.patch.object(
                RunPod, "from_environment", side_effect=AssertionError("needs a key")
            ),
            mock.patch.object(
                RemoteMachine, "run", side_effect=AssertionError("connects")
            ),
            mock.patch("machine.runpod.PodConfig.key_path", self.root / "key"),
        ):
            Path(self.root / "key.pub").write_text("ssh-ed25519 AAAA")
            for where in (["--new-pod"], ["--host", "gpu"], ["--local"]):
                self.assertIn("--workload smoke", self.cli("run", "--dry-run", *where))
