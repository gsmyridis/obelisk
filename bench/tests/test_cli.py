"""`setup` and `run` from the command line to the fetched results, on a "GPU machine"
whose tools are stand-ins. Only ssh and real installations are missing."""

import contextlib
import io
import json
import shutil
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import cli
from harness import run as harness_run
from harness.config import CONFIGS, EngineCatalog, EngineConfig
from harness.gpu import load_profiles
from machine import components, stored_references
from machine.components import reference_stamp
from machine.remote import RemoteMachine
from machine.runpod import RunPod

from .machines import LocalMachineTestCase
from .test_runpod import FakeRunPod

STUBS = {
    "nvidia-smi": """
case "$*" in
  *=name,*) echo "NVIDIA H200, 595.1, 143771, 1980, 3201, 700.0" ;;
  *=name*) echo "NVIDIA H200" ;;
  *=memory.used*) echo "4, 1755, 3201, [N/A]" ;;
  *counters*) echo "0, 0, 0, 0" ;;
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
        self.enterContext(mock.patch.object(cli, "LOGS", self.root / "logs"))
        self.laptop = self.root / "laptop-bench"
        self.enterContext(mock.patch.object(stored_references, "LAPTOP", self.laptop))

    def cli(
        self, *argv: str, engine: str = "fake", workloads: Sequence[str] = ("smoke",)
    ) -> str:
        selection = ["--workload", *workloads, "--engines", engine]
        args = cli.parse_args([*argv, *(selection if argv[0] != "stop" else [])])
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
            {
                "log.md",
                "run.log",
                "summary.md",
                "metrics.json",
                "workload.toml",
                "engines.toml",
            },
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
        self.assertEqual(metrics["cases"][0]["peak_gpu_memory_bytes"], 4 << 20)
        self.assertEqual(metrics["cases"][0]["throttled_fraction"]["sw_power_cap"], 0)

    def test_several_workloads_run_until_an_output_is_wrong(self) -> None:
        """A wrong kernel must not go on to use a billed machine."""
        workloads = ("smoke", "quick")
        self.cli("run", "--host", "gpu", workloads=workloads)
        (run_dir,) = self.results.iterdir()
        for name in workloads:
            self.assertIn("fake", (run_dir / name / "summary.md").read_text())
        shutil.rmtree(run_dir)

        broken = [{"engine": {"name": "fake"}, "error": "wrong output"}]
        with (
            mock.patch.object(EngineConfig, "is_checked", True),
            mock.patch.object(cli, "_set_up", return_value=[]),
            mock.patch.object(cli, "load_results", return_value=broken),
            mock.patch.object(cli, "show_results"),
            self.assertRaisesRegex(SystemExit, "smoke: fake failed"),
        ):
            self.cli("run", "--host", "gpu", workloads=workloads)
        self.assertEqual(
            [p.parent.name for p in self.results.glob("*/*/summary.md")], ["smoke"]
        )

    def test_reference_tokens_outlive_the_machine(self) -> None:
        """Generating them takes minutes of every new pod. Outdated ones would let a wrong kernel
        pass, or fail a correct one."""
        model = "Qwen/Qwen3-1.7B"
        catalog = EngineCatalog.load(CONFIGS / "engines.toml")
        stamp = reference_stamp(model, catalog)

        def set_up() -> None:
            # Not every component of Obelisk can be there, for example enough memory.
            with contextlib.suppress(SystemExit):
                self.cli("setup", "--host", "gpu", engine="obelisk")

        (self.bench_dir / "reference").mkdir(parents=True)
        (self.bench_dir / stamp.tokens).write_text("tokens")
        (self.bench_dir / stamp.path).write_text(stamp.digest + "\n")
        set_up()
        self.assertTrue((self.bench_dir / "envs" / "torch").exists())
        self.assertEqual((self.laptop / stamp.tokens).read_text(), "tokens")

        shutil.rmtree(self.bench_dir)  # the next machine
        set_up()
        self.assertEqual((self.bench_dir / stamp.tokens).read_text(), "tokens")
        self.assertEqual(
            (self.bench_dir / stamp.path).read_text().strip(), stamp.digest
        )
        self.assertFalse(
            (self.bench_dir / "envs" / "torch").exists(),
            "nothing is left that needs PyTorch",
        )

        with mock.patch.object(components, "REFERENCE_LEN", 1):
            self.assertEqual(stored_references.stored_models([model], catalog), [])

    def test_a_machine_with_another_gpu_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "missing: gpu"):
            self.cli("run", "--host", "gpu", "--gpu", "h100")
        # The full log is kept, but there is no run.
        self.assertEqual([p.name for p in self.results.glob("*/*")], ["log.md"])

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
            for where in (["--host", "gpu"], ["--local"]):
                self.assertIn("--workload smoke", self.cli("run", "--dry-run", *where))
            for where, after in (
                (["--new-pod"], "terminated"),
                (["--new-pod", "--keep-pod"], "kept"),
                (["--pod", "last"], "kept"),
                (["--pod", "last", "--terminate-pod"], "terminated"),
            ):
                with self.subTest(where):
                    self.assertIn(
                        f"afterwards the pod is {after}",
                        self.cli("run", "--dry-run", *where),
                    )

    def test_megakernels_are_compiled_for_the_gpu(self) -> None:
        """One for another generation fails only after a machine is billed and set up."""
        dry_run = ("run", "--dry-run", "--local", "--gpu")
        for gpu, target in (("h200", "hopper"), ("b200", "blackwell")):
            shown = self.cli(*dry_run, gpu, engine="obelisk")
            self.assertIn(f"--target {target}", shown)
        with self.assertRaisesRegex(SystemExit, "'mpk' only runs on sm_90a"):
            self.cli(*dry_run, "b200", engine="mpk")

        # The machine of these tests has an H200.
        with (
            mock.patch.object(cli, "compile_megakernels"),
            mock.patch.object(
                cli, "_pod_config", return_value=(None, load_profiles()["b200"])
            ),
            self.assertRaisesRegex(SystemExit, "pass --gpu h200"),
        ):
            self.cli("run", "--host", "gpu", engine="obelisk")

    def test_a_kept_pod_is_used_again(self) -> None:
        """No pod is created or terminated, and the one that is used does not stop mid-run."""
        self.cli("setup", "--host", "gpu")
        pod = {
            "id": "p",
            "name": "obelisk-bench-1",
            "status": "RUNNING",
            "ssh": {"direct": {"host": "h", "port": 1}},
        }
        api = FakeRunPod({"pods": [pod]}, {"pods": [pod]}, {}, pod)
        with (
            mock.patch.object(RunPod, "from_environment", return_value=api),
            mock.patch("machine.runpod.KNOWN_HOSTS", self.root / "hosts"),
        ):
            shown = self.cli("run", "--pod", "last")
        self.assertEqual(
            api.calls, ["GET /pods", "GET /pods", "PATCH /pods/p", "GET /pods/p"]
        )
        self.assertIn("run --pod p", shown)
        self.assertRegex(shown, r"\[pod [\d:]{8}\] fake B=1: 2\.\d+ ms per token")
        # What the harness prints without marking it as a status is only in the full log.
        hidden = r"\[pod [\d:]{8}\] run \d+-\d+: GPU=NVIDIA H200"
        self.assertNotRegex(shown, hidden)
        (log,) = self.results.glob("*/log.md")
        self.assertRegex(log.read_text(), hidden)
        self.assertEqual(len(list(self.results.iterdir())), 1)

    def test_stop(self) -> None:
        """`pkill -f` must find the run, but not the shell that looks for it."""
        self.assertIn("no run was going on", self.cli("stop", "--host", "gpu"))
        # Named like the harness for pkill, which looks at the whole command line of every process.
        with subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)", "harness.worker"]
        ) as worker:
            self.assertIn("stopped the run", self.cli("stop", "--host", "gpu"))
            self.assertEqual(worker.wait(5), -signal.SIGTERM)
