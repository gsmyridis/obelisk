import contextlib
import io
import threading
import time
from pathlib import Path

from machine.remote import SshAddress

from .machines import LocalMachineTestCase


class JobTests(LocalMachineTestCase):
    def job(self, script: str) -> tuple[int, str]:
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            status = self.machine.run_job(script, "logs/job.log")
        return status, shown.getvalue()

    def test_output_and_status(self) -> None:
        """The quoting survives two shells, no output is lost or shown twice, and a second job
        does not see the status of the first."""
        self.machine.upload([])
        script = 'echo "it\'s $((1 + 1))"; sleep 0.5; for i in 1 2 3; do echo $i; done; exit 3'
        self.assertEqual(self.job(script), (3, "it's 2\n1\n2\n3\n"))
        self.assertEqual(self.job("sleep 0.3; echo second"), (0, "second\n"))

    def test_a_killed_job_ends_the_wait(self) -> None:
        """An out-of-memory kill leaves no status, and waiting for one would never end."""
        self.machine.upload([])

        def kill() -> None:
            pid = self.bench_dir / "logs" / "job.log.pid"
            while not (pid.exists() and pid.read_text()):
                time.sleep(0.05)
            self.machine.run(f"kill -9 {pid.read_text()}")

        threading.Thread(target=kill).start()
        with self.assertRaisesRegex(SystemExit, "killed"):
            self.job("sleep 3")


class TransferTests(LocalMachineTestCase):
    def test_upload_replaces_and_download_returns(self) -> None:
        source = self.root / "source"
        (source / "__pycache__").mkdir(parents=True)
        (source / "__pycache__" / "a.pyc").write_text("")
        (source / "new").write_text("new")
        stale, kept = (
            self.bench_dir / "code" / "stale",
            self.bench_dir / "envs" / "kept",
        )
        for path in (stale, kept):
            path.parent.mkdir(parents=True)
            path.write_text("")
        self.machine.upload([(source, "code")])
        self.assertTrue(kept.exists(), "the venvs of an earlier setup stay")
        copy = self.machine.download("code", self.root / "fetched")
        self.assertEqual([p.name for p in copy.rglob("*")], ["new"])


class AddressTests(LocalMachineTestCase):
    def test_parse(self) -> None:
        self.assertEqual(
            SshAddress.parse("root@1.2.3.4:2222"), SshAddress("root@1.2.3.4", 2222)
        )
        self.assertEqual(
            SshAddress.parse("gpu", Path("k")).command(),
            ["ssh", "-i", "k", "-p", "22", "gpu"],
        )
        # ssh would take the first as an option, which can run a local command.
        for bad in ("-oProxyCommand=x", "host:port", ":22"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                SshAddress.parse(bad)
