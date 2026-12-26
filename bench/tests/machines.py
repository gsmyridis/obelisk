"""A "remote" machine that is a temporary directory of this one."""

import tempfile
import unittest
from pathlib import Path

from machine.remote import RemoteMachine


class LocalMachineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.bench_dir = self.root / "obelisk-bench"
        environment = [f"HOME={self.root}", "PATH=/usr/bin:/bin:/usr/sbin:/sbin"]
        environment.append(
            "COPYFILE_DISABLE=1"
        )  # keeps the tar of macOS from adding `._` files
        self.machine = RemoteMachine(["env", "-i", *environment, "bash", "-c"], "local")
