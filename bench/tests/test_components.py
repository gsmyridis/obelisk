import contextlib
import io
from pathlib import Path

from harness.config import CONFIGS, EngineCatalog
from harness.gpu import load_profiles
from machine.components import (
    Component,
    _stamped,
    check_all,
    components_for,
    install_missing,
)

from .machines import LocalMachineTestCase


def component(name: str, needed: str = "any", **fields) -> Component:
    return Component(name=name, needed=needed, check=f"cat {name}", **fields)


class RequirementTests(LocalMachineTestCase):
    def test_versions(self) -> None:
        for needed, found, ok in (
            (">= 0.14.0", "0.9.30", False),  # as text, 0.9 would be the larger one
            (">= 0.14.0", "0.14.1", True),
            (">= 580", "595.112.07", True),
            (">= 13.0", "13", True),
            (">= 13.0", "command failed", False),
            ("<= 1024", "4", True),
            ("<= 1024", "80000", False),
            ("== NVIDIA H200", "NVIDIA H100 PCIe", False),
            ("any", "", False),
        ):
            with self.subTest(needed=needed, found=found):
                self.assertEqual(component("x", needed).accepts(found), ok)


class InstallTests(LocalMachineTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.machine.upload([])

    def install(self, *components: Component) -> tuple[list[bool], str]:
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            results = install_missing(self.machine, components)
        return [r.ok for r in results], shown.getvalue()

    def files(self) -> set[str]:
        return {str(p.relative_to(self.root)) for p in self.root.rglob("*")}

    def test_check_changes_nothing(self) -> None:
        before = self.files()
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            check_all(
                self.machine,
                [component("a", install="touch a"), component("b", hint="buy one")],
            )
        self.assertEqual(self.files(), before)
        self.assertRegex(
            shown.getvalue(),
            r"a +any +missing +to install *\n *b +any +missing +blocked: buy one",
        )

    def test_installs_only_what_is_missing(self) -> None:
        a = component("a", ">= 2", install="echo 2.1 > a; echo ran >> count")
        self.assertRegex(self.install(a)[1], r"a +>= 2 +2\.1 +installed")
        self.assertRegex(self.install(a)[1], r"a +>= 2 +2\.1 +ready")
        self.assertEqual((self.bench_dir / "count").read_text(), "ran\n")

    def test_a_failed_install_does_not_stop_the_others(self) -> None:
        """One engine's broken package must not cost the results of the others."""
        ok, shown = self.install(
            component("a", install="exit 7"), component("b", install="echo 1 > b")
        )
        self.assertEqual(ok, [False, True])
        self.assertRegex(shown, r"a +any +missing +failed: exit status 7")

    def test_nothing_is_installed_on_an_unusable_machine(self) -> None:
        self.install(
            component("driver", hint="use another machine"),
            component("b", install="echo 1 > b"),
        )
        self.assertFalse((self.bench_dir / "b").exists())

    def test_stamps(self) -> None:
        """An interrupted or outdated installation is not taken for a finished one."""

        def stamped(inputs: str, *steps: str) -> Component:
            return _stamped(
                "venv", ["mkdir -p env", *steps], "env/.installed", inputs, "x", None
            )

        self.assertEqual(self.install(stamped("v1", "false"))[0], [False])
        self.assertEqual(self.install(stamped("v1"))[0], [True])
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            check_all(self.machine, [stamped("v2")])
        self.assertRegex(shown.getvalue(), r"venv +x +outdated +to install")


class SelectionTests(LocalMachineTestCase):
    def names(self, *engines: str, stored: tuple[str, ...] = ()) -> list[str]:
        catalog = EngineCatalog.load(CONFIGS / "engines.toml")
        found = components_for(
            catalog,
            catalog.select(list(engines)),
            ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"],
            load_profiles()["h100"],
            stored,
        )
        self.assertEqual(
            {c.name for c in found if "{" in c.needed}, set(), "unfilled placeholder"
        )
        return [c.name for c in found]

    def test_what_an_engine_needs(self) -> None:
        self.assertIn("nvcc", self.names("mpk"))
        vllm = self.names("vllm")
        self.assertNotIn("nvcc", vllm)
        self.assertNotIn("reference tokens Qwen--Qwen3-8B", vllm)

    def test_a_checked_engine_brings_the_reference_venv(self) -> None:
        """Without it there are no tokens to check against. It comes before they are generated."""
        names = self.names("obelisk", "obelisk-separate")
        self.assertEqual(
            names[-6:],
            [
                "venv obelisk",
                "venv torch",
                "checkpoint Qwen--Qwen3-1.7B",
                "reference tokens Qwen--Qwen3-1.7B",
                "checkpoint Qwen--Qwen3-8B",
                "reference tokens Qwen--Qwen3-8B",
            ],
        )

    def test_stored_tokens_replace_the_reference_venv(self) -> None:
        """Only if no other model needs it, and not if it is the venv of an engine that runs."""
        both = ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B")
        self.assertNotIn("venv torch", self.names("obelisk", stored=both))
        self.assertIn("venv torch", self.names("obelisk", stored=both[:1]))
        self.assertIn("venv torch", self.names("obelisk", "torch-eager", stored=both))


class DeclarationTests(LocalMachineTestCase):
    def test_check_commands_are_valid_bash(self) -> None:
        """Nothing else would notice a typo in these strings before a GPU is billed."""
        catalog = EngineCatalog.load(CONFIGS / "engines.toml")
        engines = catalog.select(None)
        for c in components_for(
            catalog, engines, ["Qwen/Qwen3-8B"], load_profiles()["h100"]
        ):
            for script in filter(None, (c.check, c.install)):
                with self.subTest(c.name):
                    path = Path(self.root / "script")
                    path.write_text(script)
                    self.assertEqual(self.machine.run(f"bash -n {path}").stderr, b"")
