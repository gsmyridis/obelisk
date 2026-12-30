import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from harness.config import CONFIGS, EngineCatalog, Workload


class ConfigTests(unittest.TestCase):
    def test_the_workloads_run_on_their_engines(self) -> None:
        catalog = EngineCatalog.load(CONFIGS / "engines.toml")
        for path in (CONFIGS / "workloads").glob("*.toml"):
            workload = Workload.load(path)
            for engine in catalog.select(workload.engines):
                engine.check_workload(workload)

    def test_mixed_lengths(self) -> None:
        """A comparison with equal lengths only makes sense if there are as many tokens."""
        workload = Workload.load(CONFIGS / "workloads" / "mixed.toml")
        lengths = workload.prompt_lengths(16, 960)
        self.assertEqual((len(lengths), sum(lengths)), (16, 16 * 960))
        self.assertEqual(workload.longest_sequence, max(lengths) + workload.decode_len)
        for changed in ({"batch_sizes": [1]}, {"prompt_lens": [1000]}):
            with self.subTest(changed), self.assertRaisesRegex(SystemExit, "multiples"):
                replace(workload, **changed)
        torch = EngineCatalog.load(CONFIGS / "engines.toml").engines["torch-eager"]
        with self.assertRaisesRegex(SystemExit, "one length"):
            torch.check_workload(workload)

    def test_mpk_rejects_a_workload_that_it_cannot_run(self) -> None:
        workload = Workload.load(CONFIGS / "workloads" / "decode.toml")
        mpk = EngineCatalog.load(CONFIGS / "engines.toml").engines["mpk"]
        for changed in (
            {"batch_sizes": [2]},
            {"models": ["meta-llama/Llama-3.2-1B-Instruct"]},
            {"decode_len": 5000, "max_model_len": 8192},
        ):
            with self.subTest(changed), self.assertRaisesRegex(SystemExit, "mpk"):
                mpk.check_workload(replace(workload, **changed))

    def test_megakittens_rejects_a_workload_that_it_cannot_run(self) -> None:
        workload = replace(
            Workload.load(CONFIGS / "workloads" / "single.toml"),
            models=["meta-llama/Llama-3.2-1B-Instruct"],
        )
        engine = EngineCatalog.load(CONFIGS / "engines.toml").engines["megakittens"]
        engine.check_workload(workload)
        for changed in (
            {"batch_sizes": [1, 4]},
            {"models": ["meta-llama/Llama-3.2-3B-Instruct"]},
        ):
            with (
                self.subTest(changed),
                self.assertRaisesRegex(SystemExit, "megakittens"),
            ):
                engine.check_workload(replace(workload, **changed))

    def test_obelisk_is_not_timed_beyond_what_is_checked(self) -> None:
        workload = Workload.load(CONFIGS / "workloads" / "context.toml")
        obelisk = EngineCatalog.load(CONFIGS / "engines.toml").engines["obelisk"]
        with self.assertRaisesRegex(SystemExit, "REFERENCE_LEN"):
            obelisk.check_workload(replace(workload, prompt_lens=[3500]))

    def test_mistakes_in_an_engine(self) -> None:
        for toml, message in (
            ('[engines.a]\nkind = "vllm"', "kind must be"),
            ('[engines.a]\nkind = "openai_server"', "command"),
            (
                '[engines.a]\nkind = "huggingface"\ncompile = true\nrepeats = 3',
                "repeats",
            ),
            (
                "".join(
                    f'[engines.{name}]\nkind = "huggingface"\ncompile = true\n'
                    f'env = "e"\npackages = ["{name}"]\n'
                    for name in "ab"
                ),
                "different packages",
            ),
        ):
            with (
                self.subTest(message),
                tempfile.NamedTemporaryFile("w", suffix=".toml") as f,
            ):
                f.write('python = "3.12"\n' + toml)
                f.flush()
                with self.assertRaisesRegex(SystemExit, message):
                    EngineCatalog.load(Path(f.name))
