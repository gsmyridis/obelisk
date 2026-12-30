#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["rich>=14"]
# ///
"""Sets up a GPU machine, runs the benchmark on it and fetches the results.

    bench/cli.py check   MACHINE                     what is missing there; changes nothing
    bench/cli.py setup   MACHINE                     install what is missing
    bench/cli.py run     MACHINE                     set up, benchmark, fetch the results
    bench/cli.py stop    MACHINE                     stop a run that this laptop does not follow
    bench/cli.py fetch   MACHINE RUN_ID              fetch the results of a run again
    bench/cli.py report  bench/results/RUN_ID        show the tables of a recorded run
    bench/cli.py compile                             only compile the megakernels
    bench/cli.py gpus                                list RunPod's GPUs
    bench/cli.py pods                                list the pods that this tool created
    bench/cli.py down    POD_ID|last                 terminate one of them

MACHINE is one of

    --host user@host[:port]   any machine that ssh reaches without a password
    --new-pod                 a RunPod pod created for this command (setup, run)
    --pod POD_ID|last         a pod that an earlier command kept
    --local                   this machine, which must be set up (run)

`--keep-pod` and `--terminate-pod` say what happens to the pod afterwards. By default `run`
terminates a new pod and keeps one that was kept before. See README.md.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import urllib.error
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from harness import report
from harness import run as harness_run
from harness.config import (
    BENCH_DIR,
    CONFIGS,
    EngineCatalog,
    EngineConfig,
    ObeliskOptions,
    Workload,
)
from harness.gpu import OBELISK_TARGETS, GpuProfile, load_profiles, profile_of
from harness.results import load_results
from machine import run_log, runpod, stored_references
from machine.components import (
    CheckResult,
    Component,
    check_all,
    components_for,
    install_missing,
)
from machine.display import OutputLog, log, show_results
from machine.remote import RemoteMachine, SshAddress
from machine.runpod import RunPod

REPO = BENCH_DIR.parent
ARTIFACTS = BENCH_DIR / "artifacts"
LOGS = BENCH_DIR / "logs"
"""The full logs of `check`, `setup` and `compile`. That of a run is with its results."""


# =======================================================================
# WHAT TO RUN
# =======================================================================


@dataclass(frozen=True)
class Selection:
    """The part of configs/ that the command line selects."""

    workload_name: str
    """That of the only workload, or of all of them if it is the union."""
    workload: Workload
    catalog: EngineCatalog
    engines: list[EngineConfig]
    models: list[str]

    @classmethod
    def all_of(cls, args: argparse.Namespace) -> list[Selection]:
        """What each of the workloads selects, in the order of the command line."""
        return [cls.of(args, name) for name in args.workload]

    @classmethod
    def union(cls, selections: Sequence[Selection]) -> Selection:
        """What a machine needs for all of these. Its workload is not one to run."""
        workloads = [s.workload for s in selections]
        first = selections[0]
        models = _unique(m for s in selections for m in s.models)
        return cls(
            " ".join(s.workload_name for s in selections),
            replace(
                first.workload,
                models=models,
                batch_sizes=sorted({b for w in workloads for b in w.batch_sizes}),
                max_model_len=max(w.max_model_len for w in workloads),
                mixed_lengths=False,
            ),
            first.catalog,
            list({e.name: e for s in selections for e in s.engines}.values()),
            models,
        )

    @classmethod
    def of(cls, args: argparse.Namespace, name: str) -> Selection:
        workload = Workload.load(CONFIGS / "workloads" / f"{name}.toml")
        if args.models:
            workload = replace(workload, models=args.models)
        catalog = EngineCatalog.load(CONFIGS / "engines.toml")
        engines = catalog.select(args.engines or workload.engines)
        for engine in engines:
            engine.check_workload(workload)
        return cls(name, workload, catalog, engines, workload.models)

    def check_gpu(self, profile: GpuProfile) -> None:
        for engine in self.engines:
            known = engine.architectures
            if known is not None and profile.architecture not in known:
                raise SystemExit(
                    f"engine {engine.name!r} only runs on {', '.join(known)}, "
                    f"and {profile.name} is {profile.architecture}"
                )

    def components(self, profile: GpuProfile) -> list[Component]:
        """What the machine needs, given the reference tokens that this laptop has."""
        return components_for(
            self.catalog, self.engines, self.models, profile, self.stored_references
        )

    @property
    def stored_references(self) -> list[str]:
        """The models whose reference tokens need not be generated. None if no engine is checked."""
        if not any(e.is_checked for e in self.engines):
            return []
        return stored_references.stored_models(self.models, self.catalog)

    @property
    def uses_obelisk(self) -> bool:
        return any(e.kind == "obelisk" for e in self.engines)

    @property
    def profiles(self) -> bool:
        return any(
            isinstance(e.options, ObeliskOptions) and e.options.profile
            for e in self.engines
        )

    def harness_command(self, python: str, run_id: str) -> list[str]:
        """How to run the harness, from the directory of the benchmark."""
        engines = [e.name for e in self.engines]
        return [
            *(python, "-m", "harness.run", "--run-id", run_id),
            *("--workload", self.workload_name),
            *("--engines", *engines, "--models", *self.models),
        ]

    def remote_command(self, run_id: str) -> str:
        return shlex.join(self.harness_command("envs/harness/bin/python", run_id))


def _unique(names: Iterable[str]) -> list[str]:
    """The names without repetitions, in their order."""
    return list(dict.fromkeys(names))


def compile_command(selection: Selection, profile: GpuProfile) -> list[str]:
    """How to compile the megakernels of a run. Fails if the GPU machine would build them with
    another Mojo than the one that the compiler is developed against, or if there is no target for
    its GPU."""
    selection.check_gpu(profile)
    lock = (REPO / "pixi.lock").read_text()
    for engine in selection.engines:
        for package in engine.packages if engine.kind == "obelisk" else ():
            name, _, version = package.partition("==")
            if version and f"/{name}-{version}-" not in lock:
                raise SystemExit(
                    f"engine {engine.name!r} pins {package}, which is not what pixi.lock has"
                )
    return [
        *(
            "pixi",
            "run",
            "python",
            str(BENCH_DIR / "machine" / "compile_megakernels.py"),
        ),
        *("--models", *selection.models),
        *("--batches", *map(str, selection.workload.batch_sizes)),
        *(
            "--max-seq-len",
            str(selection.workload.max_model_len),
            "--out",
            str(ARTIFACTS),
        ),
        *("--target", OBELISK_TARGETS[profile.architecture]),
        *(["--profile"] if selection.profiles else []),
    ]


def compile_megakernels(selection: Selection, profile: GpuProfile) -> None:
    """Compiles the megakernels of a run into `artifacts/`, from the working tree."""
    command = compile_command(selection, profile)
    shutil.rmtree(ARTIFACTS, ignore_errors=True)
    log("building the compiler", "cargo")
    build = ["cargo", "build", "-p", "obelisk-py"]
    _run_logged(build, "cargo", REPO, only_status=True)
    _run_logged(command, "compile", REPO)


def _run_logged(
    command: list[str], source: str, directory: Path, *, only_status: bool = False
) -> None:
    """Runs a command on the laptop and logs its output."""
    run_log.line(f"$ {shlex.join(command)}")
    with subprocess.Popen(
        command,
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    ) as process:
        assert process.stdout is not None
        output = OutputLog(source, only_status=only_status)
        for line in process.stdout:
            output.feed(line)
    output.close(failed=process.returncode != 0)
    if process.returncode != 0:
        raise SystemExit(f"{command[0]} failed with status {process.returncode}")


# =======================================================================
# WHERE TO RUN
# =======================================================================


@contextmanager
def reach_machine(args: argparse.Namespace) -> Iterator[RemoteMachine]:
    """The machine that the command line names, creating the pod if it asks for one."""
    if args.host:
        machine = RemoteMachine.over_ssh(SshAddress.parse(args.host, args.key))
        machine.wait_until_reachable(timeout_s=0)
        yield machine
        return
    api = RunPod.from_environment()
    if args.pod:
        config = runpod.PodConfig.load(CONFIGS / "runpod.toml")
        pod = runpod.existing_pod(
            api,
            args.pod,
            stop_at=config.stop_at(datetime.now(UTC)),
            keep=_keeps_pod(args),
        )
    else:
        config, profile = _pod_config(args)
        runpod.check_catalog(api, profile)
        for other in api.own_pods():
            log(f"there is already a pod, use it with --pod: {runpod.describe(other)}")
        request = config.request(profile, datetime.now(UTC))
        pod = runpod.new_pod(api, request, keep=_keeps_pod(args))
    with pod as pod_id:
        address = api.wait_for_ssh(pod_id, config.key_path)
        machine = RemoteMachine.over_ssh(address, runpod.known_hosts(pod_id))
        machine.wait_until_reachable(timeout_s=600)
        log(f"connected: {machine.name}")
        yield machine


def _keeps_pod(args: argparse.Namespace) -> bool:
    """What happens to the pod afterwards. Without an option it is left as the command found it:
    a new pod did not exist, and one that was kept did."""
    return bool(args.pod) if args.keep_pod is None else args.keep_pod


def _pod_config(args: argparse.Namespace) -> tuple[runpod.PodConfig, GpuProfile]:
    config = runpod.PodConfig.load(CONFIGS / "runpod.toml")
    return config, _profile(args.gpu or config.gpu)


def _profile(name: str) -> GpuProfile:
    profiles = load_profiles()
    if name not in profiles:
        raise SystemExit(f"no GPU profile {name!r}; known: {sorted(profiles)}")
    return profiles[name]


def expected_gpu(args: argparse.Namespace, machine: RemoteMachine) -> GpuProfile:
    """The profile to check the machine against: the one asked for, or else that of its GPU."""
    if args.gpu:
        return _profile(args.gpu)
    if args.new_pod:
        return _pod_config(args)[1]
    done = machine.run("nvidia-smi -i 0 --query-gpu=name --format=csv,noheader")
    name = done.stdout.decode(errors="replace").strip()
    profile = profile_of(name) if done.returncode == 0 else None
    if profile is None:
        found = (
            f"its GPU {name!r} has no profile in configs/gpus.toml"
            if name
            else "nvidia-smi finds no GPU"
        )
        raise SystemExit(f"{machine.name}: {found}")
    return profile


# =======================================================================
# COMMANDS
# =======================================================================


def _now() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}"


@contextmanager
def _recorded(path: Path) -> Iterator[None]:
    """Keeps the full log of a command, and says where it is however the command ends."""
    try:
        with run_log.recording(path, f"bench/cli.py {shlex.join(sys.argv[1:])}"):
            yield
    finally:
        log(f"full log: {path}")


def cmd_check(args: argparse.Namespace) -> None:
    """Prints what is missing on a machine, which it does not change."""
    selection = Selection.union(Selection.all_of(args))
    with _recorded(LOGS / f"{_now()}-check.md"), reach_machine(args) as machine:
        profile = expected_gpu(args, machine)
        selection.check_gpu(profile)
        results = check_all(machine, selection.components(profile))
        _fail_if_missing(results)


def cmd_setup(args: argparse.Namespace) -> None:
    """Installs what is missing. A pod is kept, since setting it up is all that this does."""
    selection = Selection.union(Selection.all_of(args))
    with _recorded(LOGS / f"{_now()}-setup.md"), reach_machine(args) as machine:
        _fail_if_missing(_set_up(args, selection, machine))


def _set_up(
    args: argparse.Namespace, selection: Selection, machine: RemoteMachine
) -> list[CheckResult]:
    profile = expected_gpu(args, machine)
    selection.check_gpu(profile)
    # The install scripts and the generator of the reference tokens are part of the harness.
    machine.upload([(BENCH_DIR / "harness", "harness"), (CONFIGS, "configs")])
    stored_references.upload(machine, selection.stored_references, selection.catalog)
    results = install_missing(machine, selection.components(profile))
    # Before the run, so that they are not lost with the pod if it fails.
    for model in stored_references.fetch_new(
        machine, selection.models, selection.catalog, results
    ):
        log(f"stored the reference tokens of {model} for the next machine")
    return results


def _fail_if_missing(results: Sequence[CheckResult]) -> None:
    if missing := [r.component.name for r in results if not r.ok]:
        raise SystemExit(f"missing: {', '.join(missing)}")


def cmd_run(args: argparse.Namespace) -> None:
    """Sets a machine up, benchmarks on it and fetches the results."""
    selections = Selection.all_of(args)
    run_id = _now()
    if args.dry_run:
        _dry_run(args, selections, run_id)
        return
    with _recorded(harness_run.RESULTS / run_id / "log.md"):
        _run(args, selections, run_id)


def _with_run_ids(
    selections: Sequence[Selection], run_id: str
) -> list[tuple[Selection, str]]:
    """Gives each workload its own results: with several, a directory in that of the run."""
    if len(selections) == 1:
        return [(selections[0], run_id)]
    return [(s, f"{run_id}/{s.workload_name}") for s in selections]


def _run(args: argparse.Namespace, selections: list[Selection], run_id: str) -> None:
    runs = _with_run_ids(selections, run_id)
    if args.local:
        for selection, of_workload in runs:
            # A process of its own, so that its output can be logged like that of a remote run.
            command = selection.harness_command(sys.executable, of_workload)
            run_log.section(f"Run {selection.workload_name}")
            _run_logged(command, "run", BENCH_DIR, only_status=True)
            _finish(harness_run.RESULTS / of_workload)
        return
    # Everything that can fail without a machine comes before one is billed.
    everything = Selection.union(selections)
    if args.new_pod:
        everything.check_gpu(_pod_config(args)[1])
        RunPod.from_environment()
    if args.pod:
        RunPod.from_environment().find_own(args.pod)
    if everything.uses_obelisk:
        run_log.section("Compilation on the laptop")
        # The GPU of a machine is only known after connecting, and that may bill it.
        compiled_for = _pod_config(args)[1]
        compile_megakernels(everything, compiled_for)

    run_log.section("Machine")
    with reach_machine(args) as machine:
        if everything.uses_obelisk:
            _check_compiled_for(compiled_for, expected_gpu(args, machine))
        _drop_blocked(everything, _set_up(args, everything, machine))
        if everything.uses_obelisk:
            machine.upload([(ARTIFACTS, "artifacts"), (REPO / "obelisk", "obelisk")])
        for selection, of_workload in runs:
            _run_on(args, machine, selection, of_workload)


def _run_on(
    args: argparse.Namespace, machine: RemoteMachine, selection: Selection, run_id: str
) -> None:
    """Runs one workload on a machine that is set up, and fetches its results.

    Raises:
        SystemExit: If the harness broke, or an engine that is checked failed. The workloads after
            this one do not run then: a kernel with wrong output is not worth a billed hour.
    """
    run_log.section(f"Run {selection.workload_name}")
    log(f"run {run_id}")
    try:
        output = OutputLog("host" if args.host else "pod", only_status=True)
        status = machine.run_job(
            selection.remote_command(run_id),
            f"results/{run_id}/run.log",
            on_output=output.feed,
        )
        output.close(failed=status != 0)
    except KeyboardInterrupt:
        if args.host or _keeps_pod(args):
            where = f"--host {args.host}" if args.host else "--pod last"
            log("the run goes on without this laptop")
            log(f"  stop it:           bench/cli.py stop {where}")
            log(f"  fetch its results: bench/cli.py fetch {where} {run_id}")
        raise
    into = (harness_run.RESULTS / run_id).parent
    run_dir = machine.download(f"results/{run_id}", into)
    _finish(run_dir)
    if status != 0:
        raise SystemExit(f"the run ended with status {status}")
    checked = {e.name for e in selection.engines if e.is_checked}
    failed = _unique(
        r["engine"]["name"]
        for r in load_results(run_dir)
        if r["error"] and r["engine"]["name"] in checked
    )
    if failed:
        raise SystemExit(f"{selection.workload_name}: {', '.join(failed)} failed")


def _check_compiled_for(compiled_for: GpuProfile, found: GpuProfile) -> None:
    """Fails before anything is installed for megakernels that cannot run."""
    if compiled_for.architecture != found.architecture:
        raise SystemExit(
            f"the megakernels were compiled for {compiled_for.name}, but the machine has "
            f"{found.name}: pass --gpu {found.profile}"
        )


def _finish(run_dir: Path) -> None:
    """Shows the results of a run, and adds the logs of its engines to the full log."""
    show_results(load_results(run_dir))
    run_log.section("Logs of the engines")
    for path in sorted((run_dir / "logs").glob("*.log")):
        run_log.section(path.name, 3)
        run_log.file(path)
    run_log.section("End")
    log(f"results: {run_dir}")


def _drop_blocked(selection: Selection, results: Sequence[CheckResult]) -> None:
    """Goes on if only some engines lack something: those are then recorded as failed."""
    missing = [r.component for r in results if not r.ok]
    blocked = {
        e.name
        for e in selection.engines
        if any(c.engines is None or e.name in c.engines for c in missing)
    }
    if blocked == {e.name for e in selection.engines}:
        _fail_if_missing(results)
    if blocked:
        log(f"these engines lack something and will probably fail: {sorted(blocked)}")


def _dry_run(
    args: argparse.Namespace, selections: list[Selection], run_id: str
) -> None:
    """Prints what `run` would do. Needs neither the network nor a key."""
    selection = Selection.union(selections)
    if args.local:
        print("machine: this one")
    elif args.host:
        print("machine:", shlex.join(SshAddress.parse(args.host, args.key).command()))
    elif args.pod:
        print("machine: the kept pod", args.pod)
    if (args.host or args.pod) and not args.gpu:
        print(
            "The GPU is only known after connecting; the table assumes the one in runpod.toml."
        )
    config, profile = _pod_config(args)
    selection.check_gpu(profile)
    if args.new_pod:
        print("POST", runpod.API + "/pods")
        print(
            json.dumps(
                runpod.redacted(config.request(profile, datetime.now(UTC))), indent=2
            )
        )
    if selection.uses_obelisk:
        print("\ncompile here:", shlex.join(compile_command(selection, profile)))
    if not args.local:
        print("\ncheck there, and install if missing:")
        for c in selection.components(profile):
            print(
                f"  {c.name}: {c.shown_as or c.needed}"
                + ("" if c.install else " (cannot be installed)")
            )
    if args.new_pod or args.pod:
        print("\nafterwards the pod is", "kept" if _keeps_pod(args) else "terminated")
    for of_workload, its_id in _with_run_ids(selections, run_id):
        print("\nrun:", of_workload.remote_command(its_id))


def cmd_fetch(args: argparse.Namespace) -> None:
    """Fetches the results of a run that this laptop did not wait for."""
    if not re.fullmatch(r"[\w-]+(/[\w-]+)?", args.run_id):
        raise SystemExit(f"{args.run_id!r} is not a run id")
    with reach_machine(args) as machine:
        into = (harness_run.RESULTS / args.run_id).parent
        print(machine.download(f"results/{args.run_id}", into))


def cmd_stop(args: argparse.Namespace) -> None:
    """Stops the run on a machine, which would otherwise block the next one."""
    with reach_machine(args) as machine:
        # First what starts the workers, or it would go on with the next engine. A worker stops
        # its engine when it gets the signal, and that frees the GPU. The brackets keep pkill
        # from finding the shell that runs it.
        done = machine.run(
            "none=1; pkill -f '[h]arness.run' && none=0; "
            "pkill -f '[h]arness.worker' && none=0; [ $none = 0 ] || exit 1; "
            "for _ in $(seq 60); do pgrep -f '[h]arness.worker' > /dev/null || exit 0; sleep 1; "
            "done; exit 2"
        )
    if done.returncode == 2:
        raise SystemExit("the worker was told to stop but is still running after 60 s")
    log("stopped the run" if done.returncode == 0 else "no run was going on")


def cmd_report(args: argparse.Namespace) -> None:
    """Shows the tables of a recorded run, by default without writing to it."""
    if args.write:
        report.write_report(args.run_dir)
    show_results(load_results(args.run_dir))


def cmd_compile(args: argparse.Namespace) -> None:
    """Compiles the megakernels, for example to see that they compile before a run."""
    selection = Selection.union(Selection.all_of(args))
    if not selection.uses_obelisk:
        raise SystemExit("no Obelisk engine is selected")
    with _recorded(LOGS / f"{_now()}-compile.md"):
        compile_megakernels(selection, _pod_config(args)[1])


def cmd_gpus(_: argparse.Namespace) -> None:
    """Prints RunPod's catalogue of GPUs."""
    for gpu in RunPod.from_environment().gpu_types():
        print(json.dumps(gpu))


def cmd_pods(_: argparse.Namespace) -> None:
    """Prints the pods that this tool created and that still exist."""
    for pod in RunPod.from_environment().own_pods():
        print(runpod.describe(pod))


def cmd_down(args: argparse.Namespace) -> None:
    """Terminates a pod that was kept."""
    api = RunPod.from_environment()
    runpod.terminate(api, api.find_own(args.pod_id)["id"])


# =======================================================================
# COMMAND LINE
# =======================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Reads the command line. The function of the command ends up in `function`."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument(
        "--workload",
        nargs="+",
        default=["decode"],
        help="files in configs/workloads, without .toml. They run in this order on one machine, "
        "until an engine whose output is checked fails",
    )
    selection.add_argument(
        "--engines",
        nargs="+",
        help="default: those of the workload, or every enabled one in configs/engines.toml",
    )
    selection.add_argument("--models", nargs="+", help="default: those of the workload")

    def command(
        name: str,
        function: Callable[[argparse.Namespace], None],
        help: str,
        *parents: argparse.ArgumentParser,
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help, parents=parents)
        sub.set_defaults(function=function)
        return sub

    def add_machine(
        sub: argparse.ArgumentParser, *, new_pod: bool = False, local: bool = False
    ) -> None:
        where = sub.add_mutually_exclusive_group(required=True)
        where.add_argument("--host", metavar="[USER@]HOST[:PORT]")
        where.add_argument(
            "--pod",
            metavar="POD_ID|last",
            help="a pod that was kept; `last` if there is only one",
        )
        if new_pod:
            where.add_argument(
                "--new-pod",
                action="store_true",
                help="create the pod in configs/runpod.toml",
            )
        if local:
            where.add_argument(
                "--local", action="store_true", help="this machine, as it is"
            )
        # Commands without these options leave the pod as they find it.
        sub.set_defaults(new_pod=False, local=False, keep_pod=None)
        sub.add_argument(
            "--key",
            type=Path,
            help="ssh key for --host, default ssh's own configuration",
        )
        sub.add_argument(
            "--gpu",
            help="the GPU that the machine must have, a profile in configs/gpus.toml",
        )

    add_machine(command("check", cmd_check, "report what is missing", selection))
    setup = command("setup", cmd_setup, "install what is missing", selection)
    add_machine(setup, new_pod=True)
    setup.set_defaults(keep_pod=True)
    run = command("run", cmd_run, "set up, benchmark and fetch the results", selection)
    add_machine(run, new_pod=True, local=True)
    afterwards = run.add_mutually_exclusive_group()
    afterwards.add_argument(
        "--keep-pod",
        action="store_true",
        default=None,
        help="leave the pod running for the next run; default with --pod",
    )
    afterwards.add_argument(
        "--terminate-pod",
        dest="keep_pod",
        action="store_false",
        default=None,
        help="terminate the pod when the run ends, also after an error; default with --new-pod",
    )
    run.add_argument(
        "--dry-run", action="store_true", help="only print what would be done"
    )
    fetch = command("fetch", cmd_fetch, "fetch the results of a run")
    add_machine(fetch)
    fetch.add_argument("run_id")
    add_machine(command("stop", cmd_stop, "stop a run that goes on by itself"))
    show = command("report", cmd_report, "show the tables of a recorded run")
    show.add_argument("run_dir", type=Path)
    show.add_argument(
        "--write",
        action="store_true",
        help="also write summary.md and metrics.json there",
    )
    command(
        "compile", cmd_compile, "only compile the megakernels", selection
    ).add_argument(
        "--gpu", help="the GPU to compile for, a profile in configs/gpus.toml"
    )
    command("gpus", cmd_gpus, "list RunPod's GPUs")
    command("pods", cmd_pods, "list the pods that this tool created")
    command("down", cmd_down, "terminate a pod that this tool created").add_argument(
        "pod_id", metavar="POD_ID|last"
    )
    args = parser.parse_args(argv)
    if (
        args.command == "run"
        and args.keep_pod is not None
        and not (args.new_pod or args.pod)
    ):
        parser.error("--keep-pod and --terminate-pod need --new-pod or --pod")
    return args


def main() -> None:
    """Runs one command."""
    args = parse_args()
    try:
        args.function(args)
    except urllib.error.URLError as error:
        log(f"RunPod: {error}", error=True)
        raise SystemExit(1) from error
    except SystemExit as stop:
        if not isinstance(stop.code, str):
            raise
        log(stop.code, error=True)
        raise SystemExit(1) from stop


if __name__ == "__main__":
    main()
