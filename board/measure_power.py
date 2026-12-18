#!/usr/bin/env python3
"""Card power of every path while all six engines execute it.

    python3 board/measure_power.py BITSTREAM_DIR WORKLOADS OUT [--only PATH,...] [--stop-at HH:MM]
        [--resume] [--seconds 45] [--settle 15] [--programs DIR] [--compile-jobs N]

Between the regions of a slice the host loads programs and inputs and executes the contraction
steps outside the regions, so an engine running one slice is not busy all the time. To measure the
card's power during execution, every path is recorded once and then replayed with all engines busy.

1. **Record.** Slice 0 runs once on the 512-PE engine (engine 0) and once on a 256-PE engine; the
   five take the paths in turn. The values are checked with expected.json, and the complete command
   stream (uploads, engine starts, downloads) goes to SCRATCH/recordings/<path>-<kind>
   (`board/run.py record`). The programs of all recordings are compiled on the host first
   (board/jobs.py, compile_programs), so a recording loads them.
2. **Replay.** Every engine replays its kind's recording back to back for --seconds (`board/run.py
   replay`).
   - The first --settle seconds are not counted.
   - The card's sensors (power, temperatures) are sampled once a second.
   - At the end, every engine replays once more and every output is compared with the recording bit
     for bit. The recordings of a path are deleted when its replay passed.

A slice of rank 31 or 32 needs the HBM of several engines (index.json names the engines that can
execute it). These paths come last, one at a time: only their engines record and replay, and the
engines that lend their HBM stay idle.

Left out are the paths with split regions, which `record` does not support, and those that
index.json marks with "power": false, of which the paper uses only the time (E2).

Output:
- OUT/<path>/record-<kind>/result.json: device times and values of the recorded slice. The kind is
  the number of PEs of the engine, 512 or 256.
- OUT/<path>/replay/: the replay's samples and check.
- OUT/summary.json: per path, the mean card power of the loaded window, the Device temperature, the
  idle power before and after the replay, the busy fraction and clock of every engine and the check.
  analysis/report.py scales the power to full engine load with them.

--resume skips the paths whose replay passed and makes missing recordings again. It therefore also
works on another node or after SCRATCH was cleaned; only OUT has to be kept. --scratch DIR puts the
recordings on another disk.

The exit status is 0 if every recording and replay passed, 3 if the sensors stopped the run, else 1.
"""
import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from board.jobs import (  # noqa: E402
    RUN,
    STOPPED_BY_SENSORS,
    JobRunner,
    add_only,
    add_run_options,
    compile_programs,
    compiled_out,
    earlier_summary,
    guarded,
    in_threads,
    programs_directory,
    selected,
    time_is_up,
)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("bitstream", type=Path, help="bitstream directory (bitstream/)")
    ap.add_argument("workloads", type=Path, help="workload set, e.g. workloads/main")
    ap.add_argument("out", type=Path)
    add_only(ap)
    ap.add_argument("--seconds", type=float, default=45.0, help="length of each replay")
    ap.add_argument(
        "--settle", type=float, default=15.0, help="first seconds of a replay that are not counted"
    )
    add_run_options(ap, timeout=5400)
    args = ap.parse_args()
    bitstream = json.loads((args.bitstream / "image.json").read_text())
    index = json.loads((args.workloads / "index.json").read_text())["paths"]
    names = []
    for name in selected(index, args):
        if index[name].get("runner") == "split":
            print(f"{name} is left out: `record` does not support the split regions of this path")
        elif index[name].get("power") is False:
            print(f"{name} is left out: the paper uses only its time")
        else:
            names.append(name)
    if not names:
        print("No power measurements are required for the selected paths.")
        return 0
    kinds = {e["index"]: "512" if e["banks"] == 128 else "256" for e in bitstream["engines"]}
    large, *_ = [engine for engine, kind in kinds.items() if kind == "512"]
    small = [engine for engine, kind in kinds.items() if kind == "256"]
    ordinary = [name for name in names if "engines" not in index[name]]
    recordings = args.scratch / "recordings"
    args.out.mkdir(parents=True, exist_ok=True)
    summary_file = args.out / "summary.json"
    summary = earlier_summary(args) or dict(
        bitstream=bitstream["name"],
        pdi_sha256=bitstream["pdi"]["sha256"],
        workloads=args.workloads.name,
        card=True,
        seconds=args.seconds,
        settle=args.settle,
        paths={},
    )
    runner = JobRunner(args.timeout, resume=args.resume, programs=programs_directory(args))
    lock = threading.Lock()

    def save():
        with lock:
            summary_file.write_text(json.dumps(summary, indent=1, default=str) + "\n")

    def engines_of(name):
        """{engine: (HBM lease, slice)} of a path; without a lease, all engines take slice 0."""
        special = index[name].get("engines")
        if special is None:
            return dict.fromkeys(kinds, (None, 0))
        return {int(k): (item["lease"], item["slices"][0]) for k, item in special.items()}

    def entry(name):
        engines = engines_of(name)
        with lock:
            return summary["paths"].setdefault(
                name,
                dict(
                    slice_rank=index[name].get("slice_rank"),
                    planned=dict(kinds=sorted({kinds[k] for k in engines}), engines=list(engines)),
                    record={},
                    replay=None,
                ),
            )

    def recorders(name):
        """{kind: engine} of the recordings of a path. The 256-PE engines take the paths in turn."""
        if name in ordinary:
            return {"512": large, "256": small[ordinary.index(name) % len(small)]}
        engines = engines_of(name)
        return {
            kind: next(k for k in engines if kinds[k] == kind)
            for kind in sorted({kinds[k] for k in engines})
        }

    def compile_command(name, kind):
        """The command that compiles a recording's programs: its runner without the recording."""
        engine = recorders(name)[kind]
        lease, sector = engines_of(name)[engine]
        path = args.workloads / name
        command = RUN + [
            "lease" if lease else "slices",
            str(args.bitstream),
            str(path / "plan.json"),
            str(path / "inputs"),
            str(compiled_out(args, (name, f"record-{kind}"))),
            "--engines",
            str(engine),
            "--sectors",
            str(sector),
            "--mode",
            "sequential",
        ]
        return command + (["--lease", lease] if lease else [])

    def finished(recording):
        try:
            return bool(
                json.loads((recording / "bundle.json").read_text())["notes"].get("run_finished")
            )
        except (OSError, ValueError, KeyError):
            return False

    def stopping():
        return runner.stop.is_set() or time_is_up(args)

    def reset(engines):
        # An engine that ended a run with an error is not startable until it is reset.
        subprocess.run(
            RUN + ["reset", str(args.bitstream), str(engines)],
            check=False,
            timeout=120,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def replayed(name):
        return (entry(name).get("replay") or {}).get("returncode") == 0

    def record(name, engine, kind):
        target = recordings / f"{name}-{kind}"
        recorded = (entry(name)["record"].get(kind) or {}).get("recording_ok") and finished(target)
        if args.resume and (recorded or replayed(name)):
            return
        if target.exists():
            shutil.rmtree(target)
        path = args.workloads / name
        out = args.out / name / f"record-{kind}"
        # The recording is gone (another node, a cleaned scratch directory): its old result does not
        # count as done, or the job would be skipped.
        if out.exists():
            shutil.rmtree(out)
        scratch = args.scratch / f"record-{name}-{kind}"
        lease, sector = engines_of(name)[engine]
        command = RUN + [
            "record",
            str(args.bitstream),
            str(path / "plan.json"),
            str(path / "inputs"),
            str(out),
            "--engines",
            str(engine),
            "--sectors",
            str(sector),
            "--mode",
            "sequential",
            "--bundle",
            str(target),
            "--scratch",
            str(scratch),
        ]
        if lease:
            command += ["--lease", lease]
        if (path / "expected.json").exists():
            command += ["--expect", str(path / "expected.json")]
        reset(engine)
        job = runner.run(
            (name, f"record-{kind}"), command, out, args.out / name / f"record-{kind}.log"
        )
        ok = job.get("returncode") == 0 and finished(target)
        if ok:
            shutil.rmtree(scratch, ignore_errors=True)
        data = runner.done(out) or {}
        entry(name)["record"][kind] = dict(
            returncode=job.get("returncode"),
            wall_seconds=job.get("wall_seconds"),
            recording_ok=ok,
            expected_match=data.get("expected_match"),
            engine=engine,
            timeout=job.get("timeout"),
        )
        save()
        state = "ok" if ok and data.get("expected_match") is not False else "FAILED"
        print(
            f"{time.strftime('%H:%M:%S')} {name}/record-{kind}: {state} "
            f"{job.get('wall_seconds', '')} s",
            flush=True,
        )

    def replay(name):
        if args.resume and replayed(name):
            return
        planned = entry(name)["planned"]
        recorded = [recordings / f"{name}-{kind}" for kind in planned["kinds"]]
        if not all(map(finished, recorded)):
            print(f"{time.strftime('%H:%M:%S')} {name}/replay: a recording is missing", flush=True)
            entry(name)["replay"] = dict(returncode=None, error="a recording is missing")
            save()
            return
        out = args.out / name / "replay"
        if out.exists():
            shutil.rmtree(out)
        engines = ",".join(map(str, planned["engines"]))
        command = [
            *RUN,
            "replay",
            str(args.bitstream),
            str(out),
            "--bundles",
            *map(str, recorded),
            "--seconds",
            str(args.seconds),
            "--settle",
            str(args.settle),
            "--engines",
            engines,
            "--limit",
            str(args.temperature_limit),
            "--power-limit",
            str(args.power_limit),
        ]
        reset(engines)
        job = runner.run(
            (name, "replay"),
            command,
            args.out / name / "replay-job",
            args.out / name / "replay.log",
        )
        try:
            result = json.loads((out / "replay.json").read_text())
        except (OSError, ValueError):
            result = {}
        power = result.get("power_w") or {}
        load = power.get("load") or {}
        after = power.get("idle_after") or {}
        entry(name)["replay"] = dict(
            returncode=job.get("returncode"),
            wall_seconds=job.get("wall_seconds"),
            check=result.get("check"),
            error=result.get("error"),
            power_w=load.get("total_power_w"),
            device_c=load.get("device_c"),
            idle_power_w=(power.get("idle_before") or {}).get("total_power_w"),
            idle_after_w=after.get("total_power_w"),
            idle_after_c=after.get("device_c"),
            engines=result.get("engines"),
        )
        save()
        if job.get("returncode") == 0:
            for recording in recorded:
                shutil.rmtree(recording)
        mean = (load.get("total_power_w") or {}).get("mean")
        state = "ok" if job.get("returncode") == 0 else "FAILED"
        print(
            f"{time.strftime('%H:%M:%S')} {name}/replay: {state} mean {mean} W, "
            f"check {result.get('check')}",
            flush=True,
        )

    def record_512():
        for name in ordinary:
            if stopping():
                break
            record(name, large, "512")

    def record_256(engine):
        for name in ordinary:
            if stopping():
                break
            if recorders(name)["256"] == engine:
                record(name, engine, "256")

    summary["compile"] = compile_programs(
        args,
        [
            ((name, f"record-{kind}"), compile_command(name, kind))
            for name in names
            if not (args.resume and replayed(name))
            for kind in recorders(name)
        ],
        first=[
            (name, f"record-{kind}")
            for name in names
            if name not in ordinary
            for kind in recorders(name)
        ],
    )
    with guarded(
        runner, args.out / "sensors.jsonl", args.temperature_limit, args.power_limit
    ) as guard:
        # The 256-PE engines record in threads while this one records on the 512-PE engine.
        in_threads(
            lambda engine: record_256(engine) if engine is not None else record_512(),
            [*small, None],
        )
        for name in ordinary:
            if stopping():
                break
            replay(name)
        # The paths that need the HBM of several engines, one at a time; the time is checked before
        # every recording and replay, which can take minutes.
        for name in names:
            if name in ordinary:
                continue
            for kind in entry(name)["planned"]["kinds"]:
                if not stopping():
                    record(name, recorders(name)[kind], kind)
            if not stopping():
                replay(name)
    summary.update(
        sensors=guard.record(),
        finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        stop_reason=runner.reason,
    )
    save()
    problems = [
        n
        for n, e in summary["paths"].items()
        if any(
            not r.get("recording_ok") or r.get("expected_match") is False
            for r in e.get("record", {}).values()
        )
        or (e.get("replay") and e["replay"].get("returncode") != 0)
    ]
    print("problems:", problems or "none", runner.reason or "", flush=True)
    if summary["sensors"]["tripped"]:
        return STOPPED_BY_SENSORS
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
