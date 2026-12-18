#!/usr/bin/env python3
"""Device time per slice and slice values of every path of a workload set, on both engine kinds.

    python3 board/measure_time.py BITSTREAM_DIR WORKLOADS OUT [--only PATH,...] [--stop-at HH:MM]
        [--resume] [--no-card] [--programs DIR] [--compile-jobs N]

WORKLOADS is a workload set, for example workloads/main or workloads/slice_size. It holds
index.json and, per path, plan.json, inputs/ and expected.json.

**What runs.** All slices of a path have the same regions, the same programs and the same cost, and
a path has up to 2^59 slices, so one is measured: slice 0, on the 512-PE engine (engine 0) and on
one of the 256-PE engines at the highest clock (engines 1, 4 and 5 at 375 MHz, which take the paths
in turn). The cycles of the 256-PE engines in the paper are the median of the five engines, which is
the value of an engine at 375 MHz: the two at 360 MHz need up to 3% fewer cycles where a region waits
for the HBM, whose clock is the same for all engines. A job is one path on one engine: `board/run.py
slices`, or the runner that index.json names. Every engine works through its paths in the order of
index.json, and all engines run at the same time.

**Compilation.** First, the programs of all jobs are compiled on the host, many jobs at a time
(board/jobs.py, compile_programs). The card's jobs then load them: the host's share of a job is
loading the programs and inputs, its contraction steps outside the regions and the transfers.

**Large slices.** A slice above rank 30 needs more HBM than one engine has. The entry "engines" in
index.json then says which engines run the path, which slices, and with which HBM lease. The engines
that lend their HBM must stay idle, so these paths run one at a time, after all others.

**Device time.** The device time of a slice is the sum of its engine's run times of the slice's
regions. A run time is start to done, counted by the engine at its clock. Host preparation,
transfers and the contraction steps outside the regions, which the host executes, are excluded.

**Checks.**
- Every slice value is compared with its recorded bit-exact value (expected.json).
- A slice that ran on several engines must give the same value on all of them.

**Output.**
- OUT/<path>/engine<k>/result.json and OUT/<path>/engine<k>.log per job.
- OUT/sensors.jsonl: the card's sensors, about once a second.
- OUT/summary.json, rewritten after every job: per path, the planned jobs and, per engine and slice,
  the device seconds, cycles and multiply-accumulates, plus the values and the checks.

**Options.**
- --resume keeps the finished jobs of an earlier call.
- --stop-at starts no job after that local time, for a time-limited booking.
- --no-card compiles and allocates every job without a card and measures nothing.
- --programs DIR keeps the compiled programs in DIR (default SCRATCH/programs), --compile-jobs N
  compiles N jobs at a time.

The exit status is 0 if every job and check passed, 3 if the sensors stopped the run, else 1.
"""
import argparse
import json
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
    add_no_card,
    add_only,
    add_run_options,
    compile_programs,
    compiled_out,
    earlier_summary,
    guarded,
    in_threads,
    programs_directory,
    regions_compiled,
    selected,
    time_is_up,
)


class Measurement:
    def __init__(self, args, bitstream, index):
        self.args, self.index = args, index
        self.kinds = {
            e["index"]: "512" if e["banks"] == 128 else "256" for e in bitstream["engines"]
        }
        self.mhz = {e["index"]: e["mhz"] for e in bitstream["engines"]}
        self.runner = JobRunner(
            args.timeout,
            resume=args.resume,
            scratch_root=args.scratch,
            programs=programs_directory(args),
        )
        self.lock = threading.Lock()
        self.summary = earlier_summary(args) or dict(
            bitstream=bitstream["name"],
            pdi_sha256=bitstream["pdi"]["sha256"],
            engine_mhz=[e["mhz"] for e in bitstream["engines"]],
            workloads=args.workloads.name,
            card=not args.no_card,
            started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            paths={},
        )

    def jobs(self, name):
        """{engine: (slices, HBM lease or None)} of a path."""
        entry = self.index[name]
        if "engines" in entry:
            return {int(k): (job["slices"], job["lease"]) for k, job in entry["engines"].items()}
        large = [engine for engine, kind in self.kinds.items() if kind == "512"]
        small = [engine for engine, kind in self.kinds.items() if kind == "256"]
        small = [engine for engine in small if self.mhz[engine] == max(self.mhz[e] for e in small)]
        position = list(self.index).index(name)
        return {large[0]: ([0], None), small[position % len(small)]: ([0], None)}

    def run(self, names):
        """The paths that share the card, every engine at its own pace; then the others alone."""
        together = [name for name in names if "engines" not in self.index[name]]
        in_threads(lambda engine: self.work(engine, together), self.kinds)
        for name in names:
            if name not in together:
                in_threads(lambda engine, name=name: self.work(engine, [name]), self.jobs(name))

    def work(self, engine, names):
        """Run the jobs of one engine."""
        for name in names:
            if time_is_up(self.args):
                self.runner.reason = self.runner.reason or "the time of --stop-at has come"
                return
            if self.runner.stop.is_set():
                return
            if engine not in self.jobs(name):
                continue
            out = self.args.out / name / f"engine{engine}"
            log = self.args.out / name / f"engine{engine}.log"
            record = self.runner.run((name, engine), self.command(name, engine, out), out, log)
            if not record.get("skipped"):
                self.finish(name, engine, record)

    def command(self, name, engine, out):
        entry, path = self.index[name], self.args.workloads / name
        slices, lease = self.jobs(name)[engine]
        return [
            *RUN,
            entry.get("runner", "slices"),
            str(self.args.bitstream),
            str(path / "plan.json"),
            str(path / "inputs"),
            str(out),
            "--engines",
            str(engine),
            "--sectors",
            ",".join(map(str, slices)),
            "--mode",
            entry.get("mode", "pipelined"),
            "--expect",
            str(path / "expected.json"),
            *(["--lease", lease] if lease else []),
            *(["--dry"] if self.args.no_card else []),
        ]

    def finish(self, name, engine, record):
        """Add a finished job to the summary."""
        with self.lock:
            entry = self.summary["paths"].setdefault(name, dict(self.index[name], jobs={}))
            entry["planned_jobs"] = {str(k): slices for k, (slices, _) in self.jobs(name).items()}
            result = self.runner.done(self.args.out / name / f"engine{engine}")
            if result is not None and not record.get("resumed"):
                record["regions_compiled"] = regions_compiled(result)
            entry["jobs"][str(engine)] = record
            self.collect(name, entry)
            self.save()
        state = "ok" if record["returncode"] == 0 else "FAILED"
        seconds = record.get("wall_seconds")
        duration = "kept from before" if seconds is None else f"{seconds} s"
        print(
            f"{time.strftime('%H:%M:%S')} {name} on engine {engine}: {state}, {duration}",
            flush=True,
        )

    def collect(self, name, entry):
        """Device time per engine and slice, values and checks of a path, from its jobs' results."""
        entry.update(device_time=[], values=[], checks=[])
        for engine, job in sorted(entry["jobs"].items()):
            result = self.args.out / name / f"engine{engine}" / "result.json"
            if job["returncode"] != 0 or not result.exists():
                continue
            data = json.loads(result.read_text())
            for s in data["sectors"]:
                calls = [call for call in data["calls"] if call["sector"] == s]
                entry["device_time"].append(
                    dict(
                        engine=int(engine),
                        slice=s,
                        device_seconds=sum(call["run_seconds"] for call in calls),
                        cycles=sum(call["wall_cycles"] for call in calls),
                        macs=sum(call["useful_macs"] for call in calls),
                        regions=len(calls),
                    )
                )
            entry["values"] += [
                dict(slice=v["sector"], engine=int(engine), real=v["real"], imag=v["imag"])
                for v in data["sector_values"]
            ]
            entry["checks"].append(
                dict(
                    kind="expected",
                    engine=int(engine),
                    equal=data.get("expected_match"),
                    slices=sorted(int(s) for s in data.get("expected", ())),
                )
            )
        by_slice = {}
        for value in entry["values"]:
            by_slice.setdefault(value["slice"], []).append(value)
        entry["checks"] += [
            dict(
                kind="same on all engines",
                slice=s,
                equal=len({(v["real"], v["imag"]) for v in values}) == 1,
                engines=[v["engine"] for v in values],
            )
            for s, values in sorted(by_slice.items())
            if len(values) > 1
        ]

    def problems(self):
        found = []
        for name, entry in self.summary["paths"].items():
            for engine, job in entry["jobs"].items():
                if job["returncode"] != 0:
                    why = "timeout" if job.get("timeout") else f"exit status {job['returncode']}"
                    found.append(f"{name} on engine {engine}: {why}")
            found += [f"{name}: {check}" for check in entry["checks"] if check["equal"] is False]
        return found

    def save(self):
        self.summary["problems"] = self.problems()
        (self.args.out / "summary.json").write_text(
            json.dumps(self.summary, indent=1, default=str) + "\n"
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("bitstream", type=Path, help="bitstream directory (bitstream/)")
    ap.add_argument("workloads", type=Path, help="workload set, e.g. workloads/main")
    ap.add_argument("out", type=Path)
    add_only(ap)
    add_run_options(ap, timeout=2400)
    add_no_card(ap)
    args = ap.parse_args()
    bitstream = json.loads((args.bitstream / "image.json").read_text())
    index = json.loads((args.workloads / "index.json").read_text())["paths"]
    names = selected(index, args)
    args.out.mkdir(parents=True, exist_ok=True)
    measurement = Measurement(args, bitstream, index)
    if not args.no_card:
        jobs = [
            (name, engine)
            for name in names
            for engine in measurement.jobs(name)
            if not (args.resume and JobRunner.done(args.out / name / f"engine{engine}"))
        ]
        measurement.summary["compile"] = compile_programs(
            args,
            [
                (
                    (name, f"engine{engine}"),
                    measurement.command(
                        name, engine, compiled_out(args, (name, f"engine{engine}"))
                    ),
                )
                for name, engine in jobs
            ],
            first=[(name, f"engine{engine}") for name, engine in jobs if "engines" in index[name]],
        )
    with guarded(
        measurement.runner,
        args.out / "sensors.jsonl",
        args.temperature_limit,
        args.power_limit,
        card=not args.no_card,
    ) as guard:
        try:
            measurement.run(names)
        finally:
            measurement.summary.update(
                sensors=guard.record(),
                finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                stop_reason=measurement.runner.reason,
            )
            measurement.save()
    summary = measurement.summary
    planned = sum(len(measurement.jobs(name)) for name in names)
    jobs = sum(len(summary["paths"].get(name, {}).get("jobs", {})) for name in names)
    problems = list(summary["problems"])
    if jobs < planned and (args.no_card or not summary["stop_reason"]):  # a check must run all
        problems.append(f"{planned - jobs} of the {planned} jobs did not run")
    print(f"{jobs} of {planned} jobs, {len(problems)} problems", summary["stop_reason"] or "")
    for problem in problems:
        print("  ", problem)
    if (summary["sensors"] or {}).get("tripped"):
        return STOPPED_BY_SENSORS
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
