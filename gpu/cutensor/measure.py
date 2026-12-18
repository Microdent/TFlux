#!/usr/bin/env python3
"""Measure one slice of a path with stepwise cuTENSOR on one GPU.

    python3 gpu/cutensor/measure.py PACKAGE OUT --gpu N [--slice 0] [--warmup 1] [--repeats 5]
        [--energy-seconds 20]

The steps:
1. Write the program and the tensors of the slice to OUT/program (prepare.py).
2. Wait until GPU N (nvidia-smi numbering) is idle.
3. Run build/stepwise (`make -C gpu/cutensor`) with only this GPU visible, and watch the GPU.
4. Write OUT/result.json.

The result holds:
- every run;
- the energy replay;
- the time of one slice: the median timed run, or the replay's mean per slice if that is lower;
- the energy of one slice (NVML total-energy counter over the replay);
- the slice value. The replay must reproduce it bit for bit;
- the state of the GPU before and during the runs.

The exit status is 3 if the slice does not fit in the GPU's memory.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from common import (  # noqa: E402
    DOES_NOT_FIT,
    Watch,
    check_idle,
    gpu_environment,
    load_package,
    slice_macs,
    summarize,
    write_result,
)
from prepare import write_program  # noqa: E402


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("package", type=Path, help="contraction package (workloads/gpu/<path>)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--gpu", type=int, required=True, help="GPU index in nvidia-smi numbering")
    ap.add_argument("--slice", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--energy-seconds", type=float, default=20.0, help="length of the energy replay (0: none)"
    )
    ap.add_argument(
        "--workspace",
        choices=("min", "default"),
        default="min",
        help="cuTENSOR workspace preference",
    )
    ap.add_argument("--executor", type=Path, default=HERE / "build/stepwise")
    ap.add_argument(
        "--allow-busy", action="store_true", help="measure even if the GPU runs other work"
    )
    args = ap.parse_args()
    if not args.executor.exists():
        sys.exit(f"{args.executor} is missing: build it with make -C {HERE}")
    plan, arrays = load_package(args.package)
    write_program(plan, arrays, args.slice, args.out / "program")
    command = [str(args.executor), str(args.out / "program")]
    command += map(str, (args.slice, args.warmup, args.repeats))
    command += ["--workspace", args.workspace, "--energy-seconds", str(args.energy_seconds)]
    state = check_idle(args.gpu, args.allow_busy)
    with Watch(args.gpu) as watch:
        done = subprocess.run(command, env=gpu_environment(state), capture_output=True, text=True)
    if done.returncode:
        print(done.stderr.strip(), file=sys.stderr)
        sys.exit(DOES_NOT_FIT if done.returncode == DOES_NOT_FIT else 1)
    lines = [line.split(" ", 1) for line in done.stdout.splitlines()]
    found = {kind: [json.loads(text) for k, text in lines if k == kind] for kind, _ in lines}
    runs, (energy,) = found["RUN"], found.get("ENERGY", [None])
    timed = [run for run in runs if not run["warmup"]]
    if len({tuple(run["value"]) for run in timed}) != 1:
        sys.exit("the timed runs gave different values")
    if energy and not energy["bit_identical"]:
        sys.exit("the energy replay's value differs from the timed runs'")
    record = dict(
        software="cutensor",
        path=args.package.name,
        slice=args.slice,
        gpu=dict(before=state, during=watch.report()),
        macs_per_slice=slice_macs(plan),
        value=timed[-1]["value"],
        setup=found["SETUP"][0],
        runs=runs,
        energy=energy,
        energy_j_per_slice=energy["energy_j_per_slice"] if energy else None,
        mean_power_w=energy["mean_power_w"] if energy else None,
        **summarize(
            [run["contract_ms"] for run in timed], energy["event_ms_per_slice"] if energy else None
        ),
    )
    write_result(args.out, record)
    print(
        json.dumps(
            {k: record[k] for k in ("path", "slice", "time_s", "energy_j_per_slice", "value")}
        )
    )


if __name__ == "__main__":
    main()
