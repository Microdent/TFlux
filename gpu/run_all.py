#!/usr/bin/env python3
"""Measure the GPU baselines of the paper, cuTENSOR and cuTensorNet, on one GPU.

    python3 gpu/run_all.py OUT --model rtx3090|a100|rtx_pro_6000 --gpu N
        [--set main,largest,m20_ranks] [--only PATH,...] [--software cutensor,cutensornet]
        [--allow-busy] [--resume]

--model is the GPU whose reference results the run is compared with, and --gpu its nvidia-smi index.
The packages are those of workloads/gpu/index.json. The sets:
- main: the 21 paths of the paper, with the slices that TFlux executes (E1, `./run.sh gpu`);
- largest: the 21 paths with the largest slices that fit in this GPU's memory (E2);
- m20_ranks: path 1 of m20 at every slice rank that fits (E2, Figure 5(b)).
`./run.sh gpu-slice-size` runs the last two.
Of these, the script makes the runs that reference/tables/gpu.csv lists for the GPU, so that every
run has a reference. The ranks of m20, for example, run cuTensorNet only, as in the paper.

A run is one path with one library: gpu/cutensor/measure.py or gpu/cutensornet/measure.py. Slice 0
runs once as a warm-up and 5 times timed. Then it repeats for 20 seconds between two readings of the
GPU's NVML energy counter. The time of the slice is the lower of the median timed run and the mean
of the repetition, which favors the GPU.

**Idle GPU.** A run starts when the GPU is idle. If another process uses the GPU during the run, or
the GPU is not idle again after it, the run is repeated, up to 3 times. If the GPU stays busy, the
script stops; start it again later with --resume.

**Memory.** If a slice does not fit, the next smaller one of the path that has a reference is
measured.

Output:
- OUT/<path>-<software>/result.json per run.
- OUT/summary.csv, one row per run: path, slice rank, software, GPU, time per slice (s), energy per
  slice (J), mean power (W), multiply-accumulates per slice, slice value, and the GPU's clock,
  temperature and what limited its clock. It covers all results in OUT, also those of earlier calls.

--resume keeps the results that are already in OUT. The exit status is 0 if every run succeeded, 4
if the GPU is busy, else 1.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from common import BUSY, DOES_NOT_FIT, check_idle, gpu_state  # noqa: E402
from packages import MODELS, choose  # noqa: E402

SOFTWARE = ("cutensor", "cutensornet")
SETS = ("main", "largest", "m20_ranks")
ATTEMPTS = 3


def undisturbed(record, gpu):
    """Whether nothing else ran on the GPU during and right after a run."""
    if record["gpu"]["during"]["other_processes"]:
        return False
    try:
        check_idle(gpu)
    except SystemExit:
        return False
    return True


def measure(path, software, out, args):
    """One run; returns None, or what went wrong."""
    command = [sys.executable, str(HERE / software / "measure.py")]
    command += [str(ROOT / "workloads/gpu" / path), str(out), "--gpu", str(args.gpu)]
    for attempt in range(1, ATTEMPTS + 1):
        status = subprocess.run(command + ["--allow-busy"] * args.allow_busy).returncode
        if status:
            return {DOES_NOT_FIT: "does not fit", BUSY: "busy"}.get(status, "failed")
        result = out / "result.json"
        if args.allow_busy or undisturbed(json.loads(result.read_text()), args.gpu):
            return None
        result.rename(out / f"disturbed-{attempt}.json")
        print(f"  other work used GPU {args.gpu} during the run (attempt {attempt})", flush=True)
    return "disturbed"


def write_summary(out, index):
    """OUT/summary.csv from all results in OUT; returns the number of rows."""
    rows = []
    for name, software in ((n, s) for n in index for s in SOFTWARE):
        file = out / f"{name}-{software}" / "result.json"
        if file.exists():
            result = json.loads(file.read_text())
            during = result["gpu"]["during"]
            rows.append(
                dict(
                    path=name,
                    slice_rank=index[name]["slice_rank"],
                    software=software,
                    gpu=result["gpu"]["before"]["name"],
                    time_s=result["time_s"],
                    timed_median_s=result["timed_median_ms"] / 1e3,
                    energy_j=result["energy_j_per_slice"],
                    mean_power_w=result["mean_power_w"],
                    macs_per_slice=result["macs_per_slice"],
                    value_real=result["value"][0],
                    value_imag=result["value"][1],
                    sm_clock_mhz=during.get("sm_clock_mhz"),
                    temperature_max_c=during.get("temperature_max_c"),
                    limited_by_power=during.get("limited_by", {}).get("power"),
                    limited_by_temperature=during.get("limited_by", {}).get("temperature"),
                )
            )
    if rows:
        with open(out / "summary.csv", "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--gpu", type=int, required=True, help="GPU index in nvidia-smi numbering")
    ap.add_argument("--set", default="main", help="one or more of " + ", ".join(SETS))
    ap.add_argument("--only", metavar="PATH,...", help="only these paths of the set")
    ap.add_argument("--software", default=",".join(SOFTWARE))
    ap.add_argument(
        "--allow-busy", action="store_true", help="measure even if the GPU runs other work"
    )
    ap.add_argument("--resume", action="store_true", help="keep the results in OUT")
    args = ap.parse_args()
    memory, name = MODELS[args.model]
    found = gpu_state(args.gpu)["name"]
    if name not in found:
        sys.exit(f"GPU {args.gpu} is an {found}, not an {name}")
    index = json.loads((ROOT / "workloads/gpu/index.json").read_text())["paths"]
    sets, software = args.set.split(","), args.software.split(",")
    if set(sets) - set(SETS) or set(software) - set(SOFTWARE):
        sys.exit(f"the sets are {', '.join(SETS)}, the libraries {', '.join(SOFTWARE)}")
    runs = [packages for group in sets for packages in choose(index, group, memory)]
    if args.only:
        only = set(args.only.split(","))
        unknown = only - {p for packages in runs for p in (packages[0], index[packages[0]]["path"])}
        if unknown:
            sys.exit(f"not in this set for an {name}: {', '.join(sorted(unknown))}")
        runs = [p for p in runs if p[0] in only or index[p[0]]["path"] in only]
    with open(ROOT / "reference/tables/gpu.csv") as stream:
        known = {(r["path"], r["software"]) for r in csv.DictReader(stream) if r["gpu"] == args.model}
    runs = [
        ([path for path in packages if (path, library) in known], library)
        for packages in runs
        for library in SOFTWARE
        if library in software
    ]
    runs = [(packages, library) for packages, library in runs if packages]
    if not runs:
        sys.exit(f"No reference runs match this selection for {name}.")
    args.out.mkdir(parents=True, exist_ok=True)
    done, too_large, problems = set(), set(), []
    for number, (packages, library) in enumerate(runs, 1):
        # m20_ranks also lists ranks already ruled out while finding the largest that fits.
        if len(packages) == 1 and (packages[0], library) in too_large:
            continue
        for path in packages:
            out, label = args.out / f"{path}-{library}", f"{path}, {library}"
            if label in done or (args.resume and (out / "result.json").exists()):
                problem = None
            elif args.resume and (out / "does-not-fit").exists():
                problem = "does not fit"
            else:
                print(f"{number}/{len(runs)} {label}", flush=True)
                problem = measure(path, library, out, args)
            if problem == "does not fit":
                print(f"  the slices of {label} do not fit in the GPU's memory", flush=True)
                out.mkdir(exist_ok=True)
                (out / "does-not-fit").touch()
                too_large.add((path, library))
                continue
            break
        if problem:
            problems.append(f"{label}: {problem}")
        else:
            done.add(label)
        if problem == "busy":
            break
    print(f"{write_summary(args.out, index)} results in {args.out / 'summary.csv'}")
    if problems:
        print("not measured:\n  " + "\n  ".join(problems))
    if any(problem.endswith("busy") for problem in problems):
        print(f"GPU {args.gpu} runs other work. Start again with --resume when it is idle, or pass")
        print("--allow-busy to measure anyway.")
        return BUSY
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
