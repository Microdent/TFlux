#!/usr/bin/env python3
"""The paper's results from the measurements in results/, and their check against reference/.

    python3 analysis/report.py [RESULTS]

RESULTS (default: results/) is where run.sh puts the experiments. The report takes those it finds:

    main/time/          E1      board/measure_time.py on workloads/main
    main/power/         E1      board/measure_power.py on workloads/main
    gpu-<GPU>/          E1, E2  gpu/run_all.py; <GPU> is rtx3090, a100 or rtx_pro_6000
    slice-size/time/    E2      board/measure_time.py on workloads/slice_size
    slice-size/power/   E2      board/measure_power.py on workloads/slice_size
    ablation/           E3      board/measure_ablation.py
    beyond-rcs/time/    E4      board/measure_time.py on workloads/beyond_rcs

`./run.sh paper` gives it a copy of our measurements, reference/measurements/.

**Output.** The report prints:
1. the main results: geometric means over the paths, next to the reference over the same paths;
2. the slice ranks, Table 5, the arithmetic intensities and the ablation, if they were run, and the
   other numbers of the paper's text;
3. per experiment, how many rows were measured and passed, with a note for every problem.
It writes the tables below to RESULTS/tables, after removing those of an earlier call. reference/tables/
holds them for our measurements.

**Tables (CSV):**
- time.csv, per path:
  - the engine cycles per slice of each engine kind (median over the measured slices);
  - card_seconds: the card's time per slice, 1 / sum over the engines of (clock / cycles). All six
    engines count, except for slices above rank 30: those need the HBM of several engines;
  - engine_flops: the FLOPs per slice that the engines execute, 8 per complex multiply-accumulate;
  - engine_share: engine_flops over the FLOPs of the whole slice. The host executes the rest, and
    its time is not in card_seconds;
  - tflops: engine_flops / card_seconds.
- power.csv, per path:
  - replay_w: the mean card power while the engines replay the path, and device_c, the Device
    temperature meanwhile;
  - duty: the share of the engines' PE cycles at their clocks that the replay used (the busy
    fraction, weighted by PEs and clock);
  - idle_w: the card's idle power after the replay, raised to the temperature of the replay by
    0.55 W per degree C;
  - power_w: the power at full engine load, idle_w + (replay_w - idle_w) / duty, as in the paper;
  - the energy per slice (power_w x card_seconds) and GFLOP/J.
- gpu.csv, per path, slice rank, GPU and software: the time and energy per slice, the GPU's TFLOP/s
  and GFLOP/J, and TFlux with the same slices against the GPU, which executes the whole slice, in two
  ways:
  - speedup (GPU time x engine_share / card_seconds) and energy_reduction (GPU energy x
    engine_share / TFlux energy) compare equal work;
  - speedup_whole_slice and energy_reduction_whole_slice leave out the factor engine_share. They
    assume that the host finishes its steps while the engines work on other slices.
- summary.csv, over the 21 paths of workloads/main: the geometric mean per circuit and overall
  (first within each circuit, then across the circuits) and the range of every metric.
- ablation.csv, per variant and path: the time per slice of engine 0 and of the card, and
  time_over_tflux, the time over that of the full design: the speedup by the replaced mechanism.
- largest_slices.csv, per path, GPU and software, if the path was measured with the largest slices
  that fit in the GPU's memory (or, if they did not fit, with the largest that gpu/run_all.py then
  measured; the report names a rank other than ours): their rank, flops_share (the FLOPs of all of them over those of all
  slices of workloads/main), the GPU's TFLOP/s and GFLOP/J with them, and the ratios of TFlux's own
  TFLOP/s and GFLOP/J, with the slices of workloads/main, to these.
- slice_size.csv: TFLOP/s, power and GFLOP/J of every system per slice rank, for path 1 of m20 and
  zcz (Figure 5(b) and Table 5). A larger rank also means fewer slices (n_slices) and less work in
  total.
- fulltask.csv: Table 5, the full tasks of path 1 of m20 and zcz (all slices), relative to TFlux on
  six engines with the slices of workloads/main: flops_share, speedup and energy_reduction. A full
  task takes its FLOPs over the throughput and over the energy efficiency. TFlux is listed at that
  rank and, for every number of engines, at the largest rank measured with it; every GPU with
  cuTensorNet at the rank of its shortest full task among the other ranks of E2. The table needs E2.
- bandwidth.csv, per system on path 1 of every circuit (Table 4 and Section 5.3): the FLOPs and
  the off-chip bytes of a slice, its time, the arithmetic intensity (FLOP/B) and the bandwidth
  utilization (bytes / time / bandwidth):
  - TFlux is the whole card in E3 (the pair tflux). Every engine executes slices at the rate
    clock / cycles and moves the HBM bytes of its region programs at that rate; the card adds the
    FLOP and byte rates of the six engines, against the 176 GB/s of all their HBM ports (Table 3).
    Its bytes are thus a mean over the card's slices, and its time is the card's time per slice.
    "TFlux, step by step" is the pair stepwise; its traffic_over_tflux is its HBM tensor traffic
    over that of TFlux;
  - the GPUs take their time from E1 and their memory traffic from data/nsight-compute/gpu_traffic.csv.
- roofline.csv: the points of Figure 5(a), normalized to the ridge point and the peak of their
  card: TFlux on the four paths (region empty) and on each of their regions, the rates of the six
  engines added as in bandwidth.csv; cuTensorNet on the four paths. time_share is a region's share
  of the engine time: the mean over the engines of its cycles over those of the path.
- resources.csv: Table 7, from data/vivado/utilization.csv.
- comparison.csv: every checked number next to its reference.

**Data the experiments do not measure.** The report takes them from data/ as given (data/README.md):
- vivado/utilization.csv: the resources of the routed design of the bitstream per instance;
- vivado/unit_comparison.csv: a gate unit (GU) and an accumulating unit of the same throughput,
  routed out of context;
- rtl-simulation/regions.csv: per region program of the ablation's paths: the cycles in which the
  array issues, and the HBM bytes counted at the HBM ports with their tensor data (B_region in
  Section 4.2);
- nsight-compute/gpu_traffic.csv: the DRAM bytes of one slice on the GPUs, on path 1 of every
  circuit.

**Check.** A row passes if:
- every planned job ran, and every slice value equals the recorded one (bit for bit on the engines,
  within 1e-3 on the GPUs). The report compares the values of the timed runs (E1, E2, E4) with
  expected.json itself; for the power runs and the ablation it takes the runtime's comparison;
- device times and cycles agree within 2 %; power, energy and GPU numbers within 10 %;
- arithmetic intensities and traffic ratios agree within 0.1 %, bandwidth utilizations within 2 %
  on TFlux and 10 % on the GPUs.
A number that is not finite counts as missing. A row without a reference is not compared, but its
slice values must still be correct, and only rows with correct values enter the summaries, the slice
ranks, Table 5 and Figure 5(a). A derived number needs correct values in all its inputs: the energy
of TFlux those of its time and power, a speedup those of the times of TFlux and the GPU, an energy
reduction those of all three; otherwise it is left empty. The main results check their geometric means: within 2 % (TFlux's
throughput) or 10 % (all others); they are PARTIAL while a metric lacks paths. Board results that
name another bitstream than bitstream/tflux_v80.pdi in their summary.json are INCOMPLETE and
excluded from the tables and figures.

An experiment, and the main results, are
- PASS if all its rows passed;
- PARTIAL if the measured rows passed, but some were not measured yet;
- INCOMPLETE if a measured row lacks a job, a value check or a number;
- FAIL if a value or a number is wrong.
A note names every number outside its tolerance with its deviation, and the runs that are missing.

The exit status is 1 after a FAIL, 2 if something is incomplete or nothing was measured, else 0.

Engine time = cycles / engine clock. The clocks come from bitstream/image.json: the 512-PE engine
runs at 340 MHz, the 256-PE engines run at 375, 360, 360, 375 and 375 MHz.
"""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gpu"))
from packages import MODELS, choose  # noqa: E402

REFERENCE = ROOT / "reference" / "tables"
DATA = ROOT / "data"
# Data that the experiments do not measure (data/README.md).
GIVEN = {
    "utilization": "vivado/utilization.csv",
    "unit_comparison": "vivado/unit_comparison.csv",
    "regions": "rtl-simulation/regions.csv",
    "gpu_traffic": "nsight-compute/gpu_traffic.csv",
}
# The paths of Table 5 and of slice_size.csv.
TASKS = ("m20-path1", "zcz-path1")
FLOP_PER_MAC = 8
GPU_VALUE_TOLERANCE = 1e-3  # relative; FP32 results on the GPUs are not bit-exact
# Rise of the card's idle power with the Device temperature, measured on the card (W per degree C).
IDLE_W_PER_C = 0.55
# Figure 5(a) and Table 4: the HBM ports of the six engines, eight on the 512-PE engine and four on
# each 256-PE engine, give the card 176 GB/s; a DSP58 executes 2 FLOPs per cycle, a PE takes 4 DSP58s
# (Table 3). The GPUs' peak FP32 TFLOP/s and memory bandwidth in GB/s are those of Table 3.
CARD_HBM_GBPS = 176.0
FLOP_PER_DSP = 2
DSPS_PER_PE = 4
GPU_PEAKS = {"rtx3090": (35.58, 936.0), "a100": (19.5, 1555.0), "rtx_pro_6000": (117.0, 1597.0)}
STEPWISE = "TFlux, step by step"
# Table 7: every row sums instances of data/vivado/utilization.csv with a weight. cluster0 is the
# 512-PE engine, cluster1 to cluster5 are the 256-PE engines. In every engine, TILE holds the Tile
# Store (its own logic), the Remap Router (the Benes networks ip, op and pp) and the Compute Array
# (compute_i and the broadcast bc); the other engine logic is the controller, the DMA, the weight
# cache and the HBM interface.
CLUSTERS = [f"cluster{k}" for k in range(6)]
TILE = "core/kernel_i/tile_i"
BLOCKS = {
    "Tile Stores (RRS)": ("(tile_i)",),
    "Remap Routers (TAR)": ("ip", "op", "g_partial_route.pp"),
    "Compute Arrays (GSDC)": ("compute_i", "bc"),
}
RESOURCES = {
    "512-PE engine": {"cluster0": 1},
    "256-PE engine (mean of 5)": {c: 0.2 for c in CLUSTERS[1:]},
    "All six engines": {c: 1 for c in CLUSTERS},
    **{block: {f"{c}/{TILE}/{p}": 1 for c in CLUSTERS for p in parts} for block, parts in BLOCKS.items()},
    "Other engine logic": {c: 1 for c in CLUSTERS}
    | {f"{c}/{TILE}/{p}": -1 for c in CLUSTERS for parts in BLOCKS.values() for p in parts},
    "Whole design (incl. platform)": {"(design)": 1},
}
RESOURCE_COLUMNS = {"luts": "LUT", "ffs": "FF", "bram36": "BRAM36", "urams": "URAM", "dsps": "DSP58"}
CIRCUITS = ("m10", "m12", "m20", "zcz")
# Directories of workloads/. A path belongs to the first one that has it: the set gpu has the slices
# that only the GPUs execute.
SETS = ("main", "slice_size", "beyond_rcs", "gpu")
GPUS = {"rtx3090": "RTX 3090", "a100": "A100", "rtx_pro_6000": "RTX PRO 6000"}
SOFTWARE = {"cutensornet": "cuTensorNet", "cutensor": "cuTENSOR"}
METRICS = {
    "tflops": "throughput (TFLOP/s)",
    "power_w": "power (W)",
    "gflop_per_j": "energy efficiency (GFLOP/J)",
    "speedup": "speedup of TFlux",
    "energy_reduction": "energy reduction of TFlux",
    "largest_tflops": "throughput, largest slices",
    "largest_gflop_per_j": "energy efficiency, largest slices",
    "tflops_ratio": "TFLOP/s, TFlux/GPU (largest slices)",
    "gflop_per_j_ratio": "GFLOP/J, TFlux/GPU (largest slices)",
}
ADVANTAGES = ("speedup", "energy_reduction", "tflops_ratio", "gflop_per_j_ratio")  # better above 1
# What each ablation variant replaces, and by what.
VARIANTS = {
    "stepwise": "RRS / step-by-step execution",
    "tar": "TAR / explicit permutation",
    "fixed": "GSDC / fixed GU grouping",
    "caat": "RRS+GSDC / contraction at a time",
}
KEYS = {
    "time": ("path",),
    "power": ("path",),
    "gpu": ("path", "gpu", "software"),
    "ablation": ("pair",),
    "largest_slices": ("path", "gpu", "software"),
    "slice_size": ("path", "slice_rank", "system", "software"),
    "fulltask": ("path", "system", "slice_rank"),
    "bandwidth": ("system", "software", "path"),
    "roofline": ("system", "path", "region"),
    "resources": ("block",),
}
# Relative tolerance of every compared column, per table.
TOLERANCES = {
    "time": dict(cycles_512=0.02, cycles_256=0.02, card_seconds=0.02, tflops=0.02),
    "power": dict(power_w=0.10, energy_j=0.10, gflop_per_j=0.10),
    "gpu": dict(gpu_seconds=0.10, gpu_energy_j=0.10, speedup=0.10, energy_reduction=0.10),
    "ablation": dict(engine0_seconds=0.02, card_seconds=0.02, time_over_tflux=0.02),
    "bandwidth": dict(intensity=0.001, bandwidth_util=0.02, traffic_over_tflux=0.001),
    "fulltask": dict(flops_share=0.001, speedup=0.10, energy_reduction=0.10),
}
# The tables that the report writes to RESULTS/tables.
OUTPUTS = (
    "time",
    "power",
    "gpu",
    "ablation",
    "summary",
    "largest_slices",
    "slice_size",
    "fulltask",
    "bandwidth",
    "roofline",
    "resources",
    "comparison",
)
INTEGER_COLUMNS = {
    "above_1",
    "bram36",
    "bytes",
    "dsps",
    "ffs",
    "flop",
    "luts",
    "tensor_bytes",
    "urams",
    "cycles_256",
    "cycles_512",
    "engine_flops",
    "engines",
    "largest_rank",
    "n_slices",
    "paths",
    "slice_rank",
}


# The measurements ---------------------------------------------------------------------------------


def load(results, name):
    """summary.json of an experiment; empty if it was not run or was run without a card."""
    file = results / name / "summary.json"
    if not file.exists():
        return {}
    summary = json.loads(file.read_text())
    if not summary["card"]:
        print(f"{file.parent} was made with --no-card: nothing was measured")
        return {}
    return summary


def workloads():
    """Circuit, slice rank, FLOPs per slice, ... and the set of every path (index.json). The entries
    of the set gpu add the value of slice 0 in double precision."""
    paths = {}
    for name in SETS:
        index = json.loads((ROOT / "workloads" / name / "index.json").read_text())
        for path, entry in index["paths"].items():
            paths[path] = dict(entry, set=name) | paths.get(path, {})
    return paths


def expected_values(path, workload_set):
    """The bit-exact values of a path's slices (expected.json), by slice."""
    file = ROOT / "workloads" / workload_set / path / "expected.json"
    if not file.exists():
        return {}
    return {v["sector"]: (v["real"], v["imag"]) for v in json.loads(file.read_text())["sector_values"]}


def verdict(equal, failed, complete):
    """values_correct of a row: no (a value differs), failed (a job failed), incomplete (a planned
    job, its timing or a value check is missing) or yes."""
    if any(e is False for e in equal):
        return "no"
    if any(failed):
        return "failed"
    return "yes" if complete and equal and all(equal) else "incomplete"


def kind(engine):
    return "512" if engine["banks"] == 128 else "256"


def time_table(summaries, engines, paths):
    """Cycles per slice of each engine kind and the card time per slice (measure_time results)."""
    table = {}
    for name, entry in (item for s in summaries for item in s.get("paths", {}).items()):
        cycles, macs = {}, []
        for run in entry["device_time"]:
            cycles.setdefault(kind(engines[run["engine"]]), []).append(run["cycles"])
            macs.append(run["macs"])
        cycles = {k: statistics.median(v) for k, v in cycles.items()}
        compared = {c["engine"]: c["slices"] for c in entry["checks"] if c["kind"] == "expected"}
        timed = {(run["engine"], run["slice"]) for run in entry["device_time"]}
        complete = all(
            engine in entry["jobs"]
            and set(slices) <= set(compared.get(int(engine), ()))
            and all((int(engine), s) in timed for s in slices)
            for engine, slices in entry["planned_jobs"].items()
        )
        used = [engines[int(k)] for k in paths[name].get("engines", range(len(engines)))]
        # The runtime compares every slice with expected.json; compare the recorded values here too.
        expected = expected_values(name, paths[name]["set"])
        rechecked = [
            (value["real"], value["imag"]) == expected[value["slice"]]
            for value in entry["values"]
            if value["slice"] in expected
        ]
        row = dict(
            path=name,
            set=paths[name]["set"],
            engines=len(used),
            cycles_512=cycles.get("512"),
            cycles_256=cycles.get("256"),
            card_seconds=None,
            tflops=None,
            engine_flops=None,
            engine_share=None,
            values_correct=verdict(
                [check["equal"] for check in entry["checks"]] + rechecked,
                [job["returncode"] != 0 for job in entry["jobs"].values()],
                complete,
            ),
        )
        if macs:
            row["engine_flops"] = FLOP_PER_MAC * statistics.median(macs)
            row["engine_share"] = row["engine_flops"] / paths[name]["flops_per_slice"]
        if {kind(e) for e in used} <= set(cycles) and all(cycles.values()):
            slices_per_second = sum(e["mhz"] * 1e6 / cycles[kind(e)] for e in used)
            row["card_seconds"] = 1 / slices_per_second
            row["tflops"] = row["engine_flops"] * slices_per_second / 1e12
        table[name] = row
    return table


def full_load(replay, engines):
    """(idle_w, duty, power_w) of a replay: the card power at full engine load.

    duty is the share of the engines' PE cycles at their clocks that the replay used: the sum over
    the replaying engines of PEs x busy fraction x average clock, over the sum of PEs x clock. The
    idle power is that after the replay, raised to the Device temperature of the replay by
    IDLE_W_PER_C. power_w = idle_w + (replay power - idle_w) / duty."""
    mean = lambda x: (x or {}).get("mean")  # noqa: E731
    load, load_c = mean(replay.get("power_w")), mean(replay.get("device_c"))
    idle, idle_c = mean(replay.get("idle_after_w")), mean(replay.get("idle_after_c"))
    runs = replay.get("engines") or {}
    if None in (load, load_c, idle, idle_c) or not runs:
        return None, None, None
    if any(r.get("busy_fraction") is None or not r.get("average_clock_mhz") for r in runs.values()):
        return None, None, None
    pes = lambda e: 512 if e["banks"] == 128 else 256  # noqa: E731
    used = sum(
        pes(engines[int(k)]) * run["busy_fraction"] * run["average_clock_mhz"]
        for k, run in runs.items()
    )
    duty = used / sum(pes(engines[int(k)]) * engines[int(k)]["mhz"] for k in runs)
    if not duty > 0:
        return None, None, None
    idle += max(0.0, load_c - idle_c) * IDLE_W_PER_C
    return idle, duty, idle + (load - idle) / duty


def power_table(summaries, times, engines, paths):
    """Card power of the replays (measure_power results), scaled to full engine load, and the
    energy per slice."""
    table = {}
    for name, entry in (item for s in summaries for item in s.get("paths", {}).items()):
        records, replay = entry["record"], entry.get("replay") or {}
        planned = entry.get("planned") or dict(kinds=["256", "512"], engines=engines)
        idle, duty, power = full_load(replay, engines)
        replay_equal = replay["check"] == "passed" if replay.get("check") else None
        row = dict(
            path=name,
            set=paths[name]["set"],
            replay_w=(replay.get("power_w") or {}).get("mean"),
            idle_w=idle,
            duty=duty,
            power_w=power,
            device_c=(replay.get("device_c") or {}).get("mean"),
            energy_j=None,
            gflop_per_j=None,
            values_correct=verdict(
                [record.get("expected_match") for record in records.values()] + [replay_equal],
                [run.get("returncode") not in (0, None) for run in (*records.values(), replay)],
                set(records) == set(planned["kinds"])
                and len(replay.get("engines") or ()) == len(planned["engines"]),
            ),
        )
        time = times.get(name, {})
        seconds = time.get("card_seconds") if correct(time) else None
        if correct(row) and finite(power) and finite(seconds):
            row["energy_j"] = power * seconds
            row["gflop_per_j"] = times[name]["engine_flops"] / 1e9 / row["energy_j"]
        table[name] = row
    return table


def gpu_table(results, times, powers, paths):
    """Time and energy per slice of the GPU baselines (run_all results), and TFlux against them."""
    table = {}
    for directory in sorted(results.glob("gpu-*")):
        label, file = directory.name.removeprefix("gpu-"), directory / "summary.csv"
        if label not in GPUS:
            print(f"{directory} ignored: the GPUs are {', '.join(GPUS)}")
            continue
        if not file.exists():
            continue
        with open(file) as stream:
            measured = list(csv.DictReader(stream))
        for row in measured:
            name, software = row["path"], row["software"]
            seconds, energy = finite(row.get("time_s")), finite(row.get("energy_j"))
            flops = paths[name]["flops_per_slice"]
            real, imag = finite(row.get("value_real")), finite(row.get("value_imag"))
            recorded = complex(*paths[name]["value"])
            error = None if None in (real, imag) else abs(complex(real, imag) - recorded) / abs(recorded)
            out = dict(
                path=name,
                gpu=label,
                software=software,
                set=paths[name]["set"],
                slice_rank=paths[name]["slice_rank"],
                gpu_seconds=seconds,
                gpu_energy_j=energy,
                gpu_power_w=finite(row.get("mean_power_w")),
                gpu_tflops=flops / seconds / 1e12 if seconds else None,
                gpu_gflop_per_j=flops / 1e9 / energy if energy else None,
                speedup=None,
                energy_reduction=None,
                speedup_whole_slice=None,
                energy_reduction_whole_slice=None,
                value_error=error,
                values_correct="incomplete" if error is None else "yes" if error <= GPU_VALUE_TOLERANCE else "no",
            )
            # The comparisons need correct values on both sides: TFlux's time for the speedup, also
            # its power for the energy reduction.
            card, power = times.get(name, {}), powers.get(name, {})
            if not correct(out) or not correct(card):
                card = {}
            if seconds and finite(card.get("card_seconds")):
                out["speedup_whole_slice"] = seconds / card["card_seconds"]
                out["speedup"] = out["speedup_whole_slice"] * card["engine_share"]
            tflux_energy = power.get("energy_j") if card and correct(power) else None
            if energy and finite(tflux_energy):
                out["energy_reduction_whole_slice"] = energy / tflux_energy
                out["energy_reduction"] = out["energy_reduction_whole_slice"] * card["engine_share"]
            table[(name, label, software)] = out
    return table


def ablation_table(summary, engines):
    """The variants on the whole card (E3), per pair of variant and path."""
    table = {}
    planned = {str(e["index"]) for e in engines}
    for pair, entry in summary.get("pairs", {}).items():
        runs = entry["engines"]
        table[pair] = dict(
            pair=pair,
            engine0_seconds=runs.get("0", {}).get("device_seconds"),
            card_seconds=entry.get("card_seconds_per_slice"),
            time_over_tflux=entry.get("time_over_tflux"),
            values_correct=verdict(
                [run.get("matches_reference") for run in runs.values()],
                [run.get("returncode") != 0 for run in runs.values()],
                set(runs) == planned,
            ),
        )
    return table


def given(name):
    """The rows of a file of data/, which the experiments do not measure."""
    file = DATA / GIVEN[name]
    if not file.exists():
        return []
    with open(file) as stream:
        return list(csv.DictReader(stream))


def utilization():
    """{instance: {column: count}} of data/vivado/utilization.csv, with BRAM in 36 Kb blocks."""
    used = {}
    for row in given("utilization"):
        counts = {c: int(row[c]) for c in ("luts", "ffs", "urams", "dsps") if row[c]}
        counts["bram36"] = int(row["ramb36"] or 0) + int(row["ramb18"] or 0) / 2
        used[row["instance"]] = counts
    return used


def resources_table(used):
    """Table 7: the two engine sizes, the blocks of all six engines and the whole design."""
    if not used:
        return {}
    table = {
        block: dict(block=block, **{c: sum(w * used[i][c] for i, w in parts.items()) for c in RESOURCE_COLUMNS})
        for block, parts in RESOURCES.items()
    }
    design, device = used["(design)"], used["(device)"]
    percent = {c: f"{100 * design[c] / device[c]:.1f}" for c in RESOURCE_COLUMNS}
    table["Utilization (%)"] = dict(block="Utilization (%)", **percent)
    return table


def card_peak(used, engines):
    """The card's peak FP32 FLOP/s (Table 3): 2 FLOPs per cycle on every DSP58 of the engines."""
    return sum(used[f"cluster{e['index']}"]["dsps"] * FLOP_PER_DSP * e["mhz"] * 1e6 for e in engines)


def region_cycles(results):
    """{(variant, circuit): {engine: {region: (cycles, useful MACs)}}} of the pairs tflux and
    stepwise of E3, for every engine that recorded its regions. A region run several times takes
    its median."""
    found = {}
    for result in sorted((results / "ablation").glob("*/e*/result.json")):
        variant, circuit = result.parent.parent.name.split("-", 1)
        if variant not in ("tflux", "stepwise") or not re.fullmatch(r"e\d+", result.parent.name):
            continue
        runs = {}
        for record in json.loads(result.read_text()).get("regions", []):
            runs.setdefault(record["region"], []).append(record)
        if runs:
            found.setdefault((variant, circuit), {})[int(result.parent.name[1:])] = {
                region: (statistics.median(r["wall_cycles"] for r in records), records[0]["useful_macs"])
                for region, records in runs.items()
            }
    return found


def card_rates(engines, measured, programs, names):
    """The card's rates on the regions NAMES of a path, all of them for the path itself. Every engine
    executes them at clock / cycles per second and moves the HBM bytes of its programs (those of its
    size) at that rate; the card adds the rates of its engines. Returns FLOP/s, HBM bytes/s, tensor
    bytes/s, executions/s and the time share: the mean over the engines of the regions' cycles over
    those of the path."""
    flops = moved = tensor = executions = 0.0
    shares = []
    for engine in engines:
        cycles, program = measured[engine["index"]], programs[kind(engine)]
        spent = sum(cycles[r][0] for r in names)
        rate = engine["mhz"] * 1e6 / spent
        executions += rate
        flops += FLOP_PER_MAC * sum(cycles[r][1] for r in names) * rate
        moved += sum(int(program[r]["hbm_bytes"]) for r in names) * rate
        tensor += sum(int(program[r]["tensor_bytes"]) for r in names) * rate
        shares.append(spent / sum(c for c, _ in cycles.values()))
    return flops, moved, tensor, executions, statistics.mean(shares)


def roofline_tables(results, tables, engines, paths, used, ablation):
    """bandwidth.csv and roofline.csv: TFlux from region_cycles with data/rtl-simulation/regions.csv,
    the GPUs from E1 with data/nsight-compute/gpu_traffic.csv. Returns them and the problems found.
    A point of Figure 5(a) needs correct slice values. ablation: whether E3 was run."""
    bandwidth, points, problems = {}, {}, []
    hbm = CARD_HBM_GBPS * 1e9
    peak = card_peak(used, engines) if used else None
    traffic = {}
    for row in given("regions"):
        traffic.setdefault((row["variant"], row["path"]), {}).setdefault(row["pes"], {})[row["region"]] = row
    measured = region_cycles(results) if ablation else {}
    if ablation and not measured:
        problems.append("E3 has no region records (ablation/tflux-*/e<k> and stepwise-*/e<k>)")
    for (variant, circuit), cycles in sorted(measured.items()):
        programs = traffic.get((variant, circuit), {})
        absent = [str(e["index"]) for e in engines if e["index"] not in cycles]
        if absent:
            problems.append(
                f"ablation/{variant}-{circuit}: no region records of engine {', '.join(absent)}; "
                "the card's arithmetic intensity and bandwidth utilization need all six engines"
            )
            continue
        if any(
            set(cycles[e["index"]]) != set(programs.get(kind(e), {}))
            or any(int(programs[kind(e)][r]["useful_macs"]) != macs for r, (_, macs) in cycles[e["index"]].items())
            for e in engines
        ):
            problems.append(f"ablation/{variant}-{circuit}: other regions than data/rtl-simulation/regions.csv")
            continue
        names = list(programs["512"])
        path = f"{circuit}-path1"
        flops, moved, tensor, executions, _ = card_rates(engines, cycles, programs, names)
        pair = tables["ablation"].get(f"{variant}-{circuit}", {})
        system = "TFlux" if variant == "tflux" else STEPWISE
        bandwidth[(system, "", path)] = dict(
            system=system,
            software="",
            path=path,
            flop=FLOP_PER_MAC * sum(int(programs["512"][r]["useful_macs"]) for r in names),
            bytes=moved / executions,
            tensor_bytes=tensor / executions,
            seconds=1 / executions,
            intensity=flops / moved,
            bandwidth_util=moved / hbm,
            traffic_over_tflux=None,
            values_correct=pair.get("values_correct", "incomplete"),
        )
        if variant == "tflux" and peak and correct(pair):
            for region in ["", *names]:
                flops, moved, _, _, share = card_rates(engines, cycles, programs, [region] if region else names)
                points[("TFlux", path, region)] = dict(
                    system="TFlux",
                    path=path,
                    region=region,
                    intensity=flops / moved,
                    tflops=flops / 1e12,
                    intensity_over_ridge=flops / moved / (peak / hbm),
                    fraction_of_peak=flops / peak,
                    time_share=share,
                )
    for circuit in CIRCUITS:
        tflux, stepwise = (bandwidth.get((s, "", f"{circuit}-path1")) for s in ("TFlux", STEPWISE))
        if tflux and stepwise:
            stepwise["traffic_over_tflux"] = stepwise["tensor_bytes"] / tflux["tensor_bytes"]
    dram = {
        (r["path"], r["gpu"], r["software"]): int(r["dram_read_bytes"]) + int(r["dram_write_bytes"])
        for r in given("gpu_traffic")
    }
    for key, row in tables["gpu"].items():
        if key not in dram or not row["gpu_seconds"]:
            continue
        path, label, software = key
        top, memory = GPU_PEAKS[label]
        flop, moved, seconds = paths[path]["flops_per_slice"], dram[key], row["gpu_seconds"]
        bandwidth[key[1:] + key[:1]] = dict(
            system=label,
            software=software,
            path=path,
            flop=flop,
            bytes=moved,
            tensor_bytes=None,
            seconds=seconds,
            intensity=flop / moved,
            bandwidth_util=moved / seconds / (memory * 1e9),
            traffic_over_tflux=None,
            values_correct=row["values_correct"],
        )
        if software == "cutensornet" and correct(row):
            points[(label, path, "")] = dict(
                system=label,
                path=path,
                region="",
                intensity=flop / moved,
                tflops=flop / seconds / 1e12,
                intensity_over_ridge=flop / moved / (top * 1e3 / memory),
                fraction_of_peak=flop / seconds / (top * 1e12),
                time_share=None,
            )
    systems = ["TFlux", STEPWISE, *GPUS]
    order = lambda key: (systems.index(key[0]), [*SOFTWARE, ""].index(key[1]), key[2])  # noqa: E731
    return {key: bandwidth[key] for key in sorted(bandwidth, key=order)}, points, problems


def largest_table(results, tables, paths, reference):
    """Follow the order of gpu/run_all.py in E2. Only an explicit out-of-memory result justifies
    trying a smaller rank. An E1 measurement alone says nothing about the largest rank that fits."""
    packages = {name: entry for name, entry in paths.items() if "memory_gib" in entry}
    table = {}
    for label, software in ((g, s) for g in GPUS for s in SOFTWARE):
        for candidates in choose(packages, "largest", MODELS[label][0]):
            for name in candidates:
                key = (name, label, software)
                if reference and key not in reference:
                    continue
                row = tables["gpu"].get(key)
                marker = results / f"gpu-{label}" / f"{name}-{software}" / "does-not-fit"
                if row or not marker.is_file():
                    break
            else:
                continue
            if not row or not correct(row):
                continue
            if not finite(row["gpu_tflops"]) or not finite(row["gpu_gflop_per_j"]):
                continue
            path = paths[name]["path"]
            time, power = tables["time"].get(path, {}), tables["power"].get(path, {})
            tflops = finite(time.get("tflops")) if correct(time) else None
            gflop_per_j = finite(power.get("gflop_per_j")) if correct(power) else None
            table[(path, label, software)] = dict(
                path=path,
                gpu=label,
                software=software,
                slice_rank=paths[path]["slice_rank"],
                largest_rank=row["slice_rank"],
                flops_share=paths[name]["n_slices"] * paths[name]["flops_per_slice"]
                / (paths[path]["n_slices"] * paths[path]["flops_per_slice"]),
                largest_tflops=row["gpu_tflops"],
                largest_gflop_per_j=row["gpu_gflop_per_j"],
                tflops_ratio=tflops / row["gpu_tflops"] if tflops else None,
                gflop_per_j_ratio=gflop_per_j / row["gpu_gflop_per_j"] if gflop_per_j else None,
            )
    return table


# Summaries ----------------------------------------------------------------------------------------


def geomean(values):
    values = list(values)
    if min(values) <= 0:  # an error of 0: the value is exact
        return 0.0
    return math.exp(sum(map(math.log, values)) / len(values))


def finite(value):
    """The number of a cell, or None if it is empty or not finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def correct(row):
    """Whether a row's slice values are correct; rows of derived numbers have none."""
    return row.get("values_correct", "yes") == "yes"


def per_circuit(values):
    """Geometric mean of {path: value} within each circuit."""
    groups = {}
    for name, value in values.items():
        groups.setdefault(name.split("-")[0], []).append(value)
    return {circuit: geomean(groups[circuit]) for circuit in CIRCUITS if circuit in groups}


def overall(values):
    """Geometric mean of {path: value}: first within each circuit, then across the circuits."""
    return geomean(per_circuit(values).values())


def metrics(tables, largest, paths):
    """{(system, software, metric): {path: value}} over the paths of workloads/main."""
    result = {}

    def add(system, software, metric, name, value):
        if finite(value) and paths[name]["set"] == "main":
            result.setdefault((system, software, metric), {})[name] = finite(value)

    for name, row in tables["time"].items():
        if correct(row):
            add("TFlux", "", "tflops", name, row["tflops"])
    for name, row in tables["power"].items():
        if correct(row):
            add("TFlux", "", "power_w", name, row["power_w"])
            add("TFlux", "", "gflop_per_j", name, row["gflop_per_j"])
    for (name, label, software), row in tables["gpu"].items():
        if not correct(row):
            continue
        add(label, software, "tflops", name, row["gpu_tflops"])
        add(label, software, "power_w", name, row["gpu_power_w"])
        add(label, software, "gflop_per_j", name, row["gpu_gflop_per_j"])
        for metric in ("speedup", "energy_reduction"):
            for column in (metric, f"{metric}_whole_slice"):
                add(label, software, column, name, row[column])
    for (name, label, software), row in largest.items():
        for metric in (
            "largest_tflops",
            "largest_gflop_per_j",
            "tflops_ratio",
            "gflop_per_j_ratio",
        ):
            add(label, software, metric, name, row[metric])
    return result


def summary_table(values):
    table = {}
    for (system, software, metric), by_path in sorted(values.items()):
        circuits = per_circuit(by_path)
        table[(system, software, metric)] = dict(
            system=system,
            software=software,
            metric=metric,
            paths=len(by_path),
            **{c: circuits.get(c) for c in CIRCUITS},
            geomean=overall(by_path),
            min=min(by_path.values()),
            max=max(by_path.values()),
            above_1=(
                sum(v > 1 for v in by_path.values())
                if metric.startswith(("speedup", "tflops_ratio"))
                else None
            ),
        )
    return table


def slice_size_table(tables, paths):
    """Throughput, power and energy efficiency of every system by slice rank."""
    table = {}
    for name, entry in sorted(paths.items(), key=lambda item: item[1]["slice_rank"]):
        path = re.sub(r"-r\d+$", "", name)
        if path not in TASKS:
            continue

        def add(system, software, engines, tflops, power, gflop_per_j):
            if finite(tflops):
                table[(path, entry["slice_rank"], system, software)] = dict(
                    path=path,
                    slice_rank=entry["slice_rank"],
                    n_slices=entry["n_slices"],
                    system=system,
                    software=software,
                    engines=engines,
                    tflops=tflops,
                    power_w=power,
                    gflop_per_j=gflop_per_j,
                )

        time, power = tables["time"].get(name, {}), tables["power"].get(name, {})
        if not correct(power):
            power = {}
        if time and correct(time):
            add("TFlux", "", time["engines"], time["tflops"], power.get("power_w"), power.get("gflop_per_j"))
        for label in GPUS:
            for software in SOFTWARE:
                gpu = tables["gpu"].get((name, label, software))
                if gpu and correct(gpu):
                    joules, seconds = gpu["gpu_energy_j"], gpu["gpu_seconds"]
                    watts = joules / seconds if joules and seconds else None
                    numbers = (gpu["gpu_tflops"], watts, gpu["gpu_gflop_per_j"])
                    add(label, software, None, *numbers)
    return table


def fulltask_table(sweep, paths):
    """Table 5 (see fulltask.csv in the module's docstring)."""
    table = {}
    for path in TASKS:
        rows = [row for row in sweep.values() if row["path"] == path]
        base = paths[path]["slice_rank"]
        if all(r["slice_rank"] == base for r in rows):
            continue  # Table 5 needs E2, the slices of other ranks

        def task(row, path=path, base=base):
            """FLOPs, time and energy of the full task."""
            name = path if row["slice_rank"] == base else f"{path}-r{row['slice_rank']}"
            work = row["n_slices"] * paths[name]["flops_per_slice"]
            energy = work / (row["gflop_per_j"] * 1e9) if row["gflop_per_j"] else None
            return work, work / (row["tflops"] * 1e12), energy

        first = [r for r in rows if r["system"] == "TFlux" and r["slice_rank"] == base and r["engines"] == 6]
        if not first:
            continue
        work0, time0, energy0 = task(first[0])
        chosen = []
        for label in GPUS:
            mine = [
                r
                for r in rows
                if r["system"] == label and r["software"] == "cutensornet" and r["slice_rank"] != base
            ]
            if mine:
                chosen.append(min(mine, key=lambda r: task(r)[1]))
        largest = {}
        for r in rows:
            if r["system"] == "TFlux" and r["slice_rank"] > largest.get(r["engines"], first[0])["slice_rank"]:
                largest[r["engines"]] = r
        chosen += first + sorted(largest.values(), key=lambda r: (-r["engines"], r["slice_rank"]))
        for row in chosen:
            work, seconds, energy = task(row)
            table[(path, row["system"], str(row["slice_rank"]))] = dict(
                path=path,
                system=row["system"],
                software=row["software"],
                slice_rank=row["slice_rank"],
                engines=row["engines"],
                flops_share=work / work0,
                speedup=time0 / seconds,
                energy_reduction=energy0 / energy if energy and energy0 else None,
            )
    return table


# Files --------------------------------------------------------------------------------------------


def cell(column, value):
    """Counts as integers, other numbers with 6 significant digits, a missing value empty, a number
    that is not finite as nan or inf."""
    if value is None or isinstance(value, str):
        return value or ""
    if not math.isfinite(value):
        return str(value)
    return str(round(value)) if column in INTEGER_COLUMNS else f"{value:.6g}"


def row_order(key, paths):
    """Sort key of a row of the time, power and GPU tables: GPU, software, set of the path, then the
    path's name with its numbers in numeric order."""
    path, *system = key if isinstance(key, tuple) else (key,)
    name = [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path)]
    return [*map([*GPUS, *SOFTWARE].index, system), SETS.index(paths[path]["set"]), name]


def write(out, name, rows):
    """Write a table; returns its rows as the file holds them, under the same keys."""
    rows = {key: {c: cell(c, v) for c, v in row.items()} for key, row in rows.items()}
    target = out / f"{name}.csv"
    target.unlink(missing_ok=True)
    if rows:
        with open(target, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
            writer.writeheader()
            writer.writerows(rows.values())
    return rows


def read_reference():
    """The tables of reference/ under the keys of the measured ones."""
    tables = {name: {} for name in KEYS}
    for name, columns in KEYS.items():
        file = REFERENCE / f"{name}.csv"
        if file.exists():
            with open(file) as stream:
                for row in csv.DictReader(stream):
                    key = tuple(row[c] for c in columns)
                    tables[name][key if len(columns) > 1 else key[0]] = row
    return tables


# The report ---------------------------------------------------------------------------------------


def print_main_results(measured, reference):
    """Geometric means next to those of the reference over the same paths. Returns the state of
    every line and a note for every line that failed. For the speedups and energy reductions, the
    line also counts the paths above 1, as the paper does."""
    states, failed = [], []
    print(f"\n{'Main results':38s} paths  reference  measured  deviation")
    for system, software in [("TFlux", "")] + [(g, s) for g in GPUS for s in SOFTWARE]:
        name = f"{GPUS[system]}, {SOFTWARE[software]}" if software else "TFlux on the V80"
        lines = []
        for metric, text in METRICS.items():
            mine = measured.get((system, software, metric), {})
            theirs = reference.get((system, software, metric), {})
            total, common = len(theirs), mine.keys() & theirs.keys()
            if not common:
                continue
            mine, theirs = ({path: values[path] for path in common} for values in (mine, theirs))
            value, want = overall(mine), overall(theirs)
            limit = 0.02 if (system, metric) == ("TFlux", "tflops") else 0.10
            state = "PASS" if abs(value / want - 1) <= limit else "FAIL"
            states.append(state if state == "FAIL" or len(common) == total else "PARTIAL")
            if state == "FAIL":
                failed.append(
                    f"Main results, {name}: {text} is {value:.4g}, reference {want:.4g} "
                    f"({value / want - 1:+.1%}, tolerance {limit:.0%})"
                )
            if metric in ADVANTAGES:
                wins = [sum(v > 1 for v in values.values()) for values in (mine, theirs)]
                state += f", above 1 on {wins[0]} paths (reference {wins[1]})"
            lines.append(
                f"  {text:36s} {len(common):2d}/{total:<2d}  {want:9.4g} {value:9.4g} "
                f"{round(value / want - 1, 3) + 0.0:+10.1%}  {state}"
            )
        if lines:
            print("\n".join([name, *lines]))
    return states, failed


def print_series(title, columns, rows):
    """A small table: {label: {column: value}}."""
    print(f"\n{title:47s} " + " ".join(f"{column!s:>7s}" for column in columns))
    for label, values in rows.items():
        numbers = (f"{float(values[c]):7.2f}" if values.get(c) else f"{'-':>7s}" for c in columns)
        print(f"  {label:45s} " + " ".join(numbers))


def print_ablation(measured, reference):
    """The speedup by each mechanism on the whole card: the time with it replaced over the time of
    TFlux."""
    if not measured:
        return
    rows = {}
    for variant, text in VARIANTS.items():
        for label, table in ((text, measured), (f"  reference ({variant})", reference)):
            cells = {c: table.get(f"{variant}-{c}", {}) for c in CIRCUITS}
            values = {
                c: float(row["time_over_tflux"])
                for c, row in cells.items()
                if row.get("time_over_tflux")
            }
            rows[label] = dict(
                values, geomean=geomean(values.values()) if len(values) == 4 else None
            )
    print_series("Speedup by mechanism, the whole card", (*CIRCUITS, "geomean"), rows)


def print_slice_size(measured, reference):
    """Throughput of every measured system by slice rank."""
    for path in TASKS:
        rows = {}
        for system, software in [("TFlux", "")] + [(g, s) for g in GPUS for s in SOFTWARE]:
            series = [
                {
                    int(row["slice_rank"]): row["tflops"]
                    for row in table.values()
                    if (row["path"], row["system"], row["software"]) == (path, system, software)
                }
                for table in (measured, reference)
            ]
            if len(series[0]) > 1:
                name = f"{GPUS[system]}, {SOFTWARE[software]}" if software else "TFlux"
                rows |= {name: series[0], f"  reference ({name})": series[1]}
        if rows:
            ranks = sorted({rank for values in rows.values() for rank in values})
            print_series(f"TFLOP/s on {path} by slice rank", ranks, rows)
            if "TFlux" in rows:
                print("  (Above rank 30 a slice needs the HBM of several engines, so fewer run.)")


def print_bandwidth(bandwidth, points, reference, ridge):
    """Arithmetic intensity, bandwidth utilization and the step-by-step traffic on path 1 of every
    circuit, next to the reference; the regions of TFlux right of the card's ridge point (Figure
    5(a))."""
    if not bandwidth:
        return
    systems = [("TFlux", ""), (STEPWISE, "")] + [(g, s) for g in GPUS for s in SOFTWARE]
    for column, title, scale in (
        ("intensity", "Arithmetic intensity (FLOP/B), path 1", 1),
        ("bandwidth_util", "Bandwidth utilization (%), path 1", 100),
        ("traffic_over_tflux", "HBM tensor traffic over TFlux's, path 1", 1),
    ):
        rows = {}
        for system, software in systems:
            name = f"{GPUS[system]}, {SOFTWARE[software]}" if software else system
            series = [
                {
                    c: float(row[column]) * scale
                    for c in CIRCUITS
                    if (row := table.get((system, software, f"{c}-path1"), {})).get(column)
                }
                for table in (bandwidth, reference["bandwidth"])
            ]
            if series[0]:
                rows |= {name: series[0], f"  reference ({name})": series[1]}
        if rows:
            print_series(title, CIRCUITS, rows)
    if ridge and any(row["system"] == "TFlux" for row in bandwidth.values()):
        print(f"  TFlux: the six engines on the four paths and on each of their regions; the card's ridge point is "
              f"{ridge:.1f} FLOP/B")
    for label, table in (("measured", points), ("reference", reference["roofline"])):
        regions = [row for row in table.values() if row["system"] == "TFlux" and row["region"]]
        beyond = [row for row in regions if float(row["intensity_over_ridge"]) > 1]
        if beyond:
            share = sum(float(row["time_share"]) for row in beyond) / len({row["path"] for row in regions})
            peak = [100 * float(row["fraction_of_peak"]) for row in beyond]
            print(
                f"  {label}: {len(beyond)} of {len(regions)} regions of TFlux right of the ridge point, "
                f"{share:.1%} of the engine time (mean over the paths), at {min(peak):.0f}-{max(peak):.0f}% of the peak"
            )


def print_fulltask(table, reference, largest):
    """Table 5 next to the reference, the fastest TFlux against the GPUs, and the FLOPs that the
    largest slices of the RTX PRO 6000 leave of a full task."""
    shares = {}
    for (path, label, software), row in largest.items():
        if label == "rtx_pro_6000" and software == "cutensornet":
            shares.setdefault(path.split("-")[0], []).append(row["flops_share"])
    if shares:
        print("\nFLOPs of a full task with the largest slices of the RTX PRO 6000, mean over the paths: "
              + ", ".join(f"{c} {100 * sum(v) / len(v):.3g}% ({len(v)} paths)" for c, v in shares.items()))
    if not table:
        return
    print(f"\n{'Full tasks (Table 5), relative to TFlux on 6 engines, rank 28':52s}"
          f"{'rank':>5s}{'FLOPs %':>10s}{'speedup':>9s}{'energy red.':>12s}")
    for key, row in table.items():
        engines = row["engines"]
        name = (f"TFlux, {engines} engine{'s' * (engines != '1')}" if row["system"] == "TFlux"
                else f"{GPUS[row['system']]}, cuTensorNet")
        for label, cells in ((f"{row['path']}, {name}", row), ("  reference", reference["fulltask"].get(key))):
            if cells:
                numbers = [float(cells[c]) if cells[c] else None for c in ("flops_share", "speedup", "energy_reduction")]
                text = [f"{v * 100:10.3g}" if i == 0 else f"{v:{9 + 3 * (i == 2)}.3g}" if v else f"{'-':>{9 + 3 * (i == 2)}s}"
                        for i, v in enumerate(numbers)]
                print(f"  {label:50s}{cells['slice_rank']:>5s}" + "".join(text))
    for path in sorted({row["path"] for row in table.values()}):
        rows = [row for row in table.values() if row["path"] == path]
        best = max((r for r in rows if r["system"] == "TFlux"), key=lambda r: float(r["speedup"]))
        parts = [
            f"{GPUS[r['system']]} {float(best['speedup']) / float(r['speedup']):.2f}x"
            + (f" / {float(best['energy_reduction']) / float(r['energy_reduction']):.2f}x"
               if best["energy_reduction"] and r["energy_reduction"] else "")
            for r in rows if r["system"] in GPUS
        ]
        print(f"  {path}: TFlux on {best['engines']} engine(s) at rank {best['slice_rank']} against the GPUs, "
              f"speed / energy: " + ", ".join(parts))
        # Engine count versus slice size: fewer engines with larger slices against all six engines.
        tflux = [r for r in rows if r["system"] == "TFlux"]
        six = max((r for r in tflux if r["engines"] == "6"), key=lambda r: int(r["slice_rank"]))
        fewer = [
            f"{r['engines']} engine{'s' * (r['engines'] != '1')} at rank {r['slice_rank']}: "
            f"{float(six['flops_share']) / float(r['flops_share']):.2g}x fewer FLOPs, "
            f"{float(r['speedup']) / float(six['speedup']):.2f}x the speed"
            for r in tflux if r["engines"] != "6"
        ]
        if fewer:
            print(f"  {path}, against 6 engines at rank {six['slice_rank']}: " + "; ".join(fewer))


def print_details(tables, reference, paths, ridge):
    """Further numbers of the paper's text, from the measurements and the data of the artifact."""
    print("\nFurther numbers of the paper")
    # Correctness (Section 5.1): slice 0 against complex128 on path 1 of every circuit.
    chosen = [f"{c}-path1" for c in CIRCUITS]
    errors = []
    for path in chosen:
        sectors = json.loads((ROOT / "workloads/main" / path / "expected.json").read_text())["sector_values"]
        (value,) = [complex(v["real"], v["imag"]) for v in sectors if v["sector"] == 0]
        exact = complex(*paths[path]["value"])
        errors.append(abs(value - exact) / abs(exact))
    parts = [f"TFlux {geomean(errors):.2g} (the values that E1 checks bit for bit)"]
    for software, label in SOFTWARE.items():
        found = [
            [float(r["value_error"]) for r in t.values() if r["path"] in chosen and r["software"] == software
             and r["value_error"]]
            for t in (tables["gpu"], reference["gpu"])
        ]
        if found[0]:
            parts.append(f"{label} {geomean(found[0]):.2g} over {len(found[0])} runs (reference {geomean(found[1]):.2g})")
    print("  Error of slice 0 against complex128 on path 1, geomean: " + "; ".join(parts))
    # Programs (Section 5.5) and the steps that TAR spares a permutation (Section 5.4).
    regions = [u for p in paths if paths[p]["set"] == "main"
               for u in json.loads((ROOT / "workloads/main" / p / "plan.json").read_text())["units"]
               if u["kind"] == "region"]
    print(f"  Plans of the {sum(paths[p]['set'] == 'main' for p in paths)} paths: {len(regions)} regions with "
          f"{sum(len(u['steps']) for u in regions):,} engine steps, the longest {max(len(u['steps']) for u in regions)} steps")
    representative = {c: [u for u in json.loads((ROOT / "workloads/main" / f"{c}-path1" / "plan.json").read_text())["units"]
                          if u["kind"] == "region"] for c in CIRCUITS}
    print("  Regions / engine steps of the representative paths (Table 2): "
          + ", ".join(f"{c} {len(r)} / {sum(len(u['steps']) for u in r)}" for c, r in representative.items()))
    for size in ("512", "256"):
        shares = sorted({100 * d["identity_steps"] / d["real_steps"] for f in (ROOT / "workloads/ablation").glob(
            f"engine{size}/**/prepared/tar-*.json") for d in [json.loads(f.read_text())]})
        if shares:
            print(f"  Without TAR, a permutation precedes {shares[0]:.1f}-{shares[-1]:.1f}% of the engine steps on the "
                  f"{size}-PE engine{'s' * (size == '256')}")
    tar = [float(r["time_over_tflux"]) for pair, r in tables["ablation"].items()
           if pair.startswith("tar-") and r["time_over_tflux"]]
    if tar:
        print(f"  The permutations take {100 * (1 - 1 / min(tar)):.0f}-{100 * (1 - 1 / max(tar)):.0f}% of the time "
              f"without TAR (E3: 1 - 1 / time_over_tflux)")
    occupancy = {}
    for row in given("regions"):
        if row["variant"] == "tflux":
            macs, slots = occupancy.get(row["path"], (0, 0))
            occupancy[row["path"]] = (macs + int(row["useful_macs"]), slots + int(row["pes"]) * int(row["issue_cycles"]))
    if occupancy:
        print("  PEs that multiply-accumulate while the arrays issue, both engine sizes (RTL simulation, data/): "
              + ", ".join(f"{c} {100 * m / s:.1f}%" for c, (m, s) in occupancy.items()))
    stepwise = [float(r["intensity"]) for r in tables["bandwidth"].values() if r["system"] == STEPWISE]
    if stepwise and ridge:
        print(f"  Step by step: {min(stepwise):.2f}-{max(stepwise):.2f} FLOP/B, 1/{ridge / max(stepwise):.0f} to "
              f"1/{ridge / min(stepwise):.0f} of the ridge point; a design without RRS is bounded at "
              f"{100 * min(stepwise) / ridge:.0f}-{100 * max(stepwise) / ridge:.0f}% of the peak")
    # Beyond RCS (Section 5.5, E4): the stem's throughput and FLOP share, and Amdahl's bound on the full task.
    for name, row in tables["time"].items():
        if row["set"] == "beyond_rcs" and row["tflops"] and row["engine_share"]:
            share = float(row["engine_share"])
            print(f"  {name}: stem {float(row['tflops']):.2f} TFLOP/s, {share:.1%} of the FLOPs, full task at most "
                  f"{1 / (1 - share):.1f}x faster")


def print_fop(values, reference):
    """Fraction of peak of the GPUs (Table 4): geometric-mean throughput over the peak. That of
    TFlux follows Table 7."""
    peaks = {(g, s): GPU_PEAKS[g][0] for g in GPUS for s in SOFTWARE}
    parts = []
    for (system, software), top in peaks.items():
        mine, theirs = (v.get((system, software, "tflops")) for v in (values, reference))
        if mine:
            name = f"{GPUS[system]} {SOFTWARE[software]}"
            parts.append(f"{name} {overall(mine) / top:.1%} ({overall(theirs) / top:.1%})" if theirs else
                         f"{name} {overall(mine) / top:.1%}")
    if parts:
        print("\nFoP of the GPUs, geomean (reference): " + "; ".join(parts))


def print_ranges(values, reference):
    """Section 5.2: the range over the paths of the throughput and the power of TFlux and of
    cuTensorNet, and how far apart the geometric-mean throughputs of the two GPU libraries are."""
    lines = []
    for system, software in [("TFlux", "")] + [(g, "cutensornet") for g in GPUS]:
        parts = []
        for metric, unit in (("tflops", "TFLOP/s"), ("power_w", "W")):
            mine, theirs = (v.get((system, software, metric)) for v in (values, reference))
            if mine:
                text = f"{min(mine.values()):.3g}-{max(mine.values()):.3g} {unit}"
                if theirs:
                    text += f" ({min(theirs.values()):.3g}-{max(theirs.values()):.3g})"
                parts.append(text)
        if parts:
            lines.append(f"  {f'{GPUS[system]}, cuTensorNet' if software else 'TFlux'}: " + ", ".join(parts))
    apart = []
    for label, gpu in GPUS.items():
        mine = [values.get((label, software, "tflops")) for software in SOFTWARE]
        if all(mine):
            ratio = overall(mine[0]) / overall(mine[1])
            apart.append(f"{gpu} {max(ratio, 1 / ratio) - 1:.1%} ({'cuTensorNet' if ratio >= 1 else 'cuTENSOR'} faster)")
    if apart:
        lines.append("  The geomean throughputs of the two GPU libraries differ by: " + ", ".join(apart))
    if lines:
        print("\nRanges over the paths (reference)")
        print("\n".join(lines))


def print_resources(table, used, engines, tflops):
    """Table 7 and the shares that the paper derives from it."""
    if not table:
        return
    print(f"\n{'Resources (Table 7)':32s}" + "".join(f"{t:>11s}" for t in RESOURCE_COLUMNS.values()))
    for block, row in table.items():
        cells = (v if isinstance(v, str) else f"{v:,.0f}" for v in (row[c] for c in RESOURCE_COLUMNS))
        print(f"  {block:30s}" + "".join(f"{v:>11s}" for v in cells))
    luts = table["All six engines"]["luts"]
    print("  Of the six engines' LUTs: " + ", ".join(f"{b} {table[b]['luts'] / luts:.0%}" for b in BLOCKS))
    stores = table["Tile Stores (RRS)"]["urams"]
    print(f"  Tile Stores: {stores:,} URAMs, {stores / used['(device)']['urams']:.1%} of the device's")
    pes = sum(512 if e["banks"] == 128 else 256 for e in engines)
    dsps = sum(used[f"cluster{e['index']}"]["dsps"] for e in engines)
    peak = card_peak(used, engines) / 1e12
    share = DSPS_PER_PE * pes / dsps
    print(f"  PEs: {pes:,} x {DSPS_PER_PE} DSP58s, {share:.1%} of the engines' {dsps:,}; peak {peak:.2f} TFLOP/s")
    if tflops:
        print(
            f"  FoP of TFlux: {tflops:.2f} / {peak:.2f} TFLOP/s = {tflops / peak:.1%}"
            f" = {share:.1%} x {tflops / peak / share:.1%} (PE utilization)"
        )
    units = {row["unit"]: row for row in given("unit_comparison")}
    if len(units) == 2:
        gu, acc = units.values()
        ratios = ", ".join(
            f"{name} {int(gu[c]):,} vs {int(acc[c]):,} ({int(acc[c]) / int(gu[c]):.1f}x)"
            for c, name in (("luts", "LUTs"), ("ffs", "FFs"), ("dsps", "DSP58s"))
        )
        print(f"  {gu['unit']} vs {acc['unit']}, 16 PEs at {gu['clock_mhz']} MHz each: {ratios}")


# The board experiments: directory in RESULTS, title, table and row filter.
BOARD = (
    ("main/time", "E1 TFlux, time", "time", lambda r: r["set"] == "main"),
    ("main/power", "E1 TFlux, power and energy", "power", lambda r: r["set"] == "main"),
    ("slice-size/time", "E2 TFlux, time", "time", lambda r: r["set"] == "slice_size"),
    ("slice-size/power", "E2 TFlux, power and energy", "power", lambda r: r["set"] == "slice_size"),
    ("ablation", "E3 ablation (Table 6)", "ablation", lambda r: True),
    ("beyond-rcs/time", "E4 TFlux, time", "time", lambda r: r["set"] == "beyond_rcs"),
)


def board_runs(results, pdi):
    """Check the image before any measurement enters a table or a derived metric."""
    runs, problems = {}, []
    for name, title, *_ in BOARD:
        run = load(results, name)
        sha = run.get("pdi_sha256")
        if sha and sha != pdi:
            problems.append(f"{title}: made with another bitstream (pdi_sha256 {sha[:16]}...), excluded")
            run = {}
        runs[name] = run
    return runs, problems


def experiments(results, tables):
    """(title, table, row filter) of the experiments that were run, in the order of the paper."""
    board = {name: rest for name, *rest in BOARD if (results / name).is_dir()}

    def gpus(number, main):
        """The GPU rows of E1 (the slices of TFlux) or of E2 (the other slices)."""
        found = []
        for label, gpu in GPUS.items():
            belongs = lambda r, g=label: r["gpu"] == g and (r["set"] == "main") == main  # noqa: E731
            if any(map(belongs, tables["gpu"].values())):
                found.append((f"{number} {gpu}", "gpu", belongs))
        return found

    found = [board[name] for name in ("main/time", "main/power") if name in board] + gpus("E1", True)
    for label, gpu in GPUS.items():
        if any(row["system"] == label for row in tables["bandwidth"].values()):
            found.append((f"E1 {gpu}, memory traffic", "bandwidth", lambda r, g=label: r["system"] == g))
    found += [board[name] for name in ("slice-size/time", "slice-size/power") if name in board]
    found += gpus("E2", False)
    if tables["fulltask"]:
        found.append(("E2 full tasks (Table 5)", "fulltask", lambda r: True))
    if "ablation" in board:
        found.append(board["ablation"])
    if tables["ablation"]:
        found.append(("E3 TFlux, HBM traffic", "bandwidth", lambda r: r["system"] in ("TFlux", STEPWISE)))
    return found + [board[name] for name in ("beyond-rcs/time",) if name in board]


def compared_columns(table, row, tables):
    """The columns to compare and their tolerances. A number that also needs TFlux's time or power
    counts only if they were measured for the path with correct slice values, in Table 5 also for the
    slice rank of a TFlux row (E2), and the speedups of a GPU row only if its own value is correct
    (else the value fails, and they are left empty)."""
    names = [row.get("path")]
    if table == "fulltask" and row["system"] == "TFlux" and f"{names[0]}-r{row['slice_rank']}" in tables["time"]:
        names.append(f"{names[0]}-r{row['slice_rank']}")
    skipped = set()
    for name in names:
        time, power = tables["time"].get(name, {}), tables["power"].get(name, {})
        if not time.get("card_seconds") or not correct(time):
            skipped |= {"energy_j", "gflop_per_j", "speedup", "energy_reduction"}
        if not power.get("energy_j") or not correct(power):
            skipped |= {"energy_reduction"}
    if table == "gpu" and not correct(row):
        skipped |= {"speedup", "energy_reduction"}  # the row's own value is wrong or missing
    if table == "power" and not correct(row):
        skipped |= {"energy_j", "gflop_per_j"}
    limits = {c: limit for c, limit in TOLERANCES[table].items() if c not in skipped}
    if table == "bandwidth" and row["system"] in GPUS:
        limits["bandwidth_util"] = 0.10  # it takes the GPU's time
    return limits


def check_row(table, row, reference, tables):
    """Compare a row with its reference: (wrong, missing, {column: comparison}). The first two say
    what is wrong and what is missing."""
    wrong, missing, comparison = [], [], {}
    values = row.get("values_correct", "yes")  # tables of derived numbers have no slice values
    if values == "no":
        wrong.append("wrong slice value")
    elif values == "failed":
        missing.append("a job failed, see its log")
    elif values == "incomplete":
        missing.append("a planned job, its timing or a value check is missing")
    for column, limit in compared_columns(table, row, tables).items():
        if not reference[column]:
            continue
        if finite(row[column]) is None:
            missing.append(f"no {column}" + (f" ({row[column]})" if row[column] else ""))
            continue
        deviation = finite(row[column]) / float(reference[column]) - 1
        if abs(deviation) > limit:
            wrong.append(
                f"{column} is {row[column]}, reference {reference[column]} "
                f"({deviation:+.1%}, tolerance {limit:.1%})"
            )
        comparison[column] = dict(
            measured=row[column],
            reference=reference[column],
            deviation=f"{deviation:+.4f}",
            tolerance=f"{limit:g}",
            ok=str(abs(deviation) <= limit),
        )
    return wrong, missing, comparison


def check(results, tables, reference):
    """Check every experiment. Returns (title, measured, passed, status) per experiment, the notes
    and the rows of comparison.csv."""
    lines, notes, comparison = [], [], {}
    for title, name, belongs in experiments(results, tables):
        expected = {key: row for key, row in reference[name].items() if belongs(row)}
        mine = {key: row for key, row in tables[name].items() if belongs(row)}
        states = []
        for key in filter(mine.get, expected):
            label = "/".join(key) if isinstance(key, tuple) else key
            wrong, missing, columns = check_row(name, mine[key], expected[key], tables)
            states.append("FAIL" if wrong else "INCOMPLETE" if missing else "PASS")
            if wrong or missing:
                notes.append(f"{title}, {label}: {'; '.join(wrong + missing)}")
            for column, numbers in columns.items():
                place = dict(experiment=title.split()[0], table=name, key=label, column=column)
                comparison[(title, label, column)] = dict(place, **numbers)
        # A row without a reference has no numbers to compare, but its slice values must be right.
        unreferenced = [key for key in mine if key not in expected]
        wrong_values = [key for key in unreferenced if mine[key].get("values_correct") == "no"]
        for key in unreferenced:
            label = "/".join(key) if isinstance(key, tuple) else key
            problem = "wrong slice value, in a row without a reference" if key in wrong_values else "no reference"
            notes.append(f"{title}, {label}: {problem}")
        absent = [
            "/".join(key) if isinstance(key, tuple) else key for key in expected if not mine.get(key)
        ]
        if states and absent:
            more = f" and {len(absent) - 6} more" if len(absent) > 6 else ""
            notes.append(f"{title}: not measured: {', '.join(absent[:6])}{more}")
        if "FAIL" in states or wrong_values:
            status = "FAIL"
        elif "INCOMPLETE" in states or not states:
            status = "INCOMPLETE"
        else:
            status = "PASS" if len(states) == len(expected) else "PARTIAL"
        lines.append((title, f"{len(states)}/{len(expected)}", states.count("PASS"), status))
    return lines, notes, comparison


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("results", type=Path, nargs="?", default=ROOT / "results")
    results = ap.parse_args().results
    out = results / "tables"
    for name in OUTPUTS:  # none may be left from an earlier call
        (out / f"{name}.csv").unlink(missing_ok=True)
    image = json.loads((ROOT / "bitstream/image.json").read_text())
    engines = image["engines"]
    paths = workloads()
    board, excluded = board_runs(results, image["pdi"]["sha256"])
    runs = [board[name] for name in ("main/time", "slice-size/time", "beyond-rcs/time")]
    times = time_table(runs, engines, paths)
    runs = [board[name] for name in ("main/power", "slice-size/power")]
    powers = power_table(runs, times, engines, paths)
    tables = {
        "time": times,
        "power": powers,
        "gpu": gpu_table(results, times, powers, paths),
        "ablation": ablation_table(board["ablation"], engines),
    }
    if not any(tables.values()) and not excluded:
        print(f"{results} holds no measurement; ./run.sh lists the experiments")
        return 2
    used = utilization()
    ablation = bool(board["ablation"])
    tables["bandwidth"], points, problems = roofline_tables(results, tables, engines, paths, used, ablation)
    for name in ("time", "power", "gpu"):
        rows = tables[name]
        tables[name] = {key: rows[key] for key in sorted(rows, key=lambda k: row_order(k, paths))}
    out.mkdir(exist_ok=True)
    reference = read_reference()
    largest = largest_table(results, tables, paths, reference["gpu"])
    sweep = slice_size_table(tables, paths)
    # Keep fallback measurements in largest_slices.csv, but compare only equal ranks.
    comparable = {
        key: row for key, row in largest.items()
        if key not in reference["largest_slices"]
        or str(row["largest_rank"]) == reference["largest_slices"][key]["largest_rank"]
    }
    values = metrics(tables, comparable, paths)
    write(out, "summary", summary_table(values))
    write(out, "largest_slices", largest)
    write(out, "slice_size", sweep)
    tables["fulltask"] = fulltask_table(sweep, paths)
    points = write(out, "roofline", points)
    resources = resources_table(used)
    write(out, "resources", resources)
    tables = {name: write(out, name, rows) for name, rows in tables.items()}
    if not any(reference.values()):
        print(f"no reference tables; the measured ones are in {out}")
        return 0
    main_states, failed = print_main_results(
        values, metrics(reference, reference["largest_slices"], paths)
    )
    print_fop(values, metrics(reference, reference["largest_slices"], paths))
    print_ranges(values, metrics(reference, reference["largest_slices"], paths))
    print_slice_size(sweep, reference["slice_size"])
    print_fulltask(tables["fulltask"], reference, largest)
    if not tables["fulltask"]:
        print(
            "\nTable 5 (full tasks) needs E2: ./run.sh slice-size and ./run.sh power slice-size on the V80,"
            " gpu-slice-size on the GPUs."
        )
    ridge = card_peak(used, engines) / (CARD_HBM_GBPS * 1e9) if used else None
    print_bandwidth(tables["bandwidth"], points, reference, ridge)
    print_ablation(tables["ablation"], reference["ablation"])
    tflops = values.get(("TFlux", "", "tflops"))
    print_resources(resources, used, engines, overall(tflops) if tflops else None)
    print_details(tables, reference, paths, ridge)
    lines, notes, comparison = check(results, tables, reference)
    notes = excluded + problems + notes
    # The largest slices of a GPU that did not hold ours.
    for key, row in largest.items():
        if key not in comparable:
            want = reference["largest_slices"][key]
            notes.append(
                f"Largest slices, {'/'.join(key)}: rank {row['largest_rank']}, ours {want['largest_rank']} "
                "(the larger slices did not fit, excluded from the largest-slice comparison)"
            )
    if main_states:
        status = next((s for s in ("FAIL", "PARTIAL") if s in main_states), "PASS")
        passed = len(main_states) - main_states.count("FAIL")
        title = "E1/E2 geometric means" if comparable else "E1 geometric means"
        lines.insert(0, (title, f"{len(main_states)}", passed, status))
        notes = failed + notes
    write(out, "comparison", comparison)
    print(f"\n{'Experiment':38s} measured  passed  status")
    for title, measured, passed, status in lines:
        print(f"{title:38s} {measured:>8s} {passed:7d}  {status}")
    print("".join(f"  {note}\n" for note in notes[:30]), end="")
    if len(notes) > 30:
        print(f"  ... and {len(notes) - 30} more")
    titles = {title for title, *_ in lines}
    missing = [title for _, title, *_ in BOARD if title not in titles]
    for label, gpu in GPUS.items():
        measured = {row["set"] == "main" for row in tables["gpu"].values() if row["gpu"] == label}
        runs = [number for number, slices in (("E1", True), ("E2", False)) if slices not in measured]
        if runs:
            missing.append(f"{'/'.join(runs)} {gpu}")
    if missing:
        print(f"Not run: {', '.join(missing)}")
    print(f"\nAll numbers: {out}/summary.csv and comparison.csv")
    states = {status for *_, status in lines}
    return 1 if "FAIL" in states else 2 if "INCOMPLETE" in states else 0


if __name__ == "__main__":
    sys.exit(main())
