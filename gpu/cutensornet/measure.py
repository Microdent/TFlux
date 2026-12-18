#!/usr/bin/env python3
"""Measure one slice of a path with NVIDIA cuTensorNet on one GPU.

    python3 gpu/cutensornet/measure.py PACKAGE OUT --gpu N [--slice 0] [--warmup 1] [--repeats 5]
        [--energy-seconds 20]

**The network** is the slice network of the path, contracted to its one value. The sliced indices
are fixed to the slice's values and removed.

**cuTensorNet setup:**
- It is given the package's contraction path and no further slicing. The script stops if cuTensorNet
  changes the path.
- COMPUTE_32F on complex64 operands.
- A workspace limit of 90 % of the GPU memory.
- 3 autotuning iterations.

**Timing.** CUDA events bracket each Network.contract call: WARMUP runs, then REPEATS timed runs.

**Energy.** About ENERGY_SECONDS of back-to-back contractions are bracketed by the NVML total-energy
counter.

OUT/result.json is written as by gpu/cutensor/measure.py. The exit status is 3 if the slice does not
fit in the GPU's memory.

Requires cuquantum-python (cuTensorNet 2.x) and cupy; only GPU N (nvidia-smi numbering) is made
visible.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import (  # noqa: E402
    DOES_NOT_FIT,
    EnergyCounter,
    Watch,
    check_idle,
    gpu_environment,
    load_package,
    slice_macs,
    slice_network,
    summarize,
    write_result,
)


def einsum_pairs(path, leaves):
    """The package path's (a, b, c) steps as numpy.einsum_path pairs of operand positions."""
    ids = list(range(leaves))
    pairs = []
    for a, b, c in path:
        i, j = ids.index(a), ids.index(b)
        pairs.append((i, j))
        for position in sorted((i, j), reverse=True):
            ids.pop(position)
        ids.append(c)
    return pairs


def replay(seconds, contract, last_run, pci_bus_id):
    """The energy of one slice, over about ``seconds`` of back-to-back contractions."""
    if seconds <= 0:
        return None
    # One second of contractions tells how many fill the time.
    trial = math.ceil(1e3 / last_run["contract_ms"])
    iterations = max(3, math.ceil(seconds * 1e3 / (contract(trial)[0] / trial)))
    counter = EnergyCounter(pci_bus_id)
    before = counter.millijoules()
    begun = time.perf_counter()
    milliseconds, value = contract(iterations)
    wall = time.perf_counter() - begun
    joules = (counter.millijoules() - before) / 1e3
    counter.close()
    return dict(
        iterations=iterations,
        target_seconds=seconds,
        event_ms_per_slice=milliseconds / iterations,
        wall_ms_per_slice=wall * 1e3 / iterations,
        energy_j=joules,
        energy_j_per_slice=joules / iterations,
        mean_power_w=joules / wall,
        value=value,
    )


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
        "--memory-limit", default="90%", help="cuTensorNet workspace limit (bytes or percent)"
    )
    ap.add_argument(
        "--allow-busy", action="store_true", help="measure even if the GPU runs other work"
    )
    args = ap.parse_args()
    plan, arrays = load_package(args.package)
    state = check_idle(args.gpu, args.allow_busy)
    os.environ.update(gpu_environment(state))  # before CUDA is initialized
    import cupy as cp
    import cuquantum
    from cuquantum import tensornet as tn
    from cuquantum.bindings import cutensornet as ctn
    from cuquantum.memory import MemoryLimitExceeded

    if cp.cuda.runtime.getDeviceCount() != 1:
        sys.exit("exactly one visible CUDA device is required")
    leaves, indices = slice_network(plan, arrays, args.slice)
    codes = {}
    operands = []
    for leaf, names in zip(leaves, indices):
        operands += [cp.asarray(leaf), [codes.setdefault(name, len(codes)) for name in names]]
    operands.append([])
    stream = cp.cuda.Stream(non_blocking=True)
    options = tn.NetworkOptions(
        compute_type=cuquantum.ComputeType.COMPUTE_32F,
        memory_limit=args.memory_limit,
        blocking="auto",
    )
    network = tn.Network(*operands, options=options, stream=stream)
    pairs = einsum_pairs(plan["path"], len(leaves))

    def contract(count=1):
        """Time of ``count`` back-to-back contractions (ms, between CUDA events) and the value."""
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record(stream)
        for _ in range(count):
            result = network.contract(stream=stream)
        stop.record(stream)
        stop.synchronize()
        milliseconds = cp.cuda.get_elapsed_time(start, stop)
        value = result.get().reshape(())
        return milliseconds, [float(value.real), float(value.imag)]

    try:
        begun = time.perf_counter()
        path, info = network.contract_path(optimize=tn.OptimizerOptions(path=pairs, slicing=[]))
        if [tuple(map(int, step)) for step in path] != pairs:
            sys.exit("cuTensorNet changed the package's contraction path")
        planning_seconds = time.perf_counter() - begun
        begun = time.perf_counter()
        network.autotune(iterations=3, stream=stream)
        stream.synchronize()
        autotune_seconds = time.perf_counter() - begun
        with Watch(args.gpu) as watch:
            runs = []
            for run in range(args.warmup + args.repeats):
                milliseconds, value = contract()
                warmup = run < args.warmup
                runs.append(dict(run=run, warmup=warmup, contract_ms=milliseconds, value=value))
            energy = replay(args.energy_seconds, contract, runs[-1], cp.cuda.Device(0).pci_bus_id)
    except (MemoryLimitExceeded, cp.cuda.memory.OutOfMemoryError) as error:
        print(f"cuTensorNet: {error}", file=sys.stderr)
        sys.exit(DOES_NOT_FIT)
    timed = [run for run in runs if not run["warmup"]]
    if len({tuple(run["value"]) for run in timed}) != 1:
        sys.exit("the timed runs gave different values")
    if energy and energy["value"] != timed[-1]["value"]:
        sys.exit("the energy replay's value differs from the timed runs'")
    record = dict(
        software="cutensornet",
        path=args.package.name,
        slice=args.slice,
        gpu=dict(before=state, during=watch.report()),
        macs_per_slice=slice_macs(plan),
        value=timed[-1]["value"],
        runs=runs,
        energy=energy,
        energy_j_per_slice=energy["energy_j_per_slice"] if energy else None,
        mean_power_w=energy["mean_power_w"] if energy else None,
        library=dict(
            cuquantum=cuquantum.__version__, cutensornet=ctn.get_version(), cupy=cp.__version__
        ),
        optimizer=dict(
            planning_seconds=planning_seconds,
            autotune_seconds=autotune_seconds,
            largest_intermediate=float(info.largest_intermediate),
            opt_cost=float(info.opt_cost),
            workspace_bytes=network.workspace_scratch_size,
        ),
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
