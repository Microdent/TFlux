"""Shared helpers of the GPU baselines: packages, slices, the state of the GPU and result files.

A contraction package (workloads/gpu/<path>/) holds plan.json and the values of the network's
tensors, arrays.json. Packages of the same path share one arrays.json. The two baselines differ only
in how they execute the same thing: the slice network of one path, contracted along the package's
path.
- gpu/cutensor runs it stepwise, one cuTENSOR call per step.
- gpu/cutensornet runs it as one cuTensorNet network.

The measurements need an idle GPU: check_idle looks at it before a run, Watch during the run.
"""

import ctypes
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Exit status of a measurement if the slice does not fit in the GPU's memory, and if the GPU is busy.
DOES_NOT_FIT = 3
BUSY = 4
# A GPU on which more memory is in use holds another program, also if nvidia-smi does not list it:
# in a container, nvidia-smi does not show the processes outside.
IDLE_MEMORY_MIB = 1024
# Why a GPU lowers its clocks: bits of nvidia-smi's clocks_event_reasons.active.
CLOCK_LIMITS = {"power": 0x04 | 0x80, "temperature": 0x20 | 0x40, "hardware": 0x08}


class EnergyCounter:
    """NVML total-energy counter (mJ since driver load) of the GPU with the given PCI bus id."""

    def __init__(self, pci_bus_id):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self._check(self.lib.nvmlInit_v2(), "nvmlInit_v2")
        self.handle = ctypes.c_void_p()
        self._check(
            self.lib.nvmlDeviceGetHandleByPciBusId_v2(
                pci_bus_id.encode(), ctypes.byref(self.handle)
            ),
            "nvmlDeviceGetHandleByPciBusId_v2",
        )

    @staticmethod
    def _check(status, name):
        if status != 0:
            raise RuntimeError(f"{name} failed with NVML status {status}")

    def millijoules(self):
        value = ctypes.c_ulonglong()
        self._check(
            self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(value)),
            "nvmlDeviceGetTotalEnergyConsumption",
        )
        return value.value

    def close(self):
        self.lib.nvmlShutdown()


def load_package(package):
    """(plan, arrays): plan.json and the leaf tensors, complex64 arrays shaped by their indices."""
    package = Path(package)
    plan = json.loads((package / "plan.json").read_text())
    document = json.loads((package / plan["arrays"]["file"]).read_text())
    if document.get("order", "C") != "C":
        raise SystemExit(f"{package}: the arrays must be in C order")
    arrays = []
    for tensor in document["tensors"]:
        pairs = np.asarray(tensor["values"], dtype=np.float64).reshape(-1, 2)
        # float64 -> float32 rounds to nearest, as the stepwise executor's input does.
        values = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
        arrays.append(values.reshape(tuple(tensor["shape"])))
    if plan.get("output_indices"):
        raise SystemExit("only closed networks (one amplitude per slice) are supported")
    return plan, arrays


def slice_count(plan):
    count = 1
    for index in plan["slice_indices"]:
        count *= plan["index_dimensions"][index]
    return count


def slice_digits(plan, s):
    """Values of the sliced indices in slice s: mixed radix, first sliced index most significant."""
    if not 0 <= s < slice_count(plan):
        raise SystemExit(f"slice {s} is outside 0..{slice_count(plan) - 1}")
    digits = {}
    for index in reversed(plan["slice_indices"]):
        dim = plan["index_dimensions"][index]
        digits[index] = s % dim
        s //= dim
    return digits


def slice_network(plan, arrays, s):
    """(arrays, index lists) of the leaves of slice s: the sliced indices fixed and removed."""
    digits = slice_digits(plan, s)
    leaves, indices = [], []
    for array, tensor in zip(arrays, plan["tensors"]):
        selector = tuple(digits.get(index, slice(None)) for index in tensor["indices"])
        leaves.append(np.ascontiguousarray(array[selector]))
        indices.append([index for index in tensor["indices"] if index not in digits])
    return leaves, indices


def slice_macs(plan):
    """Complex multiply-accumulates of one slice: 2^|modes of both operands| per path step."""
    sliced = set(plan["slice_indices"])
    live = [frozenset(t["indices"]) - sliced for t in plan["tensors"]]
    total = 0
    for a, b, _ in plan["path"]:
        total += 2 ** len(live[a] | live[b])
        live.append(live[a] ^ live[b])
    return total


def nvidia_smi(gpu, query, fields, *options):
    """Command that prints the fields of a GPU or of its processes as CSV."""
    return [
        "nvidia-smi",
        f"--id={gpu}",
        f"--query-{query}={','.join(fields)}",
        "--format=csv,noheader,nounits",
        *options,
    ]


def gpu_state(gpu):
    """What nvidia-smi says about a GPU now."""

    def ask(query, fields):
        done = subprocess.run(
            nvidia_smi(gpu, query, fields), capture_output=True, text=True, check=True
        )
        return [line.split(", ") for line in done.stdout.splitlines() if line.strip()]

    fields = ["name", "uuid", "driver_version", "enforced.power.limit", "memory.total"]
    fields += ["memory.used", "utilization.gpu", "temperature.gpu"]
    (name, uuid, driver, limit, total, used, utilization, temperature), *_ = ask("gpu", fields)
    return dict(
        name=name,
        uuid=uuid,
        driver=driver,
        power_limit_w=float(limit),
        memory_mib=int(total),
        memory_used_mib=int(used),
        utilization_percent=int(utilization),
        temperature_c=int(temperature),
        processes=len(ask("compute-apps", ["pid"])),
    )


def is_idle(state):
    return (
        state["processes"] == 0
        and state["memory_used_mib"] < IDLE_MEMORY_MIB
        and state["utilization_percent"] <= 5
    )


def check_idle(gpu, allow_busy=False, wait_seconds=30):
    """State of the GPU once it runs nothing else. A measurement that just ended still shows for a
    moment, so this waits for up to ``wait_seconds``. Then it ends the program."""
    end = time.monotonic() + wait_seconds
    while not is_idle(state := gpu_state(gpu)) and time.monotonic() < end:
        time.sleep(1)
    if not is_idle(state) and not allow_busy:
        print(f"GPU {gpu} is busy: {state}", file=sys.stderr)
        raise SystemExit(BUSY)
    return state


def gpu_environment(state):
    """Environment that shows exactly this GPU to CUDA."""
    return dict(os.environ, CUDA_VISIBLE_DEVICES=state["uuid"])


class Watch:
    """Watches the GPU twice per second while a measurement runs, as a context manager:

        with Watch(gpu) as watch:
            ...
        watch.report()

    The two nvidia-smi processes only read counters and do not use the GPU."""

    FIELDS = ("utilization.gpu", "clocks.sm", "clocks.mem", "power.draw", "temperature.gpu")

    def __init__(self, gpu):
        fields = [*self.FIELDS, "clocks_event_reasons.active"]
        self.commands = [
            nvidia_smi(gpu, "gpu", fields, "-lms", "500"),
            nvidia_smi(gpu, "compute-apps", ["pid"], "-lms", "500"),
        ]

    def __enter__(self):
        self.files = [tempfile.TemporaryFile("w+") for _ in self.commands]
        self.processes = [
            subprocess.Popen(command, stdout=file, stderr=subprocess.DEVNULL)
            for command, file in zip(self.commands, self.files)
        ]
        return self

    def __exit__(self, *_):
        self.lines = []
        for process, file in zip(self.processes, self.files):
            process.terminate()
            process.wait()
            file.seek(0)
            self.lines.append(file.read().splitlines())
            file.close()

    def report(self):
        """Clocks, power and temperature over the samples in which the GPU was busy, the share of
        these samples in which something limited the clocks, and the number of other processes: one
        process is the measurement itself."""
        samples, pids = self.lines
        rows = []
        for line in samples:
            fields = line.split(", ")
            try:
                rows.append([*map(float, fields[:-1]), int(fields[-1], 16)])
            except ValueError:  # cut off at the end, or a field that this GPU does not have
                continue
        rows = [row for row in rows if row[0] >= 50] or rows
        report = dict(
            samples=len(rows),
            other_processes=max(0, len({line for line in pids if line.strip().isdigit()}) - 1),
        )
        if rows:
            _, clocks, memory, power, temperature, reasons = zip(*rows)
            report |= dict(
                sm_clock_mhz=statistics.median(clocks),
                sm_clock_min_mhz=min(clocks),
                memory_clock_mhz=statistics.median(memory),
                power_w=statistics.median(power),
                temperature_max_c=max(temperature),
                limited_by={
                    name: sum(1 for r in reasons if r & bits) / len(rows)
                    for name, bits in CLOCK_LIMITS.items()
                },
            )
        return report


def summarize(timed_ms, replay_ms_per_slice):
    """Time of one slice: the median timed run, or the replay's mean per slice if that is lower."""
    median = statistics.median(timed_ms)
    best = min(median, replay_ms_per_slice) if replay_ms_per_slice else median
    return dict(
        time_s=best / 1e3,
        timed_median_ms=median,
        replay_ms_per_slice=replay_ms_per_slice,
        timed_relative_std=statistics.pstdev(timed_ms) / statistics.mean(timed_ms),
    )


def write_result(out, record):
    """OUT/result.json, with the time (UTC) at which the measurement ended."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    record["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "result.json").write_text(json.dumps(record, indent=1) + "\n")
