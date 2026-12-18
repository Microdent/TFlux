#!/usr/bin/env python3
"""Start a TFlux runner, a compiled module of tflux.runner, with the given arguments.

    python3 board/run.py COMMAND [ARGUMENT ...]

COMMAND is one of: check, slices, lease, split, record, replay, ablation, reset.
`python3 board/run.py COMMAND --help` describes the arguments of each.
"""
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The slice values are compared bit for bit with the recorded ones, so the host's share of a slice
# (complex128 contractions in numpy) must give the same bits on every CPU. numpy's OpenBLAS picks
# its kernels by CPU, and its AVX-512 kernels round differently from its AVX2 ones: the runners use
# the AVX2 kernels on every host, as when the values were recorded. Set before numpy is loaded.
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
COMMANDS = (
    "check",
    "slices",
    "lease",
    "split",
    "record",
    "replay",
    "ablation",
    "reset",
)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    command = sys.argv.pop(1)
    sys.path.insert(0, str(ROOT))
    sys.argv[0] = f"{Path(__file__).name} {command}"
    sys.exit(importlib.import_module(f"tflux.runner.{command}").main())


if __name__ == "__main__":
    main()
