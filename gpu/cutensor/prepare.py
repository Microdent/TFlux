"""The input of gpu/cutensor/build/stepwise: the steps of a path and the tensors of one slice.

write_program(plan, arrays, s, out) writes:
- program.txt: the modes, the leaves (the tensors of the network) and the steps;
- slice-<s>.bin: the values of the leaves of slice s, complex64, one leaf after the other.

Axes:
- **Leaves.** A leaf keeps its indices without the sliced ones.
- **Steps.** A step's result keeps the free indices of its first operand, then those of its second,
  each in its operand's order.
- **Modes.** Values are stored in C order and cuTENSOR reads them in column order, so a tensor's
  modes are its axes reversed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import slice_network  # noqa: E402


def write_program(plan, arrays, s, out):
    leaves, axes = slice_network(plan, arrays, s)
    for a, b, c in plan["path"]:
        if c != len(axes):
            raise SystemExit(f"step result {c} is not the next tensor id {len(axes)}")
        axes.append(
            [x for x in axes[a] if x not in axes[b]] + [x for x in axes[b] if x not in axes[a]]
        )
    modes = {index: number for number, index in enumerate(sorted(plan["index_dimensions"]))}

    def describe(tensor):
        return " ".join(map(str, [len(axes[tensor]), *(modes[x] for x in axes[tensor][::-1])]))

    lines = ["cutensor-stepwise-program 1", f"modes {len(modes)}"]
    lines += [f"{number} {plan['index_dimensions'][index]}" for index, number in modes.items()]
    lines += [f"leaves {len(leaves)}", *map(describe, range(len(leaves)))]
    lines.append(f"steps {len(plan['path'])}")
    lines += [f"{a} {b} {c} {describe(c)}" for a, b, c in plan["path"]]
    lines.append(f"result {plan['path'][-1][2]}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "program.txt").write_text("\n".join(lines) + "\n")
    (out / f"slice-{s}.bin").write_bytes(b"".join(leaf.tobytes() for leaf in leaves))
