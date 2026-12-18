# Workloads

| Directory | Content | Used by |
|---|---|---|
| `main/` | The paper's 21 paths of random quantum circuits | E1 |
| `slice_size/` | Path 1 of m20 at slice ranks 25 to 27 and 29 to 31, and path 1 of zcz at slice ranks 30 to 32 | E2 |
| `ablation/` | Path 1 of each circuit, the prepared layouts of the variant `tar` and the expected slice values of every variant | E3 |
| `beyond_rcs/` | The stems of a kicked Ising circuit and two QAOA circuits (Section 5.5) | E4 |
| `golden/` | Recorded command streams of one small path | `./run.sh check-card` |
| `gpu/` | The 21 paths as packages for the GPU baselines, also with the larger slices that the GPUs measure | E1, E2 |

## A path

A path is a directory with:
- `plan.json`: the contraction path, divided into the regions that the engines execute;
- `inputs/`: the tensors of the circuit's network;
- `expected.json`: the bit-exact values of a few slices, from a software model of the engines.

`index.json` of a set lists its paths with the circuit, the slice rank, the number of slices, the FLOPs per slice and the number of regions. A path that needs another runner, or more HBM than one engine has, also has its engines, HBM leases and slices there. `"power": false` marks the slices of `slice_size/` whose power the paper does not use: Figure 5(b) shows their throughput only, and E2 measures their time alone.

A package in `gpu/` has the same contraction path as a list of steps (`plan.json`) and the values of the tensors (`arrays.json`). Packages of one path with different slices share the tensors. The `index.json` of `gpu/` also gives the device memory that the tensors of the largest step take (`memory_gib`), and the value of slice 0, computed in double precision on a CPU.

## Names

A name is the circuit and a number, for example `m12-path3`:
- `m10`, `m12`, `m20`: the 10-, 12- and 20-cycle random circuits on Sycamore-53;
- `zcz`: the 24-cycle random circuit on Zuchongzhi-60.

Path 1 of a circuit is its representative path: E2 and E3 use it. `m20-path1-r25` is the same contraction path, cut into slices of rank 25 instead of 28. The name without a rank always means the slices that TFlux executes in E1.

`beyond_rcs/` has:
- `ki127-s8`: the kicked Ising model on the 127-qubit heavy-hex lattice with 8 Trotter steps;
- `qaoa-n60-p4` and `qaoa-n80-p3`: QAOA with 60 qubits and 4 layers, and with 80 qubits and 3 layers.
