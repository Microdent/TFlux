# GPU baselines

The paper compares TFlux with two NVIDIA libraries on three GPUs. Both contract the same slices along the same paths as TFlux, in FP32:
- `cutensor/`: one cuTENSOR call per contraction step (C++);
- `cutensornet/`: one cuTensorNet network with the contraction path given (Python).

## Requirements

| GPU of our measurements | Power limit | Name in the commands |
|---|---:|---|
| RTX 3090, 24 GB | 350 W | `rtx3090` |
| A100 PCIe, 40 GB | 250 W | `a100` |
| RTX PRO 6000 Blackwell Server Edition, 96 GB | 600 W | `rtx_pro_6000` |

The commands also run on other variants, for example an A100 SXM or an RTX PRO 6000 Max-Q. Their power limits and clocks differ, so their times and energies can be further from ours than the tolerance of 10 %.

The GPU must be idle. `requirements-conda.txt` pins the versions that we used: CUDA 13.0, cuTENSOR 2.8.1, cuTensorNet 2.13.0 with cuquantum-python 26.06, CuPy 14.2 and Python 3.12. The environment takes 6 GB. CUDA 13 needs a recent driver; we used 610.43.02 on the RTX 3090, 580.105.08 on the A100, and 610.43.02 and, for the largest slices, 595.112.07 on the RTX PRO 6000. The requirements file says what to change for an older driver.

## E1: equal work

```sh
conda create -p .gpu-env --override-channels -c conda-forge --file gpu/requirements-conda.txt
conda activate ./.gpu-env
./run.sh gpu rtx3090 0
```

The last argument is the GPU's number in nvidia-smi. The command builds the cuTENSOR program and runs both libraries on the 21 paths with the slices that TFlux executes, 42 runs in about half an hour. The results go to `results/gpu-rtx3090`. When it is started again, it keeps the finished runs.

**One run.** Slice 0 runs once as a warm-up and 5 times timed. Then it repeats for at least 20 seconds between two readings of the GPU's NVML energy counter. The time of the slice is the lower of the median timed run and the mean of the repetition, which favors the GPU. The energy covers the whole board, without the host.

**Idle GPU.** A run starts only on an idle GPU: no process, less than 1 GiB of memory used and at most 5 % utilization in nvidia-smi, checked for up to 30 seconds. On a busy GPU the command stops and names it; run the same command again when the GPU is idle, or on another idle GPU, and it goes on with the runs that are missing. If a process appears during a run, the run is repeated. Every `result.json` also has the GPU's clocks, power and temperature during the run, and how often a power or temperature limit lowered the clocks.

## E2: slice size

```sh
./run.sh gpu-slice-size rtx3090 0
```

A GPU has more memory than one engine of TFlux, so it can also execute larger slices. This command measures:
- every path with the largest slices that fit in the GPU's memory, with both libraries;
- path 1 of m20 at every slice rank up to the largest that fits, with cuTensorNet (Figure 5(b)).

Table 5 takes the largest slices of m20 and zcz with cuTensorNet. The command runs only configurations listed in `reference/tables/gpu.csv`. If a rank does not fit, the runner records `does-not-fit` and tries the next smaller rank with a reference. Copy the entire GPU results directory so the report can identify these fallbacks. It lists them in `largest_slices.csv` and compares largest-slice performance only at matching ranks.

| Largest slice rank | m10 | m12 | m20 | zcz |
|---|---:|---:|---:|---:|
| RTX 3090, 24 GB | 26 to 30 | 30 | 30 | 30 |
| A100, 40 GB | 26 to 31 | 31 | 31 | 31 |
| RTX PRO 6000, 96 GB | 26 to 32 | 32 | 32 | 32 |

Paths 1 to 8 of m10 fit without slicing, at rank 26 or 27.

Larger slices also mean fewer slices and less work in total, because the slices of a path repeat a part of its contractions. `slice_size.csv` of the report therefore lists the number of slices next to the throughput.
