# Reference results

Our results, in two forms:
- `measurements/`: our measurements, in the layout that `run.sh` gives `results/` (below);
- `tables/`: the tables that `analysis/report.py` computes from them.

`./run.sh report` computes the same tables from your measurements, writes them to `results/tables/` and compares them with `tables/`. `./run.sh figures` draws Figure 4 and Figure 5 from both. `./run.sh paper` needs no card: it computes the tables, numbers and figures again from `measurements/` and checks them against `tables/`.

What the experiments do not measure, the resources from Vivado, the region programs from RTL simulation and the GPUs' memory traffic from Nsight Compute, is in [data/](../data/README.md). Paths below are relative to the repository.

## Measurements

| Experiment | Directory in `reference/measurements/` | Content |
|---|---|---|
| E1 | `main/time/` | `summary.json`, per path: the engine cycles and multiply-accumulates of every measured slice, its value and the checks of the values |
| E1 | `main/power/` | `summary.json`, per path: the card's power and Device temperature during the replay, the idle power before and after it, the busy fraction and average clock of every engine, and the checks |
| E1, E2 | `gpu-rtx3090/`, `gpu-a100/`, `gpu-rtx_pro_6000/` | `summary.csv`, per run: the time, energy and power per slice and the slice value |
| E2 | `slice-size/time/`, `slice-size/power/` | as for E1; the power for the slices of Table 5 only |
| E3 | `ablation/` | `summary.json`, per variant and path: the device time of every engine and the check of the value; `<variant>-<path>/e<k>/result.json`: the cycles of every region on engine k, for the variants `tflux` and `stepwise` |
| E4 | `beyond-rcs/time/` | as `main/time/` |

They hold the fields that the artifact's scripts write; our own scripts recorded more, such as file names and hosts, which are left out. Most GPU runs were made with an earlier version of `gpu/` that did not record the clocks and temperatures; these columns are empty in their rows.

## Where the paper's numbers are

| Paper | File | Columns or rows |
|---|---|---|
| Table 2: slice rank, slices, GFLOP per slice | `workloads/main/index.json` | `slice_rank`, `n_slices`, `flops_per_slice` |
| Table 2: engine FLOP share | `reference/tables/time.csv` | `engine_share` |
| Table 2: regions and engine steps of the representative path | printed by the report under "Further numbers of the paper" | from `workloads/main/<path>/plan.json` |
| Table 4: speedup, energy reduction; the text of Section 5.2: throughput, power, energy efficiency | `reference/tables/summary.csv` | `geomean`, `min`, `max`; `above_1` is the number of paths on which TFlux is faster; the report prints the ranges of the text and how far apart the two GPU libraries are |
| Table 4: FoP of the GPUs | `reference/tables/summary.csv` | geomean `tflops` over the peak of Table 3; the report prints it |
| Table 4: bandwidth utilization on the four representative paths | `reference/tables/bandwidth.csv` | `bandwidth_util` of `TFlux` (the whole card) and of every GPU and software |
| Figure 4 | `reference/tables/time.csv`, `power.csv`, `gpu.csv` | `tflops` and `gflop_per_j` per path; `./run.sh figures` draws it |
| Table 5 and the text of Section 5.2: full tasks, engine count versus slice size | `reference/tables/fulltask.csv` | `flops_share`, `speedup` and `energy_reduction` relative to TFlux on six engines with rank-28 slices, per path, system and rank; the report prints the ratios of the text |
| Section 5.2: the largest slices of the GPUs | `reference/tables/summary.csv`, `largest_slices.csv` | `largest_tflops` against `tflops` of the same GPU and software; `flops_share` of `rtx_pro_6000`, mean over the paths of a circuit |
| Figure 5(a) | `reference/tables/roofline.csv` | `intensity_over_ridge` and `fraction_of_peak` of cuTensorNet and of TFlux on the four paths (`region` empty) and on their 51 regions; `time_share`: a region's share of the engine time |
| Figure 5(b) | `reference/tables/slice_size.csv` | `tflops` of `m20-path1`, one row per rank and system |
| Section 5.3: arithmetic intensity of the GPUs and of TFlux, HBM traffic of step-by-step execution, the regions right of the ridge point | `reference/tables/bandwidth.csv`, `roofline.csv` | `intensity`; `traffic_over_tflux` of `TFlux, step by step`; the report counts the regions and their share of the engine time |
| Table 6: speedup of TFlux over each variant | `reference/tables/ablation.csv` | `time_over_tflux` of `stepwise` (RRS), `tar` (TAR), `fixed` (GSDC) and `caat` (contraction-at-a-time baseline) |
| Table 7: resources | `reference/tables/resources.csv` | one row per block; the report also prints the shares in the text and the two factors of the FoP |
| Section 5.5: GU against an accumulating unit | `data/vivado/unit_comparison.csv` | `luts`, `ffs`, `dsps`; the report prints the ratios |
| Section 5.5: stems of other circuits | `reference/tables/time.csv` | `tflops` and `engine_share` of `ki127-s8`, `qaoa-n60-p4` and `qaoa-n80-p3`; the report prints the Amdahl bounds |
| Numbers of the text: error against complex128, regions and engine steps of the 21 paths, steps that need a permutation without TAR, PEs that multiply-accumulate while the array issues, the bound of step-by-step execution | printed by the report under "Further numbers of the paper" | from the measurements, `workloads/` and `data/rtl-simulation/regions.csv` |
| Both engine sizes give bit-identical results | `reference/tables/time.csv` | `values_correct` |

Geometric means are taken within each circuit first and then across the four circuits. `python3 analysis/report.py --help` explains every column.

## Metrics

**Time of a slice on an engine.** The sum of the engine's run times of the slice's regions, start to done, counted by the engine. Host preparation, transfers and the steps that the host executes are not included.

**Time of a slice on the card** (`card_seconds`). The six engines work on different slices, so the card's rate is the sum of the engines' rates: 1 / sum over the engines of (clock / cycles per slice).

**Work of the engines** (`engine_share`). The engines execute 82 % to 100 % of a slice's FLOPs on the 21 paths, and more than 99 % on 17 of them. Only these FLOPs count in the throughput and the energy efficiency of TFlux.

**Speedup and energy reduction.** A GPU executes the whole slice, the engines only their share of it. The tables hold two comparisons:
- `speedup` and `energy_reduction` compare equal work. The GPU's time and energy are multiplied by `engine_share` before they are divided by those of TFlux.
- `speedup_whole_slice` and `energy_reduction_whole_slice` take the GPU's time and energy as they are. This compares a host with a V80 to a host with a GPU, and it assumes that the host finishes its steps while the engines work on other slices.

The scripts of this artifact do not overlap the host's steps with the engines. In a separate measurement of these steps, a 32-core CPU kept up with the card on 18 of the 21 paths. On the other three it did not. There, the host would also have to read 13 to 41 GB/s from the card, and a PCIe Gen4 x8 link offers less than 16 GB/s.

**Largest slices.** TFlux executes slices of rank 25 to 28 on the 21 paths, and the GPUs execute the same ones in this comparison. A GPU has more memory than one engine, so `largest_slices.csv` compares TFlux with the GPUs on the largest slices that fit, for the paths that were measured with them. There, `tflops_ratio` and `gflop_per_j_ratio` are the throughput and the energy efficiency of TFlux over those of the GPU, each with its own slices. They compare the rate of the work, not the time of a whole circuit: larger slices also mean fewer slices and less work in total.

**Power.** For TFlux, the whole card, read from its management controller. For a GPU, the whole board, read through NVML. The host's power is excluded on both sides. While the engines replay a path, the host's uploads between the passes leave them idle for part of the time, so `power.csv` scales the replay's power to full engine load, as the paper does: `power_w = idle_w + (replay_w - idle_w) / duty`. `duty` is the share of the engines' PE cycles at their clocks that the replay used, and `idle_w` is the card's idle power after the replay, raised to the temperature of the replay by 0.55 W per °C (measured on the card). Energy and energy efficiency use `power_w`.

**Arithmetic intensity and bandwidth utilization.** The intensity is FLOPs over off-chip bytes, the bandwidth utilization bytes / time / bandwidth. For TFlux: the whole card in E3. Every engine executes slices at the rate clock / cycles and moves the HBM bytes of its region programs (`data/rtl-simulation/regions.csv`, which holds the programs of both engine sizes) at that rate; the card adds the FLOP and byte rates of its six engines, per path and per region, against the 176 GB/s of all their HBM ports (Table 3). For a GPU: the FLOPs of the whole slice, its DRAM bytes (`data/nsight-compute/gpu_traffic.csv`), its time from E1 and its bandwidth from Table 3. In Figure 5(a), every point is divided by the ridge point and the peak of its card; the six engines peak at 5.78 TFLOP/s (8,008 DSP58s, 2 FLOPs per cycle, at their clocks), so the card's ridge point is 32.8 FLOP/B. A region's `time_share` is its share of the engine time, the mean over the engines of its cycles over those of the path. `traffic_over_tflux` compares the tensor data of step-by-step execution with that of TFlux (`tensor_bytes`, B_region in Section 4.2), without the engines' instruction records.

## Tolerances

| Quantity | Tolerance | Why it varies |
|---|---|---|
| Slice values on the engines | none, bit-exact | Every value equals `expected.json` and is the same on both engine sizes. |
| Slice values on the GPUs | 1e-3 relative | FP32 rounding; our largest error is 1.7e-5. |
| Time and throughput of TFlux, ablation | 2 % | The compute cycles are fixed, but HBM refresh and arbitration are not. The cycles of a slice differ by at most 0.33 % between our two campaigns. |
| Power and energy of TFlux | 10 % | Leakage grows by about 0.5 W per °C, so the power depends on the card's cooling. Compare `device_c` in `power.csv`. |
| Time and energy of the GPUs, speedup, energy reduction | 10 % | They depend on the GPU, its driver and its clocks. On one RTX 3090, our cuTENSOR times varied by up to 4 %. |
| Arithmetic intensity, HBM traffic | 0.1 % | Set by the slices and the region programs: the engines' times only weight the programs of the two engine sizes, whose bytes per path differ by at most 0.11 %. The report checks that the regions and their multiply-accumulates are those of `data/rtl-simulation/regions.csv`. |
| Bandwidth utilization | 2 % on TFlux, 10 % on the GPUs | As the time. |
| Full tasks: speedup and energy reduction | 10 % | As those of the GPUs; the FLOPs of a full task are fixed (0.1 %). |

The main results compare geometric means with the same tolerances, the power of the GPUs included, and count like an experiment; they are PARTIAL while a metric lacks paths. A number that is not finite counts as missing. A row without a reference is not compared, but its slice values must be correct. Rows with wrong slice values are left out of the summaries, the slice ranks, Table 5 and Figure 5(a), and a derived number is left empty unless all its inputs have correct values: the energy of TFlux needs its time and power, a speedup the times of TFlux and the GPU, an energy reduction all three. Table 5 needs E2 as well. Board results made with another bitstream than `bitstream/tflux_v80.pdi` are INCOMPLETE. If a GPU cannot hold our largest slices, `largest_slices.csv` takes the largest that it measured, and the report names the rank.

## Origin

**Bitstream.** The power (E1 and E2) and the slices of rank 31 and 32 were measured with this repository's bitstream. The other times and the ablation were measured with an earlier place-and-route of the same netlist at the same clocks. One slice of every path of the paper ran on both engine sizes of both bitstreams: on engines of equal clock, the cycles differ by at most 0.33 % (median 0.01 %). Our records therefore name no bitstream; the report would exclude the times of the earlier place-and-route otherwise.

**GPUs.** An RTX 3090 (power limit 350 W), an A100 PCIe 40 GB (250 W) and an RTX PRO 6000 Blackwell Server Edition (600 W). Every run started on an idle GPU. A repetition of the RTX 3090 runs of E1 and E2 on a second card of the same host differed by at most 0.8 % in time and 2.0 % in energy.

**GPU software.** CUDA 13.0, cuTENSOR 2.8.1, cuTensorNet 2.13.0 with cuquantum-python 26.06 and CuPy 14.2 on all three GPUs. Driver 610.43.02 on the RTX 3090, 580.105.08 on the A100, and 610.43.02 and, for the largest slices, 595.112.07 on the RTX PRO 6000.
