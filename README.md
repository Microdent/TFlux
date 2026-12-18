# TFlux on the AMD Alveo V80: artifact

This is the artifact of the FPGA 2027 paper "TFlux: Spatial Dataflow Acceleration of Tensor Network Contraction for Quantum Supremacy Circuit Simulation". On the V80, TFlux consists of six engines: one with 512 processing elements and five with 256.

## What to reproduce

The paper evaluates 21 contraction paths of four random quantum circuits. Every path is cut into slices of equal cost, so time and energy are measured per slice. As in the paper, these are geometric means within each circuit and then across the circuits:

| | Throughput (±2 %) | Power, scaled to full engine load (±10 %) | Energy efficiency (±10 %) |
|---|---:|---:|---:|
| TFlux on the V80 | 4.36 TFLOP/s | 200 W | 21.8 GFLOP/J |

| TFlux compared with (±10 %) | Speedup, cuTensorNet | Energy reduction, cuTensorNet | Speedup, cuTENSOR | Energy reduction, cuTENSOR |
|---|---:|---:|---:|---:|
| RTX 3090 | 1.92× | 3.35× | 2.06× | 3.56× |
| A100 | 1.56× | 1.95× | 1.49× | 1.82× |
| RTX PRO 6000 | 1.03× | 2.13× | 1.06× | 2.03× |

The experiments follow the evaluation of the paper, Sections 5.2 to 5.5. Each has one command per platform, and E1 and E2 a second one on the V80 for the power of TFlux. The V80 and the GPUs can be on different hosts. Without a card, `./run.sh paper` computes all of their results from our measurements. For a first evaluation, `check`, `paper`, `check-card`, `main`, `power main` and `gpu` on one GPU suffice; the other commands give the further results.

| | Result in the paper | Command | Runs on | Time |
|---|---|---|---|---:|
| E1 | Section 5.2, equal work: Table 4 and Figure 4 | `./run.sh main` | V80 | 5 min |
| | | `./run.sh power main` | V80 | 0.5 h |
| | | `./run.sh gpu MODEL INDEX` | one of the three GPUs | 0.5 h |
| E2 | Section 5.2, slice size and full tasks: Figure 5(b) and Table 5 | `./run.sh slice-size` | V80 | 0.5 h |
| | | `./run.sh power slice-size` | V80 | 0.7 h |
| | | `./run.sh gpu-slice-size MODEL INDEX` | one of the three GPUs | 0.7 h |
| E3 | Sections 5.3 and 5.4, performance analysis and ablation: Figure 5(a) and the bandwidth utilization of TFlux in Table 4, from the regions of all six engines; Table 6 | `./run.sh ablation` | V80 | 20 min |
| E4 | Section 5.5, beyond RCS: the stems of other circuits | `./run.sh beyond-rcs` | V80 | 5 min |

E2 measures the slices of other ranks than 28; those of rank 28 come from E1. Table 7 and the comparison of the gate unit with an accumulating unit (Section 5.5) come from Vivado (`data/`) and need no experiment.

> [!IMPORTANT]
> The commands need the setup of [How to reproduce](#how-to-reproduce) first: on every host the Python environment of step 1, where `./run.sh check` must pass; for the V80 experiments also the card of step 2, with the bitstream and the drivers loaded, where `./run.sh check-card` must pass; for the GPU experiments the GPU environment of step 3.

## How to reproduce

1. **Software** (10 minutes): install the Python environment on the V80 host, or on any x86-64 Linux host for a first look, check it without a card and compute the paper's results from our measurements.
2. **Card**, on the V80 host (15 minutes): build the drivers, load the bitstream, insert the drivers and test the card. These steps depend on the host, so they are single commands to run one at a time.
3. **Experiments**: one command each. They write all data to `results/`.
4. **Comparison**: every experiment ends with a report that sets your numbers next to ours, and `./run.sh figures` draws the paper's figures from both.

### 1. Software

Clone or extract the submitted artifact and run the commands from its root directory. This needs x86-64 Linux with CPython 3.10, for which `tflux/` is compiled. `requirements.txt` fixes the Python packages. The GPU baselines have their own environment (step 3).

```sh
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run.sh check          # compiles one path for both engine sizes and must end with "check passed"
./run.sh paper          # the paper's tables, numbers and figures from our measurements, in results/paper/
```

`./run.sh paper` copies our measurements from `reference/measurements/` to `results/paper/` and recomputes the tables, numbers and figures covered by this artifact, as listed in [reference/README.md](reference/README.md). It checks the tables against `reference/tables/`. Every experiment must PASS. [Scope](#scope) lists the results supplied as tool data and those outside the artifact.

### 2. Card

**Before powering the card**, connect both auxiliary power inputs and check that the server meets AMD's airflow requirements for the V80. Our highest readings were 223 W and 103 °C. The measurement scripts log the sensors and stop at 105 °C or 250 W. Use `--temperature-limit` and `--power-limit` to set lower limits if needed. See [Operating conditions](board/README.md#operating-conditions).

Run the commands for your host one at a time, in the repository's directory, and check the output of each. [board/README.md](board/README.md#card-setup) explains every step, lists the requirements and how to get access to a V80, and says what to do when a step fails.

<details open>
<summary><b>ETH HACC node (recommended)</b>: JTAG through <code>hdev</code>, in the node's login shell</summary>

```sh
(cd drivers/slash && make) && (cd drivers/ami/driver && make) && (cd drivers/ami/api && make) && (cd drivers/ami/app && make)
hdev program bitstream --path $PWD/bitstream/tflux_v80.pdi --device 1 --version 2024.2 --hotplug 1 --remote 0
lspci -nn -d 10ee:      # 10ee:50b4, 10ee:50b5 and 10ee:50b6
hdev program driver --insert $PWD/drivers/ami/driver/ami.ko --remote 0       # answer y, and Ctrl-D if sudo asks for a password
hdev program driver --insert $PWD/drivers/slash/slash.ko --remote 0     # if asked to replace slash: board/README.md
./run.sh check-card     # every test must report PASS, and the measured path no FAIL or INCOMPLETE
```

</details>

<details>
<summary><b>Host with root rights</b>: JTAG with Vivado Lab 2024.2 or later</summary>

The commands take a card at `41:00` as an example; `lspci -D -nn -d 10ee:` shows where yours is.

```sh
(cd drivers/slash && make) && (cd drivers/ami/driver && make) && (cd drivers/ami/api && make) && (cd drivers/ami/app && make)
for f in /sys/bus/pci/devices/0000:41:00.*; do echo 1 | sudo tee $f/remove; done     # the card's functions
sudo rmmod slash ami qdma_pf            # those that lsmod lists
vivado_lab -mode batch -nojournal -nolog -source board/setup/program_jtag.tcl -tclargs $PWD/bitstream/tflux_v80.pdi
echo 1 | sudo tee /sys/bus/pci/rescan
lspci -nn -d 10ee:      # 10ee:50b4, 10ee:50b5 and 10ee:50b6
sudo rmmod ami qdma_pf                  # if the rescan loaded them again
sudo insmod drivers/ami/driver/ami.ko
sudo insmod drivers/slash/slash.ko
./run.sh check-card     # every test must report PASS, and the measured path no FAIL or INCOMPLETE
```

</details>

<details>
<summary><b>Host with root rights</b>: through the card's flash</summary>

This needs AMD's management firmware on the card and AMD's `ami` driver and `ami_tool` on the host, as AVED-based designs have them. Write only a flash partition that is yours or that its owner lets you use. The commands take a card at `65:00.0` and partition 1 as an example.

```sh
(cd drivers/slash && make) && (cd drivers/ami/driver && make) && (cd drivers/ami/api && make) && (cd drivers/ami/app && make)
sudo ami_tool overview                                        # the card's BDF
sudo ami_tool cfgmem_info -d 65:00.0 -t primary               # the partitions: choose one that nobody uses
sudo ami_tool cfgmem_program -d 65:00.0 -t primary -i $PWD/bitstream/tflux_v80.pdi -p 1 -q     # 2 minutes, answer Y
sudo ami_tool device_boot -d 65:00.0 -p 1                     # the card restarts from partition 1
lspci -nn -d 10ee:                                            # 20 seconds later: 10ee:50b4, 10ee:50b5 and 10ee:50b6
sudo systemctl reboot                                         # warm boot, so that the BIOS assigns the larger BARs
```

After the boot, wait half a minute until AMD's drivers have started, then:

```sh
sudo rmmod ami qdma_pf
sudo insmod drivers/ami/driver/ami.ko
sudo insmod drivers/slash/slash.ko
./run.sh check-card     # every test must report PASS, and the measured path no FAIL or INCOMPLETE
```

</details>

### 3. Experiments

On the V80 host:

```sh
./run.sh main                # E1, time (5 min)
./run.sh slice-size          # E2, time (0.5 h)
./run.sh ablation            # E3 (20 min)
./run.sh beyond-rcs          # E4 (5 min)
./run.sh power main          # E1, power (0.5 h)
./run.sh power slice-size    # E2, power (0.7 h)
```

Each command first compiles the programs of its paths on the host, many at a time, and then runs them on the card; most of the time of E2 and of the power of E2 is the compilation of their largest slices. The power measurements replay the paths on all six engines at full load; the other experiments load the card much less. Run them last.

The V80 experiments take about 2.5 hours together, within one HACC booking (at most 5 hours). `--stop-at HH:MM` starts nothing after the next such local time, in all scripts of the command, and an experiment that is started again keeps its finished jobs, also on another node: copy `results/` along.

The GPU commands of E1 and E2 can run on another machine with an RTX 3090 (24 GB), an A100 PCIe (40 GB) or an RTX PRO 6000 Server Edition (96 GB). For an RTX 3090 that nvidia-smi lists as GPU 0:

```sh
conda create -p .gpu-env --override-channels -c conda-forge --file gpu/requirements-conda.txt
conda activate ./.gpu-env
./run.sh gpu rtx3090 0              # E1 (0.5 h)
./run.sh gpu-slice-size rtx3090 0   # E2: larger slices, up to the largest that fit in the GPU's memory (0.7 h)
```

The other models are called `a100` and `rtx_pro_6000`. More in [gpu/README.md](gpu/README.md).

The GPU's results are in `results/gpu-rtx3090`. Copy them into `results/` of the host where you compare, the V80 host for example. From your computer, with both hosts in your SSH configuration:

```sh
scp -r gpu-host:TFlux/results/gpu-rtx3090 .
scp -r gpu-rtx3090 v80-host:TFlux/results/
```

### 4. Comparison with our results

Every experiment ends with the report; `./run.sh report` runs it again, for example after copying the GPU results. It writes your results to `results/tables/` as the same CSV tables that `reference/tables/` holds for ours, and `results/tables/comparison.csv` lists every compared number with its reference, deviation, tolerance and verdict. The report first prints the main results as in the tables above, yours next to ours, and checks them like an experiment. Then it gives every experiment one of these states and names every problem:

- **PASS**: every number is within its tolerance and every slice value is correct, bit for bit on the V80 and within 1e-3 on a GPU.
- **PARTIAL**: the same holds for the paths measured so far.
- **INCOMPLETE**: a job, a value check or a number is missing.
- **FAIL**: a number is outside its tolerance or a slice value is wrong.

`./run.sh figures` draws Figure 4, Figure 5(a) and Figure 5(b) of the paper into `results/figures/`, as PDF and PNG: our results on the left, yours on the right, on the same axes. It names what it leaves out because it has not been measured yet. `scp -r v80-host:TFlux/results/figures .` copies them to your computer.

**What is compared.** The engines execute 82 % to 100 % of a slice's FLOPs, the host the rest. Device times cover the engines' part only. The speedups and energy reductions compare equal work: the GPU's time and energy are scaled to the engines' share. [reference/README.md](reference/README.md) defines all metrics, explains the tolerances and says where the numbers of each table and figure are.

## Scope

| Directory | Content |
|---|---|
| `bitstream/` | The bitstream of TFlux for the V80 and its description |
| `tflux/` | The compiler and the runtime, compiled for CPython 3.10 |
| `board/` | The V80 experiments; the card setup in [board/README.md](board/README.md) |
| `gpu/` | The GPU baselines ([gpu/README.md](gpu/README.md)) |
| `workloads/` | The contraction paths and their data ([workloads/README.md](workloads/README.md)) |
| `analysis/` | The report and the figures |
| `reference/` | Our measurements (`measurements/`) and the tables computed from them (`tables/`), with the definitions and tolerances ([reference/README.md](reference/README.md)) |
| `data/` | What the experiments do not measure, from Vivado, RTL simulation and Nsight Compute ([data/README.md](data/README.md)) |
| `drivers/` | The kernel drivers, from AMD's sources |

The design comes as a bitstream, the compiler and the runtime as compiled Python modules. The experiment scripts, the GPU baselines, the analysis and the kernel drivers are source code.

We do not release the RTL and the sources of the compiler and the runtime, because our follow-up work, which is not yet published, builds on them. The supplied bitstream and compiled modules run every experiment. Some reference measurements used an earlier place-and-route of the same netlist at the same clocks, as documented in [Origin](reference/README.md#origin). The analysis takes three inputs from `data/` as supplied tool data. These cover the resources of the routed design and of two units routed out of context (Vivado, Table 7 and Section 5.5), the HBM bytes and issue cycles of every region program (RTL simulation, Figure 5(a), Sections 5.3 and 5.4), and GPU memory traffic (Nsight Compute, Figure 5(a) and bandwidth utilization). The report combines these inputs with the measurements to compute the corresponding paper results. It also prints numbers derived from the measurements and workloads, including errors against complex128 and region-program sizes. Compilation time and performance-model projections in Sections 5.2 and 5.5 are outside the artifact's scope.

**Badges requested:** Artifacts Available, Artifacts Evaluated - Functional, Results Reproduced.

**License:** MIT. The drivers keep AMD's licenses; see [NOTICE.md](NOTICE.md).
