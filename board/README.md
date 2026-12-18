# Board experiments

This directory holds the measurement scripts and, in `setup/`, the Vivado script that loads the bitstream over JTAG. `./run.sh` starts the measurements with the right arguments; `python3 board/measure_time.py --help` and the other help texts describe every option and output file.

## Requirements

**Card.** An AMD Alveo V80, in one of these places:
- an ETH Zurich HACC V80 node (recommended);
- a Linux host with root rights that can load the bitstream into the card over JTAG (the card's USB-JTAG cable connected to the host, and Vivado Lab 2024.2 or later) or through the card's flash (AMD's AVED management firmware on the card, AMD's `ami` driver and `ami_tool` on the host).

**Host software:**
- x86-64 Linux; we used Ubuntu 22.04 with kernel 6.8;
- gcc, make and the headers of the running kernel, for the drivers;
- CPython 3.10 with the packages of `requirements.txt`, among them numpy 2.2.6. `tflux/` is compiled for CPython 3.10, other versions cannot import it. The host computes part of every slice with numpy's OpenBLAS, and `board/run.py` selects the same OpenBLAS kernels (AVX2) on every CPU, so that the slice values are bit-identical to the recorded ones.

**Host resources.** 32 GB of memory and 20 GB of free disk space in `/tmp` for working files. `--scratch DIR` uses another directory.

## Access to a V80

V80 cards are available in the ETH Zurich Heterogeneous Accelerated Compute Clusters (HACC):
- Apply for an account at https://www.amd-haccs.io/. Approval can take up to two weeks.
- Also ask for JTAG programming rights on the V80 nodes, which loading the TFlux bitstream needs.
- A node is booked for at most 5 hours at a time.

If this is not possible, contact us through HotCRP and we will arrange access to a V80 host.

## Operating conditions

TFlux keeps almost all DSPs of the card busy, so the card runs hot under full load. These are our readings in a server with forced air cooling:

| | Mean of a path in the power replay of E1 | Highest reading | Rating of the card |
|---|---:|---:|---|
| Card power | 150 to 207 W | 223 W | 190 W thermal design power |
| Device temperature | 70 to 99 °C | 103 °C | its firmware calls 100 °C critical and 105 °C fatal |

- Use a server chassis with the airflow that AMD specifies for the passively cooled V80.
- Connect both auxiliary 12 V power inputs of the card. Under full load the card draws more than the PCIe slot and one input can deliver. In our server the second input carried up to 7.8 A. `sensors.jsonl` logs the current of each input (`12V_AUX1`, `12V_AUX2`). A reading near 0 A on one of them while the other carries current means that its cable is missing or unpowered, and the scripts start nothing. With one input, our card dropped off PCIe within two seconds of the power replay in E1.
- Every script logs the card's sensors once a second to `sensors.jsonl` in its output directory.
- A script stops the measurement at a Device temperature of 105 °C, the fatal level of the card's firmware, at a card power of 250 W, or when the sensors can no longer be read. It starts nothing if they cannot be read at all. After a stop, improve the cooling and start the command again: it keeps the finished jobs.
- `--temperature-limit` and `--power-limit` change the two limits, for example to lower ones on your own card.

## Card setup

How a card is loaded depends on the host: its access rights, its tools and the design that the card holds. This section is therefore a list of commands to run one at a time, each followed by a check, and not a script. Run them in the repository's directory.

### The steps

1. **Build the drivers** for the running kernel, once: `slash.ko` (AMD SLASH: register windows and DMA), `ami.ko` (AMD's management driver: the card's sensors) and `ami_tool`.
2. **Load the bitstream** `bitstream/tflux_v80.pdi` in one of two ways:
   - **over JTAG**: the bitstream stays until the next power cycle, and nothing is written to the card. HACC nodes load it this way.
   - **through the flash**: the bitstream goes to a spare partition of the card's flash, and the card starts from it. At the next power cycle the card starts from its default partition again.
3. **Bring back the PCIe functions.** The card leaves the PCIe bus while it loads and comes back with three functions: `10ee:50b4` (management), `10ee:50b5` (DMA) and `10ee:50b6` (engine control). Remove the card's functions before a JTAG load and rescan the bus after it, or warm-boot the host. The card keeps the bitstream over a warm boot.
4. **Insert the drivers.** First unload other drivers that have taken the card's functions; on many hosts AMD's `ami` and `qdma-pf` load by themselves. Then insert `ami.ko` and `slash.ko`, which create `/dev/slash_ctl0` and `/dev/slash_qdma_ctl0`.
5. **Test the card** with `./run.sh check-card`.

`./run.sh check` has already compared the bitstream with its SHA-256 in `bitstream/image.json`.

### 1. Build the drivers

This takes 2 minutes and no root rights.

```sh
(cd drivers/slash && make)
(cd drivers/ami/driver && make)
(cd drivers/ami/api && make)
(cd drivers/ami/app && make)
ls drivers/slash/slash.ko drivers/ami/driver/ami.ko drivers/ami/app/build/ami_tool
```

The AMI makefiles must run in their own directories. All build for the running kernel; for another kernel, add `KDIR=<its build directory>` for SLASH and `KERNEL_DIR=<its build directory>` for the AMI driver.

### 2 to 4. Load the bitstream and insert the drivers

Open the section for your host.

<details open>
<summary><b>ETH HACC node</b>: JTAG through <code>hdev</code></summary>

On HACC, `hdev` loads bitstreams and inserts drivers without root rights. It needs Vivado on `PATH`, which the login shell of the node sets; in another shell, run `export PATH=/tools/Xilinx/Vivado/2024.2/bin:$PATH` first.

```sh
lsmod | grep -E '^slash '                 # left from an earlier load
hdev program driver --remove slash        # only if lsmod lists slash
hdev program bitstream --path $PWD/bitstream/tflux_v80.pdi --device 1 --version 2024.2 --hotplug 1 --remote 0
lspci -nn -d 10ee:                        # 10ee:50b4, 10ee:50b5 and 10ee:50b6
hdev program driver --insert $PWD/drivers/ami/driver/ami.ko --remote 0     # answer y to replace the node's AMI driver, and Ctrl-D if sudo asks for a password
hdev program driver --insert $PWD/drivers/slash/slash.ko --remote 0     # if asked to replace slash, see below
ls /dev/slash_ctl0 /dev/slash_qdma_ctl0
```

- `hdev program bitstream` takes about 2 minutes, of which the JTAG transfer (`program_hw_devices`) takes one. Once it hung in the transfer for 18 minutes; if it shows no progress for 10 minutes, stop it with Ctrl-C and run it again.
- `slash` left from an earlier load holds the card's functions, so `hdev program driver --remove slash` reports `Module slash is in use`. Go on: the hot-plug of `hdev program bitstream` hands the new functions to the loaded module, and `hdev program driver --insert` then asks whether to replace it. Answer n if `cat /sys/module/slash/srcversion` prints the same as `modinfo -F srcversion drivers/slash/slash.ko`, as after an earlier load of this artifact. Otherwise warm-boot the node (`sudo hdev reboot --yes`) and insert both drivers.
- When `hdev program driver` replaces a driver, it deletes the older copy in `/tmp` with `sudo`, which asks for a password that HACC accounts do not have. Press Ctrl-D: it goes on and inserts the driver. A message `/opt/hdev/cli/common/rm: command not found` does not matter either.
- If `lspci` does not show the three functions, warm-boot the node (`sudo hdev reboot --yes`) and then insert the drivers.

</details>

<details>
<summary><b>Host with root rights</b>: JTAG with Vivado Lab</summary>

The commands take a card at `41:00` as an example; `lspci -D -nn -d 10ee:` shows where yours is.

```sh
for f in /sys/bus/pci/devices/0000:41:00.*; do echo 1 | sudo tee $f/remove; done     # the card's functions
lsmod | grep -E '^(slash|ami|qdma_pf) '
sudo rmmod slash ami qdma_pf              # those that lsmod lists
vivado_lab -mode batch -nojournal -nolog -source board/setup/program_jtag.tcl -tclargs $PWD/bitstream/tflux_v80.pdi
echo 1 | sudo tee /sys/bus/pci/rescan
lspci -nn -d 10ee:                        # 10ee:50b4, 10ee:50b5 and 10ee:50b6
sudo rmmod ami qdma_pf                    # if the rescan loaded them again
sudo insmod drivers/ami/driver/ami.ko
sudo insmod drivers/slash/slash.ko
ls /dev/slash_ctl0 /dev/slash_qdma_ctl0
```

- `program_jtag.tcl` loads the PDI into the only V80 on the hardware server. With several cards, add a part of the card's JTAG target name, such as its serial number, after the PDI. `vivado` works in place of `vivado_lab`.
- If the functions do not come back, or `lspci -vv -d 10ee:` shows BARs without addresses, warm-boot the host and then insert the drivers.

</details>

<details>
<summary><b>Host with root rights</b>: through the flash</summary>

This needs AMD's management firmware on the card and AMD's `ami` driver and `ami_tool` on the host, as AVED-based designs have them. The commands take a card at `65:00.0` and flash partition 1 as an example; the card starts from partition 0 at power-up.

```sh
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
ls /dev/slash_ctl0 /dev/slash_qdma_ctl0
```

- `device_boot` may print `could not select partition` and restart the card from that partition all the same; `lspci` shows it.
- Write only a partition that is yours or that its owner lets you use. On a shared card, prefer the JTAG load, which leaves the flash as it is.

</details>

### 5. Test the card

`./run.sh check-card` takes a few minutes. Every step must report PASS:
- the PCI functions, their BARs and the drivers;
- the card's sensors;
- the registers of every engine;
- DMA to every HBM pseudochannel that the bitstream uses;
- every engine replaying recorded command streams bit for bit;
- all engines at once.

At the end it measures the first path of E1, which must show no FAIL or INCOMPLETE.

### When a step fails

- **`rmmod: ERROR: Module ami is in use`** right after a boot: AMD's `ami` probes the card for about half a minute, and `rmmod` refuses it meanwhile. Wait and run it again.
- **`hdev` says "Please, choose a valid Vivado version."**: Vivado is not on `PATH` (see the HACC steps).
- **The PCI functions do not come back:** warm-boot the host, then insert the drivers. The card keeps the bitstream over a warm boot.
- **The card has disappeared from PCIe** (`lspci -d 10ee:` lists nothing): only a power cycle of the host brings it back. On HACC, ask the administrators.
- **Card fault.** After a DMA error the runtime records `~/tflux-card-fault-<host>.json` and does not use the card again until you have checked it (`lspci -d 10ee:`, the sensors) and removed the file.

## Experiments

| | Command | What it measures | Time |
|---|---|---|---:|
| E1 | `./run.sh main` | The cycles of slice 0 on both engine sizes and its value, for the 21 paths (`measure_time.py`) | 5 min |
| | `./run.sh power main` | The card's power while all six engines replay a path for 45 seconds, scaled to full engine load by the report (`measure_power.py`) | 0.5 h |
| E2 | `./run.sh slice-size` | As `./run.sh main`, for path 1 of m20 at slice ranks 25 to 27 and 29 to 31 and path 1 of zcz at ranks 30 to 32 | 0.5 h |
| | `./run.sh power slice-size` | As `./run.sh power main`, for the slices of Table 5 only: m20 at ranks 30 and 31 and zcz at 30 to 32 | 0.7 h |
| E3 | `./run.sh ablation` | Four paths with one mechanism replaced at a time, on all six engines (`measure_ablation.py`); the cycles of every region on every engine also give the card's arithmetic intensity, bandwidth utilization and roofline | 20 min |
| E4 | `./run.sh beyond-rcs` | As `./run.sh main`, for the stems of a kicked Ising and two QAOA circuits | 5 min |

Run one command at a time, in any order, and the power commands last: they are the only ones that run all six engines at full load.

**Compilation.** Every command first compiles the programs of its jobs on the host, many jobs at a time, and then runs the jobs on the card, which load the programs instead of compiling them. A program is compiled once: it stays in `/tmp/tflux-scratch/programs` (`--programs DIR` for another place), and later commands use it too. `--compile-jobs N` sets the number of compilations at a time; by default it is the number of cores, as far as the available memory allows.

**E1, number of slices.** A path has up to 2^59 slices, all with the same regions, the same programs and the same cost. The script measures slice 0 on the 512-PE engine and on one of the three 256-PE engines at 375 MHz (engines 1, 4 and 5), which take the paths in turn. The paper's cycles of the 256-PE engines are the median of the five, which is the value of an engine at 375 MHz: the two at 360 MHz need up to 3% fewer cycles where a region waits for the HBM, whose clock is the same for all engines. Both engine sizes must give the same value, bit for bit.

**E1, replay.** Between the regions of a slice, the host loads programs and inputs and executes the contraction steps outside the regions, so an engine that runs one slice is not busy all the time. Every path is therefore recorded once and then replayed with all engines busy.

**E2, ranks 31 and 32.** These slices need more HBM than one engine has, 17 GiB for m20 at rank 31. Their engines then also use the HBM of other engines, which stay idle: zcz at rank 31 runs on engines 0, 4 and 5, m20 at rank 31 and zcz at rank 32 on engine 0 alone.

**E3, variants.** All of them run on the same bitstream:

| Variant | Replaced mechanism | Replaced by |
|---|---|---|
| `tflux` | none | |
| `stepwise` | region-resident streaming (RRS) | step-by-step execution |
| `tar` | tensor address remapping (TAR) | explicit permutation |
| `fixed` | gate-stationary DSP cascades (GSDC) | fixed GU grouping, B_N = B_K = 1 (Table 6) |
| `caat` | RRS and GSDC | contraction at a time |

**Bookings.** The V80 experiments take about 2.5 hours together, within one booking of 5 hours. An experiment that is started again keeps its finished jobs, also on another node:
- `--stop-at HH:MM` starts nothing after the next such local time, in all scripts of the command.
- Copy `results/` back at the end of a booking and to the next node before you go on. The programs are compiled again there.

A slower host CPU makes the experiments longer but changes no result, because neither the compilation nor the host's share of a slice enters any device time.

## Notes

- **A bitstream loaded over JTAG is volatile.** At the next power cycle the card returns to the design in its flash.
- **Leave the card as it is at the end.** Do not load another design. A HACC node returns to its base design at its next maintenance reboot.
