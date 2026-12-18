# Data that the experiments do not measure

The analysis takes these files as given, next to the measurements. They come from Vivado and RTL simulation, which need the RTL that the artifact does not include, and from the Nsight Compute profiler.

| File | Content | Origin | Used for |
|---|---|---|---|
| `vivado/utilization.csv` | Resources of the routed design per instance: the engines `cluster0` (512 PEs) to `cluster5` in full, the shell, the device tail and the guards as totals; the last row holds the device's resources | Vivado 2025.2.1, `report_utilization -hierarchical` of the routed design of `bitstream/tflux_v80.pdi` | Table 7, the shares of logic and UltraRAMs in Section 5.5 and the two factors of the FoP |
| `vivado/unit_comparison.csv` | A gate unit (GU) and an accumulating unit of 16 PEs with the same throughput, latency and clock: worst negative slack and resources, without the I/O wrapper that both share | Vivado 2025.2.1, both units routed out of context at 750 MHz | The GU against an accumulating unit (Section 5.5) |
| `rtl-simulation/regions.csv` | Per region of path 1 of the four circuits, as TFlux (`tflux`) and step by step (`stepwise`), for both engine sizes (`pes`, 512 or 256): useful multiply-accumulates, the cycles in which the array issues, HBM bytes, and their tensor data | RTL simulation of every region program, counted at the engine's HBM ports; the programs of the 256-PE engines are the same at 360 and 375 MHz. The report checks that the regions and their multiply-accumulates are those that E3 measures on the card | Figure 5(a), the arithmetic intensities and HBM traffic of Section 5.3, the busy PEs of Section 5.4 |
| `nsight-compute/gpu_traffic.csv` | DRAM bytes read and written by one slice of path 1 of the four circuits, per GPU and software, and the number of kernels | Nsight Compute, `dram__bytes_read.sum` and `dram__bytes_write.sum` (on the RTX PRO 6000 `dram__bytes_op_read.sum` and `dram__bytes_op_write.sum`) over all kernels of one execution | Figure 5(a) and the bandwidth utilization of the GPUs |

The report prints the numbers that the paper derives from these files with the measurements; [reference/README.md](../reference/README.md) says where each one is.
