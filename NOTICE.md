# Notices

The files of this repository are under the MIT license (LICENSE). The exceptions are listed below.

## Drivers

**drivers/slash/** is the AMD SLASH kernel driver.
- Source: [Xilinx/SLASH](https://github.com/Xilinx/SLASH), commit 26f9c55ca1ce.
- License: GPL-2.0 for the kernel driver, MIT for user-space code (drivers/slash/LICENSE).
- Two changes, both marked in the sources:
  - the driver creates its device nodes with mode 0666 instead of 0600 (`slash_config.h`);
  - its memory-mapped DMA queues use aperture size 0 instead of 4096, so that the card address increments over a transfer (`slash_qdma.c`).

**drivers/slash/libqdma/** is the AMD QDMA driver library.
- Source: [Xilinx/dma_ip_drivers](https://github.com/Xilinx/dma_ip_drivers), commit 03ac7f31e256.
- License: GPL-2.0 or BSD (drivers/slash/libqdma/COPYING and LICENSE).

**drivers/ami/** is the AMD AVED management interface: its driver, API and ami_tool.
- Source: [Xilinx/AVED](https://github.com/Xilinx/AVED), commit 26c2fa0c3879.
- License: GPL-2.0-only per file header (drivers/ami/COPYING).

## Bitstream

bitstream/tflux_v80.pdi contains the TFlux engines together with AMD Versal platform IP (CIPS, NoC, HBM controller, QDMA) and the AVED management firmware. The AMD parts remain under AMD's license terms.

## GPU libraries

The GPU baselines call NVIDIA CUDA, cuTENSOR and cuTensorNet (cuQuantum). They are not part of this repository.

## Acknowledgment

The stepwise cuTENSOR baseline (gpu/cutensor) executes each contraction step as GPU_TNC does: the same tensor descriptors, compute type, algorithm, workspace preference and timing boundaries. We thank the authors of GPU_TNC. No code of GPU_TNC is included.
