# Build the stepwise cuTENSOR executor (gpu/cutensor/build/stepwise).
#
#   make -C gpu/cutensor CUDA_HOME=/usr/local/cuda CUTENSOR_ROOT=/path/to/libcutensor
#
# The program has no GPU code of its own, so one build serves every GPU.
# CUTENSOR_ROOT is the cuTENSOR 2.x installation: include/cutensor.h and lib/[12/]libcutensor.so.
# For example, after `pip install cutensor-cu12==2.8.1`, it is .../site-packages/cutensor.
# In the environment of gpu/requirements-conda.txt, both are $CONDA_PREFIX.
# NVML comes with the NVIDIA driver; the toolkit's stub library is used for linking.

CUDA_HOME ?= /usr/local/cuda
CUTENSOR_ROOT ?= $(CUDA_HOME)
NVCC ?= $(CUDA_HOME)/bin/nvcc
# Not taken from the environment: an activated conda compiler sets BUILD.
BUILD := build
CUTENSOR_LIB ?= $(firstword $(wildcard $(CUTENSOR_ROOT)/lib/12) $(CUTENSOR_ROOT)/lib)
NVML_LIB ?= $(firstword $(wildcard $(CUDA_HOME)/lib64/stubs \
	$(CUDA_HOME)/targets/x86_64-linux/lib/stubs))
# The pip wheel ships only the versioned library (libcutensor.so.2).
CUTENSOR_LINK ?= $(if $(wildcard $(CUTENSOR_LIB)/libcutensor.so),-lcutensor,-l:libcutensor.so.2)

$(BUILD)/stepwise: src/stepwise.cu Makefile
	mkdir -p $(BUILD)
	$(NVCC) -std=c++17 -O3 -I$(CUTENSOR_ROOT)/include $< -o $@ \
		-L$(CUTENSOR_LIB) $(CUTENSOR_LINK) -L$(NVML_LIB) -lnvidia-ml \
		-Xlinker -rpath -Xlinker $(CUTENSOR_LIB)

clean:
	rm -rf $(BUILD)

.PHONY: clean
