# ForthCUDA-SensorAnalytics — Build system
# Produces libcudafirth.so for GForth FFI consumption.

NVCC      := nvcc
CUDA_ARCH := sm_60

NVCC_FLAGS := -O2 -arch=$(CUDA_ARCH) --compiler-options -fPIC -shared

LIB       := libcudafirth.so
SOURCES   := src/cuda_interface.cu src/cuda_kernels.cu

.PHONY: all clean

all: $(LIB)

$(LIB): $(SOURCES) src/cuda_interface.h
	$(NVCC) $(NVCC_FLAGS) -o $@ $(SOURCES)

clean:
	rm -f $(LIB)
