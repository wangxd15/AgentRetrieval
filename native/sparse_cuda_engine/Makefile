CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
CXX := g++

NVCC_FLAGS := -O3 -arch=sm_89 -std=c++17 -Xcompiler -fPIC -lineinfo
CXX_FLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra
INCLUDES := -Iinclude -Isrc -I$(CUDA_HOME)/include
LDFLAGS := -L$(CUDA_HOME)/lib64 -lcublasLt -lcudart

BUILD_DIR := build
LIB_OUT := libsparse_cuda_engine.so

.PHONY: all clean test_kernels

all: $(LIB_OUT)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/safetensors_loader.o: src/safetensors_loader.cpp src/safetensors_loader.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/cuda_kernels.o: src/cuda_kernels.cu src/cuda_kernels.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/sparse_cuda_engine.o: src/sparse_cuda_engine.cu include/sparse_cuda_engine.h src/cuda_kernels.cuh src/safetensors_loader.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -c $< -o $@

$(LIB_OUT): $(BUILD_DIR)/safetensors_loader.o $(BUILD_DIR)/cuda_kernels.o $(BUILD_DIR)/sparse_cuda_engine.o
	$(NVCC) -shared -arch=sm_89 $^ $(LDFLAGS) -o $@

test_kernels: $(BUILD_DIR)/cuda_kernels.o tests/test_kernels_unit.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -shared $(INCLUDES) tests/test_kernels_unit.cu $(BUILD_DIR)/cuda_kernels.o $(LDFLAGS) -o $(BUILD_DIR)/libtest_kernels.so

clean:
	rm -rf $(BUILD_DIR) $(LIB_OUT)
