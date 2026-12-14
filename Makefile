CUDA_HOME ?= /usr/local/cuda-11.8
NVCC      := $(CUDA_HOME)/bin/nvcc
CXX       := g++

SM ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | tr -d ' ')
ifeq ($(SM),)
  SM := 75
endif

CXXFLAGS  := -O3 -std=c++17 -march=native -pthread -Wall -Wextra -Wno-unused-parameter
NVCCFLAGS := -O3 -std=c++17 -arch=sm_$(SM) --use_fast_math -Xcompiler "-O3 -pthread -Wall -Wno-unused-parameter"
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lz -lpthread

TARGET    := motif-gpu
BUILD     := build

OBJS := $(BUILD)/motif_io.o $(BUILD)/motif_gpu_engine.o $(BUILD)/main.o

.PHONY: all clean

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/motif_io.o: src/motif_io.cpp src/motif_io.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/motif_gpu_engine.o: src/motif_gpu_engine.cu src/motif_gpu_engine.cuh src/motif_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.cu src/motif_io.hpp src/motif_gpu_engine.cuh src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) -arch=sm_$(SM) $(OBJS) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD) $(TARGET)
