CXX  ?= g++
NVCC ?= nvcc
ARCH ?= sm_89

CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -fopenmp -Isrc
NVCCFLAGS = -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fopenmp -Isrc
DEPS = src/hsim_calibration.h src/hsim_model.h src/hsim_arch.h src/hsim_backend.h src/hsim_core.h src/hsim_trace.h src/hsim_io_engine.h src/hsim_cosim.h src/hsim_fabric.h

.PHONY: all cpu gpu check check-invariance check-golden check-order check-order-gpu check-gpu-bitexact asan ubsan sensitivity test clean

all: heterosim_cpu
cpu: heterosim_cpu
gpu: heterosim_gpu

heterosim_cpu: src/main.cpp $(DEPS)
	$(CXX) $(CXXFLAGS) src/main.cpp -o $@

heterosim_cpu_chk: src/main.cpp $(DEPS)
	$(CXX) $(CXXFLAGS) -DHSIM_CHECK_ORDER src/main.cpp -o $@

heterosim_gpu: src/main.cpp src/hsim_gpu.cu $(DEPS)
	$(NVCC) $(NVCCFLAGS) -DHSIM_WITH_CUDA src/main.cpp src/hsim_gpu.cu -o $@

heterosim_gpu_chk: src/main.cpp src/hsim_gpu.cu $(DEPS)
	$(NVCC) $(NVCCFLAGS) -DHSIM_WITH_CUDA -DHSIM_CHECK_ORDER src/main.cpp src/hsim_gpu.cu -o $@

heterosim_cpu_asan: src/main.cpp $(DEPS)
	$(CXX) -O1 -g -std=c++17 -Wall -Wextra -fopenmp -Isrc -fsanitize=address,undefined -fno-omit-frame-pointer src/main.cpp -o $@

heterosim_cpu_ubsan: src/main.cpp $(DEPS)
	$(CXX) -O1 -g -std=c++17 -Wall -Wextra -fopenmp -Isrc -fsanitize=undefined -fno-omit-frame-pointer src/main.cpp -o $@

check: check-invariance check-golden

check-golden: heterosim_cpu
	python3 tests/check_golden.py --bin ./heterosim_cpu --golden tests/golden/baseline.json

check-invariance: heterosim_cpu
	bash ./tests/regress.sh ./heterosim_cpu && \
	bash ./tests/regress.sh ./heterosim_cpu --isa 1 && \
	bash ./tests/regress.sh ./heterosim_cpu --arch mi300x --xcds 2 --cus 4 && \
	bash ./tests/regress.sh ./heterosim_cpu --arch mi300x-hf --xcds 2 --cus 4 --workload fmha --kv 8 --ctas 12 && \
	bash ./tests/regress.sh ./heterosim_cpu --arch mi300x-hf --xcds 2 --cus 4 --workload moe-decode --experts 8 --tokens 8 --topk 2 && \
	bash ./tests/regress.sh ./heterosim_cpu --arch mi300x-hf --xcds 2 --cus 4 --workload moe-decode --experts 8 --tokens 8 --topk 2 --fidelity cycle && \
	bash ./tests/regress.sh ./heterosim_cpu --arch mi300x-hf --gpus 2 --xcds 2 --cus 2 --workload fmha --kv 8 --ctas 8 && \
	bash ./tests/regress.sh ./heterosim_cpu --arch mi300x-hf --xcds 1 --cus 16 --waves 8 --trace tests/frfcfs_stress.htr --fidelity cycle

check-order: heterosim_cpu_chk
	bash ./tests/regress.sh ./heterosim_cpu_chk && \
	bash ./tests/regress.sh ./heterosim_cpu_chk --isa 1 && \
	bash ./tests/regress.sh ./heterosim_cpu_chk --arch mi300x --xcds 2 --cus 4 && \
	bash ./tests/regress.sh ./heterosim_cpu_chk --arch mi300x-hf --xcds 2 --cus 4 --workload fmha --kv 8 --ctas 12 && \
	bash ./tests/regress.sh ./heterosim_cpu_chk --arch mi300x-hf --xcds 2 --cus 4 --workload moe-decode --experts 8 --tokens 8 --topk 2 && \
	bash ./tests/regress.sh ./heterosim_cpu_chk --arch mi300x-hf --xcds 2 --cus 4 --workload moe-decode --experts 8 --tokens 8 --topk 2 --fidelity cycle && \
	bash ./tests/regress.sh ./heterosim_cpu_chk --arch mi300x-hf --gpus 2 --xcds 2 --cus 2 --workload fmha --kv 8 --ctas 8 && \
	bash ./tests/regress.sh ./heterosim_cpu_chk --arch mi300x-hf --xcds 1 --cus 16 --waves 8 --trace tests/frfcfs_stress.htr --fidelity cycle

check-order-gpu: heterosim_gpu_chk
	bash ./tests/regress.sh ./heterosim_gpu_chk --backend gpu && \
	bash ./tests/regress.sh ./heterosim_gpu_chk --backend gpu --isa 1 && \
	bash ./tests/regress.sh ./heterosim_gpu_chk --backend gpu --arch mi300x-hf --xcds 2 --cus 4 --workload fmha --kv 8 --ctas 12

check-gpu-bitexact: heterosim_gpu_chk
	./heterosim_gpu_chk --backend both --arch mi300x-hf --xcds 2 --cus 4 --workload fmha --kv 8 --ctas 12 && \
	./heterosim_gpu_chk --backend both --arch mi300x-hf --xcds 2 --cus 4 --workload moe-decode --experts 8 --tokens 8 --topk 2 --fidelity cycle && \
	./heterosim_gpu_chk --backend both --arch mi300x-hf --xcds 1 --cus 16 --waves 8 --trace tests/frfcfs_stress.htr --fidelity cycle && \
	./heterosim_gpu_chk --backend both --arch mi300x-8g --cus 4 --waves 4 --workload moe --kv 4 && \
	./heterosim_gpu_chk --backend both --arch mi300x-hf --xcds 1 --cus 16 --waves 8 --trace tests/frfcfs_stress.htr,tests/frfcfs_stress.htr --fidelity cycle

asan: heterosim_cpu_asan
	./heterosim_cpu_asan --backend cpu --arch mi300x-hf --xcds 2 --cus 4 --workload fmha --kv 8 --ctas 12 && \
	./heterosim_cpu_asan --backend cpu --arch mi300x-hf --xcds 2 --cus 4 --workload moe-decode --experts 8 --tokens 8 --topk 2 --fidelity cycle

ubsan: heterosim_cpu_ubsan
	./heterosim_cpu_ubsan --backend cpu --arch mi300x-hf --xcds 2 --cus 4 --workload fmha --kv 8 --ctas 12 && \
	./heterosim_cpu_ubsan --backend cpu --arch mi300x-hf --xcds 2 --cus 4 --workload moe-decode --experts 8 --tokens 8 --topk 2 --fidelity cycle

sensitivity: heterosim_cpu
	python3 tests/cal_sensitivity.py --bin ./heterosim_cpu --cal config/calibration.json

test: check
	PYTHONPATH=../.. python3 tests/test_microarch.py
	PYTHONPATH=../.. python3 tests/test_io_enhancements.py

clean:
	rm -f heterosim_cpu heterosim_cpu_chk heterosim_gpu heterosim_gpu_chk heterosim_cpu_asan heterosim_cpu_ubsan
