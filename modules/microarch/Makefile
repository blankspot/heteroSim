CXX ?= g++

CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -fopenmp -Isrc
DEPS = src/hsim_calibration.h src/hsim_model.h src/hsim_arch.h src/hsim_backend.h src/hsim_core.h src/hsim_trace.h src/hsim_io_engine.h src/hsim_cosim.h src/hsim_fabric.h

.PHONY: all cpu check check-invariance check-golden check-order asan ubsan sensitivity test clean

all: heterosim_cpu
cpu: heterosim_cpu

heterosim_cpu: src/main.cpp $(DEPS)
	$(CXX) $(CXXFLAGS) src/main.cpp -o $@

heterosim_cpu_chk: src/main.cpp $(DEPS)
	$(CXX) $(CXXFLAGS) -DHSIM_CHECK_ORDER src/main.cpp -o $@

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

clean:
	rm -f heterosim_cpu heterosim_cpu_chk heterosim_cpu_asan heterosim_cpu_ubsan
