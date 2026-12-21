# Root Makefile — delegates C++/CUDA microarchitecture builds to modules/microarch/Makefile
# and provides unified per-module & end-to-end test targets.

MICROARCH_DIR = modules/microarch

.PHONY: all cpu gpu heterosim_cpu heterosim_cpu_chk heterosim_gpu heterosim_gpu_chk \
        check check-invariance check-golden check-order check-order-gpu \
        asan ubsan sensitivity test-microarch test-kernel test-framework test-serving \
        test-orchestrator test-layers test-frontend test-all clean

all: heterosim_cpu
cpu: heterosim_cpu
gpu: heterosim_gpu

heterosim_cpu:
	$(MAKE) -C $(MICROARCH_DIR) heterosim_cpu
	chmod +x $(MICROARCH_DIR)/heterosim_cpu
	cp -f $(MICROARCH_DIR)/heterosim_cpu ./heterosim_cpu
	chmod +x ./heterosim_cpu

heterosim_cpu_chk:
	$(MAKE) -C $(MICROARCH_DIR) heterosim_cpu_chk
	chmod +x $(MICROARCH_DIR)/heterosim_cpu_chk
	cp -f $(MICROARCH_DIR)/heterosim_cpu_chk ./heterosim_cpu_chk
	chmod +x ./heterosim_cpu_chk

heterosim_gpu:
	$(MAKE) -C $(MICROARCH_DIR) heterosim_gpu
	chmod +x $(MICROARCH_DIR)/heterosim_gpu
	cp -f $(MICROARCH_DIR)/heterosim_gpu ./heterosim_gpu
	chmod +x ./heterosim_gpu

heterosim_gpu_chk:
	$(MAKE) -C $(MICROARCH_DIR) heterosim_gpu_chk
	chmod +x $(MICROARCH_DIR)/heterosim_gpu_chk
	cp -f $(MICROARCH_DIR)/heterosim_gpu_chk ./heterosim_gpu_chk
	chmod +x ./heterosim_gpu_chk

check: check-invariance check-golden

check-golden: heterosim_cpu
	$(MAKE) -C $(MICROARCH_DIR) check-golden

check-invariance: heterosim_cpu
	$(MAKE) -C $(MICROARCH_DIR) check-invariance

check-order: heterosim_cpu_chk
	$(MAKE) -C $(MICROARCH_DIR) check-order

check-order-gpu: heterosim_gpu_chk
	$(MAKE) -C $(MICROARCH_DIR) check-order-gpu

asan:
	$(MAKE) -C $(MICROARCH_DIR) asan

ubsan:
	$(MAKE) -C $(MICROARCH_DIR) ubsan

sensitivity: heterosim_cpu
	$(MAKE) -C $(MICROARCH_DIR) sensitivity

# Modular standalone & orchestrator test targets
test-microarch: heterosim_cpu
	PYTHONPATH=. python3 modules/microarch/tests/test_microarch.py
	PYTHONPATH=. python3 modules/microarch/tests/test_io_enhancements.py

test-kernel: heterosim_cpu
	PYTHONPATH=. python3 modules/kernel_isa/tests/test_kernel_isa.py
	PYTHONPATH=. python3 modules/kernel_isa/tests/test_kernel_store.py
	PYTHONPATH=. python3 modules/kernel_isa/tests/test_io_modeling_studio.py
	PYTHONPATH=. python3 modules/kernel_isa/tests/test_io_calibration_and_extractors.py

test-framework:
	PYTHONPATH=. python3 modules/framework_graph/tests/test_framework_graph.py
	PYTHONPATH=. python3 modules/framework_graph/tests/test_framework_image_extractor.py

test-serving:
	PYTHONPATH=. python3 modules/serving/tests/test_serving.py

test-orchestrator: heterosim_cpu
	PYTHONPATH=. python3 orchestrator/tests/test_orchestrator.py

# Layer-by-layer coverage suite (contracts -> L1 -> L2 -> L3 -> L4 -> orchestrator -> tools)
test-layers: heterosim_cpu
	PYTHONPATH=. python3 tests/test_layer_coverage.py

# Optional frontend TypeScript check + unit tests (when node_modules is installed)
test-frontend:
	@if [ -d node_modules ]; then npm run lint && npm test; else echo "SKIP [test-frontend]: node_modules not installed"; fi

test-all: check-invariance check-golden test-microarch test-kernel test-framework test-serving test-orchestrator test-layers

clean:
	$(MAKE) -C $(MICROARCH_DIR) clean
	rm -f heterosim_cpu heterosim_cpu_chk heterosim_gpu heterosim_gpu_chk heterosim_cpu_asan heterosim_cpu_ubsan
