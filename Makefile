# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
.PHONY: help hygiene audit zig-build zig-test test-host preflight verify-lean glimmer-cuda glimmer-superluminal glimmer-test qwen-cuda qwen-hip clean

CUDA_ARCH ?= sm_121a
HIP_ARCH  ?= gfx1151
ZIG_CPU   ?=
CXX       ?= g++

help:
	@echo "NeuTR Engine targets:"
	@echo "  make preflight            Run full local gate (hygiene + audit + test-host + zig-test + zig-build)"
	@echo "  make hygiene              Run SPDX, license, path, slang, link, secret, and syntax checks"
	@echo "  make audit                Run env-var doc sync, arch-macro, and split-plan structural audits"
	@echo "  make test-host            Build and run all 29 host C++20 unit tests + Python tooling/packer tests"
	@echo "  make zig-build            Build native Zig server (ReleaseFast; override ISA with ZIG_CPU=x86_64_v3|baseline)"
	@echo "  make zig-test             Run native Zig unit tests"
	@echo "  make verify-lean          Verify all 6 Lean 4 formal certificates (-DwarningAsError=true)"
	@echo "  make glimmer-cuda         Build Muse Glimmer 1.5 CUDA engine (0 B strict spill + C ABI check)"
	@echo "  make glimmer-superluminal Build Muse Glimmer 1.5 CUDA engine with :8086 superluminal headers"
	@echo "  make glimmer-test         Build Muse Glimmer 1.5 CUDA engine + parity test binary"
	@echo "  make qwen-cuda            Build Qwen 3.8 / Qwen 4 CUDA engine (strict C ABI + per-arch spill ratchet)"
	@echo "  make qwen-hip             Build Qwen 3.8 / Qwen 4 ROCm/HIP engine (HIP_ARCH=$(HIP_ARCH))"
	@echo "  make clean                Remove build outputs and caches"

preflight: hygiene audit test-host zig-test zig-build
	@if command -v lean >/dev/null 2>&1; then \
	  $(MAKE) verify-lean; \
	else \
	  echo "[preflight] lean not installed locally; skipping verify-lean (enforced in CI)"; \
	fi
	@echo "[preflight] ALL LOCAL GATES PASSED"

hygiene:
	python3 tools/check_repo_hygiene.py .
	sh -n install.sh
	bash -n benchmarks/run_suite.sh engines/qwen/build_cuda.sh engines/qwen/build_hip.sh engines/glimmer/build_glimmer_cuda.sh
	python3 -m py_compile tools/*.py tools/moe_convert/*.py tests/common/*.py tests/qwen/*.py

audit:
	python3 tools/audit_env_vars.py --format json --strict-macros --check-docs docs/ENV_VARS.md >/dev/null
	python3 tools/check_flash_split_plan.py

zig-build:
	cd zig && zig build -Doptimize=ReleaseFast $(if $(ZIG_CPU),-Dcpu=$(ZIG_CPU))

zig-test:
	cd zig && zig build test --summary all

test-host:
	python3 -m unittest \
	  tests/common/test_audit_env_vars.py \
	  tests/common/test_check_cabi_exports.py \
	  tests/common/test_verify_parity_and_determinism.py -v
	python3 tools/verify_parity_and_determinism.py --self-test
	@if python3 -c "import numpy" >/dev/null 2>&1; then \
	  python3 tools/factorize_shared_basis_moe.py --self-test && \
	  python3 tools/build_glimmer_photon_ghf1.py --self-test && \
	  python3 tests/qwen/test_pack_qwen38_nvfp4.py && \
	  python3 -m unittest tests/qwen/test_moe_input_scales.py -v; \
	else \
	  echo "[test-host] numpy not installed; skipping numpy-dependent Python tests (enforced in CI)"; \
	fi
	@tmp="$$(mktemp -d)"; trap 'rm -rf "$$tmp"' EXIT; \
	run_cpp() { \
	  local name="$$1"; shift; \
	  echo "=== [test-host] $$name ==="; \
	  $(CXX) -O2 -std=c++20 "$$@" -o "$$tmp/$$name" && "$$tmp/$$name"; \
	}; \
	run_cpp test_loop_cond_graph -Wall -Wextra -Wpedantic -Werror -Iengines/common -Iengines/qwen tests/qwen/test_loop_cond_graph.cpp; \
	run_cpp test_p6_format -Wall -Wextra -Werror -Iengines/common tests/common/test_p6_format.cpp; \
	run_cpp test_manifest_contract -Wall -Wextra -Werror -Iengines/common tests/common/test_manifest_contract.cpp; \
	run_cpp test_manifest_contract_fp4 -Wall -Wextra -Werror -DSTRATA_HAS_BLACKWELL_FP4=1 -DTEST_EXPECT_BLACKWELL_FP4=1 -Iengines/common tests/common/test_manifest_contract.cpp; \
	run_cpp test_strata_env -Wall -Wextra -Wpedantic -Werror -Iengines/common tests/common/test_strata_env.cpp; \
	run_cpp test_fp_host_math -Wall -Wextra -Wpedantic -Werror -Iengines/common tests/common/test_fp_host_math.cpp; \
	run_cpp test_safetensors_json -Wall -Wextra -Wpedantic -Werror -Iengines/common tests/common/test_safetensors_json.cpp; \
	run_cpp test_mix1_e8p_primitives -Wall -Wextra -Wpedantic -Werror -Iengines/common tests/common/test_mix1_e8p_primitives.cpp; \
	run_cpp test_photon_stub -Wall -Wextra -Wpedantic -Werror -Iengines/qwen tests/qwen/test_photon_stub.cpp; \
	run_cpp test_lm_cert_core -Wall -Wextra -Wpedantic -Werror -Iengines/common tests/common/test_lm_cert_core.cpp; \
	run_cpp test_q38_cpu_moe -Wall -Wextra -Iengines/common -Iengines/qwen tests/qwen/test_q38_cpu_moe.cpp; \
	run_cpp test_dflash2_core -Wall -Wextra -Wpedantic -Werror -Iengines/common tests/common/test_dflash2_core.cpp; \
	run_cpp test_prov_bias_host -Wall -Wextra -Wpedantic -Werror -Iengines/common -Iengines/glimmer tests/glimmer/test_prov_bias_host.cpp; \
	run_cpp test_orb2_splice_host -Wall -Wextra -Wpedantic -Werror -Iengines/glimmer tests/glimmer/test_orb2_splice_host.cpp; \
	run_cpp test_dist_group_orbital_tp -Wall -Wextra -Wpedantic -Werror -pthread -Iengines/common tests/common/test_dist_group_orbital_tp.cpp; \
	run_cpp test_orbital_tp_sync -Wall -Wextra -Wpedantic -Werror -Iengines/common -Iengines/qwen tests/common/test_orbital_tp_sync.cpp; \
	run_cpp test_selective_kv_cert -Wall -Wextra -Wpedantic -Werror -DNDEBUG -Iengines/common tests/common/test_selective_kv_cert.cpp; \
	run_cpp test_vision_cache -Wall -Wextra -Wpedantic -Werror -DNDEBUG -Iengines/common tests/common/test_vision_cache.cpp; \
	run_cpp test_shadow_suffix -Wall -Wextra -Wpedantic -Werror -DNDEBUG -Iengines/common tests/common/test_shadow_suffix.cpp; \
	run_cpp test_lossless_kv_codec -Wall -Wextra -Wpedantic -Werror -DNDEBUG -Iengines/common tests/common/test_lossless_kv_codec.cpp; \
	run_cpp test_grammar_mailbox -Wall -Wextra -Wpedantic -Werror -pthread -DNDEBUG -Iengines/common tests/common/test_grammar_mailbox.cpp; \
	run_cpp test_neutr_cartridge -Wall -Wextra -Wpedantic -Werror -pthread -Icartridges/include tests/common/test_neutr_cartridge.cpp; \
	run_cpp test_nvfp4_precision -Wall -Wextra -Wpedantic -Werror -DNDEBUG -Iengines/common tests/common/test_nvfp4_precision.cpp; \
	run_cpp test_loop_spec -Wall -Wextra -Wpedantic -Werror -DNDEBUG -Iengines/common tests/common/test_loop_spec.cpp; \
	run_cpp test_param_graph_locality -Wall -Wextra -Wpedantic -Werror -DNDEBUG -DSTRATA_HOST_ONLY_TEST -Iengines/common -x c++ tests/common/test_param_graph_locality.cu; \
	run_cpp test_qwen_hyper_suite -Wall -Wextra -Wpedantic -Werror -Iengines/common -Iengines/qwen tests/qwen/test_qwen_hyper_suite.cpp; \
	run_cpp test_glimmer_hyper_suite -Wall -Wextra -Wpedantic -Werror -Iengines/common -Iengines/glimmer tests/glimmer/test_glimmer_hyper_suite.cpp; \
	run_cpp test_ir_coherence -Wall -Wextra -Wpedantic -Werror -Iengines/common tests/common/test_ir_coherence.cpp; \
	run_cpp neutr_precision_cli -Wall -Wextra -Wpedantic -Werror -DNDEBUG -Iengines/common tools/neutr_precision_cli.cpp

verify-lean:
	@for cert in formal/lean/NeuTRGlimmer*Cert.lean; do \
	  echo "=== Verifying $$cert ==="; \
	  lean -DwarningAsError=true "$$cert"; \
	done

glimmer-cuda:
	STRATA_SPILL_AUDIT=strict ./engines/glimmer/build_glimmer_cuda.sh --arch "$(CUDA_ARCH)"

glimmer-superluminal:
	STRATA_SPILL_AUDIT=strict ./engines/glimmer/build_glimmer_cuda.sh --arch "$(CUDA_ARCH)" --superluminal

glimmer-test:
	STRATA_SPILL_AUDIT=strict ./engines/glimmer/build_glimmer_cuda.sh --arch "$(CUDA_ARCH)" --test

qwen-cuda:
	@if [ -f "tools/spill_baselines/qwen_$(CUDA_ARCH).json" ]; then \
	  STRATA_CUDA_ARCH="$(CUDA_ARCH)" STRATA_CABI_CHECK=strict \
	    STRATA_SPILL_AUDIT=ratchet STRATA_SPILL_BASELINE="tools/spill_baselines/qwen_$(CUDA_ARCH).json" \
	    ./engines/qwen/build_cuda.sh; \
	else \
	  STRATA_CUDA_ARCH="$(CUDA_ARCH)" STRATA_CABI_CHECK=strict \
	    STRATA_SPILL_AUDIT=report ./engines/qwen/build_cuda.sh; \
	fi

qwen-hip:
	STRATA_HIP_ARCH="$(HIP_ARCH)" ./engines/qwen/build_hip.sh

clean:
	rm -rf zig/zig-out zig/.zig-cache .zig-cache cartridges/build
	rm -f engines/glimmer/*.so engines/glimmer/test_glimmer_parity
	rm -f engines/qwen/*.so
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
