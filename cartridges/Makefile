# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
.PHONY: all test pack-starter clean

CXX       ?= g++
CXXFLAGS  ?= -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -pthread
BUILD_DIR ?= build
BIN       := $(BUILD_DIR)/neutr-cartridge

all: $(BIN)

$(BIN): src/neutr_cartridge_cli.cpp include/neutr_cartridge.hpp include/neutr_knowledge_router.hpp include/neutr_cartridge_json.hpp include/neutr_cartridge_http.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Iinclude src/neutr_cartridge_cli.cpp -o $(BIN)

test: $(BIN)
	$(BIN) self-test

pack-starter: $(BIN)
	$(BIN) pack packs $(BUILD_DIR)/packed --no-embed

clean:
	rm -rf $(BUILD_DIR)
