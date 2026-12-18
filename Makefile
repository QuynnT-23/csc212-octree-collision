CXX := clang++
CXXFLAGS := -std=c++17 -Wall -Wextra -Werror -O2 -Iinclude

BUILD_DIR := build
CORE_SRCS := src/octree.cpp src/uniform_grid.cpp src/simulation.cpp
CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS))

MAIN_BIN := $(BUILD_DIR)/octree_sim
TEST_BIN := $(BUILD_DIR)/test_collision
BENCH_BIN := $(BUILD_DIR)/benchmark_spatial
DEMO_BIN := $(BUILD_DIR)/octree_demo

RAYLIB_DIR := third_party/raylib
RAYLIB_INC := -isystem $(RAYLIB_DIR)/src
RAYLIB_LIB := $(RAYLIB_DIR)/src/libraylib.a

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    RAYLIB_SYS_LIBS := -framework OpenGL -framework Cocoa -framework IOKit -framework CoreVideo
else
    RAYLIB_SYS_LIBS := -lGL -lm -lpthread -ldl -lrt -lX11
endif

.PHONY: all test bench plots run demo setup-raylib clean

all: $(MAIN_BIN) $(TEST_BIN) $(BENCH_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(MAIN_BIN): $(CORE_OBJS) src/main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(TEST_BIN): $(CORE_OBJS) tests/test_collision.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BENCH_BIN): $(CORE_OBJS) benchmarks/benchmark_spatial.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@

setup-raylib:
	bash scripts/setup_raylib.sh

$(RAYLIB_LIB):
	$(MAKE) setup-raylib

$(DEMO_BIN): $(CORE_OBJS) src/demo_raylib.cpp $(RAYLIB_LIB) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(RAYLIB_INC) $(CORE_OBJS) src/demo_raylib.cpp $(RAYLIB_LIB) $(RAYLIB_SYS_LIBS) -o $@

demo: $(DEMO_BIN)
	./$(DEMO_BIN)

run: $(MAIN_BIN)
	./$(MAIN_BIN)

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN) --csv benchmarks/results.csv

plots: bench
	python3 scripts/generate_plots.py

clean:
	rm -rf $(BUILD_DIR)
