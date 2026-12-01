CXX := clang++
CXXFLAGS := -std=c++17 -Wall -Wextra -Werror -O2 -Iinclude

BUILD_DIR := build
CORE_SRCS := src/octree.cpp src/uniform_grid.cpp src/simulation.cpp
CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS))

MAIN_BIN := $(BUILD_DIR)/octree_sim
TEST_BIN := $(BUILD_DIR)/test_collision
BENCH_BIN := $(BUILD_DIR)/benchmark_spatial

.PHONY: all test bench run clean

all: $(MAIN_BIN) $(TEST_BIN) $(BENCH_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(MAIN_BIN): $(CORE_OBJS) src/main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(TEST_BIN): $(BUILD_DIR)/octree.o $(BUILD_DIR)/uniform_grid.o tests/test_collision.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BENCH_BIN): $(CORE_OBJS) benchmarks/benchmark_spatial.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@

run: $(MAIN_BIN)
	./$(MAIN_BIN)

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN) --csv benchmarks/results.csv

clean:
	rm -rf $(BUILD_DIR)
