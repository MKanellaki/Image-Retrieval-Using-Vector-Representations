# Makefile for the image search assignment
#
#   make            build both programs: search (src/main.cpp) and verify (src/verify_main.cpp)
#   make test       build and run every tests/test_*.cpp with sanitizers
#   make debug      build both programs with -g and sanitizers (search_debug, verify_debug)
#   make clean      remove all build output
#
# Layout: include/ (headers), src/ (sources), tests/ (test_*.cpp, each with its own main)

CXX      ?= g++
TARGET   ?= search
VERIFY   ?= verify
BUILD    ?= build
MODE     ?= -O2

OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4 2>/dev/null | sed 's/-I/-isystem /g')
OPENCV_LIBS   := $(shell pkg-config --libs opencv4 2>/dev/null)
EIGEN_CFLAGS  := $(shell pkg-config --cflags eigen3 2>/dev/null | sed 's/-I/-isystem /g')

# Fallback include paths for 3rdparty headers and system eigen3
FALLBACK_CFLAGS := $(shell [ -d 3rdparty/include ] && echo "-isystem 3rdparty/include")
ifneq ($(wildcard /usr/include/eigen3),)
    FALLBACK_CFLAGS += -isystem /usr/include/eigen3
endif

CXXFLAGS = -std=c++20 -Wall -Wextra -Wpedantic $(MODE) -Iinclude $(FALLBACK_CFLAGS) $(EIGEN_CFLAGS) $(OPENCV_CFLAGS) -MMD -MP
LDLIBS   = $(OPENCV_LIBS)

SRCS      := $(wildcard src/*.cpp)
OBJS      := $(patsubst src/%.cpp,$(BUILD)/%.o,$(SRCS))
MAIN_OBJS := $(BUILD)/main.o $(BUILD)/verify_main.o
LIB_OBJS  := $(filter-out $(MAIN_OBJS),$(OBJS))
TESTS     := $(wildcard tests/test_*.cpp)
TEST_BINS := $(patsubst tests/%.cpp,$(BUILD)/tests/%,$(TESTS))

SANITIZE  ?= -g -O0 -fsanitize=address,undefined -fno-omit-frame-pointer

.PHONY: all test run-tests test-homography debug clean

all: $(TARGET) $(VERIFY)

$(TARGET): $(LIB_OBJS) $(BUILD)/main.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDLIBS)

$(VERIFY): $(LIB_OBJS) $(BUILD)/verify_main.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Specific rule for test_homography: only requires homography.o
$(BUILD)/tests/test_homography: tests/test_homography.cpp $(BUILD)/homography.o
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/homography.o -o $@

# Each test links against every source file except the two mains.
$(BUILD)/tests/%: tests/%.cpp $(LIB_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJS) -o $@ $(LDLIBS)

# Tests and the debug build use separate build directories, so they never mix
# with the optimized objects.
test:
	$(MAKE) BUILD=build/test MODE="$(SANITIZE)" run-tests

test-homography: $(BUILD)/tests/test_homography
	@echo "== $<"; ./$< || exit 1

run-tests: $(TEST_BINS)
	@for t in $(TEST_BINS); do echo "== $$t"; ./$$t || exit 1; done
	@echo "All tests passed."

debug:
	$(MAKE) BUILD=build/debug TARGET=search_debug VERIFY=verify_debug MODE="$(SANITIZE)" search_debug verify_debug

clean:
	rm -rf build $(TARGET) $(VERIFY) search_debug verify_debug

-include $(OBJS:.o=.d)

# AVX2/FMA for the descriptor GEMM in matching only; still single-threaded.
# Matches are unchanged: SIFT values are integers, so every dot product is exact.
$(BUILD)/matching.o: MODE += -march=native