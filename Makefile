# Dependency-free C++20 feed-forward neural network.
#
#   make            build the static library, demos and test binary
#   make test       build and run the test suite
#   make run        run the XOR and two-moons demos
#   make sanitize   rebuild and run the tests under ASan + UBSan
#   make clean      remove the build directory
#
# Options:
#   DNN_USE_ACCELERATE=0   use the portable C++ GEMM even on macOS
#                          (use with a separate BUILD_DIR, e.g.
#                           make BUILD_DIR=build/portable DNN_USE_ACCELERATE=0 test)
#   WERROR=                disable -Werror

CXX ?= clang++
AR ?= ar
UNAME_S := $(shell uname -s)

BUILD_DIR ?= build
OBJ_DIR := $(BUILD_DIR)/obj
BIN_DIR := $(BUILD_DIR)/bin

# Optional Apple Accelerate (system framework) GEMM backend.
DNN_USE_ACCELERATE ?= $(if $(filter Darwin,$(UNAME_S)),1,0)

WERROR ?= -Werror
WARNINGS := -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion \
            -Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual \
            -Wnull-dereference -Wdouble-promotion -Wformat=2 $(WERROR)
OPT_FLAGS ?= -O3 -DNDEBUG

ALL_CXXFLAGS := $(OPT_FLAGS) -std=c++20 $(WARNINGS) -Iinclude -MMD -MP
LDLIBS :=

ifeq ($(DNN_USE_ACCELERATE),1)
  ALL_CXXFLAGS += -DDNN_USE_ACCELERATE -DACCELERATE_NEW_LAPACK
  LDLIBS += -framework Accelerate
endif

LIB_SRCS := $(wildcard src/*.cpp)
APP_SRCS := $(wildcard apps/*.cpp)
TEST_SRCS := $(wildcard tests/*.cpp)

LIB_OBJS := $(patsubst src/%.cpp,$(OBJ_DIR)/src/%.o,$(LIB_SRCS))
APP_OBJS := $(patsubst apps/%.cpp,$(OBJ_DIR)/apps/%.o,$(APP_SRCS))
TEST_OBJS := $(patsubst tests/%.cpp,$(OBJ_DIR)/tests/%.o,$(TEST_SRCS))

LIB := $(BUILD_DIR)/libdnn.a
TEST_BIN := $(BIN_DIR)/dnn_tests
APP_BINS := $(patsubst apps/%.cpp,$(BIN_DIR)/%,$(APP_SRCS))
DEMO_BINS := $(BIN_DIR)/train_xor $(BIN_DIR)/train_two_moons

.PHONY: all test run sanitize clean

all: $(LIB) $(APP_BINS) $(TEST_BIN)

$(OBJ_DIR)/src/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(ALL_CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/apps/%.o: apps/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(ALL_CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/tests/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(ALL_CXXFLAGS) -c $< -o $@

$(LIB): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(BIN_DIR)/%: $(OBJ_DIR)/apps/%.o $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(ALL_CXXFLAGS) $< $(LIB) $(LDLIBS) -o $@

$(TEST_BIN): $(TEST_OBJS) $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(ALL_CXXFLAGS) $(TEST_OBJS) $(LIB) $(LDLIBS) -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

run: $(DEMO_BINS)
	./$(BIN_DIR)/train_xor
	@echo
	./$(BIN_DIR)/train_two_moons

sanitize:
	$(MAKE) BUILD_DIR=build/sanitize \
		OPT_FLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" \
		test

clean:
	rm -rf build

-include $(LIB_OBJS:.o=.d) $(APP_OBJS:.o=.d) $(TEST_OBJS:.o=.d)
