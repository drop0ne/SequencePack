CC ?= cc
CXX ?= c++
PYTHON ?= python3
WARN = -Wall -Wextra -Wpedantic -Wconversion -Werror
OPT ?= -O2
BIN ?= build
CHECK = $(BIN)/check-c $(BIN)/check-cpp
SAN = -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie

.PHONY: all test bench sanitize clean
all: $(CHECK)

$(BIN):
	mkdir -p $@
$(BIN)/check-c: tests/native.c c/sequence_pack.h | $(BIN)
	$(CC) $(WARN) $(OPT) -std=c11 $< -o $@
$(BIN)/check-cpp: tests/native.cpp cpp/sequence_pack.hpp | $(BIN)
	$(CXX) $(WARN) $(OPT) -std=c++17 $< -o $@

test: all
	$(PYTHON) -B tests/check.py $(BIN)
bench: all
	$(PYTHON) -B tests/check.py $(BIN) --bench
sanitize:
	$(MAKE) BIN=build-san OPT="$(SAN)" test

clean:
	$(RM) build/check-c build/check-cpp build-san/check-c build-san/check-cpp
