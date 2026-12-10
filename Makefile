CC       ?= clang
UNAME_S  := $(shell uname -s)
UNAME_M  := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  CPU_FLAGS ?= -mcpu=apple-m1
else
  CPU_FLAGS ?=
endif

CFLAGS   := -O3 $(CPU_FLAGS) -pthread -std=c11 -Wall -Wextra
BUILD_DIR := build
BIN      := $(BUILD_DIR)/syms4_30bit_schur_neon4
SRC      := src/syms4_30bit_schur_neon4.c

LAKE     := $(shell if [ -x /opt/homebrew/bin/lake ]; then echo /opt/homebrew/bin/lake; else echo lake; fi)
TECTONIC := $(shell if [ -x /opt/homebrew/bin/tectonic ]; then echo /opt/homebrew/bin/tectonic; else echo tectonic; fi)

.PHONY: all build test lean paper clean

all: build lean paper

build:
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $(BIN) $(SRC)

test: build
	@echo "[test] Running 24b/28b/30b exact cross-check & kernel invariant self-test..."
	@python3 tests/selftest.py $(BIN)

lean:
	cd lean4 && $(LAKE) build

paper:
	cd paper && $(TECTONIC) paper.tex

clean:
	rm -rf $(BUILD_DIR) sage/*.sage.py
