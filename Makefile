# SeedMind - portable C11 build. No external dependencies.
CC      ?= cc
CSTD    ?= -std=c11
OPT     ?= -O3
WARN    := -Wall -Wextra
OPENMP  ?= auto
# Native vectorisation is opt-in and probed: a toolchain that rejects
# -march=native (cross-compiling, an old Termux clang) still builds, just
# without the hand-tuned instruction selection. SIMD_NATIVE=0 forces it off.
SIMD_NATIVE ?= auto
LDLIBS  := -lm
PREFIX  ?= $(HOME)/.local

SRC := core/seed_mentalese.c core/seed_fold.c core/seed_vm.c core/seed_brain.c core/seed_cortex.c \
       core/seed_predict.c core/seed_bridge.c core/seed_sparse.c core/seed_stream.c core/seed_audio.c \
       core/seed_vision.c core/seed_scene.c core/main.c
OBJ := $(SRC:.c=.o)
BIN := bin/seedmind-core

ifeq ($(OPENMP),auto)
  # Probe once: a toolchain without libgomp/libomp simply builds serial.
  OPENMP := $(shell printf 'int main(void){return 0;}' | $(CC) -fopenmp -x c - -o /dev/null >/dev/null 2>&1 && echo 1 || echo 0)
endif

ifeq ($(OPENMP),1)
  CFLAGS += -fopenmp -DSM_OPENMP
  LDLIBS += -fopenmp
endif

ifeq ($(SIMD_NATIVE),auto)
  SIMD_NATIVE := $(shell printf 'int main(void){return 0;}' | $(CC) -march=native -x c - -o /dev/null >/dev/null 2>&1 && echo 1 || echo 0)
endif

ifeq ($(SIMD_NATIVE),1)
  # The hot loops are popcounts over 256-bit signatures, dot products over the
  # residual stream and the Adam update: exactly what -march=native unrolls and
  # vectorises without a single intrinsic in the source.
  CFLAGS += -march=native -ftree-vectorize -fno-math-errno
endif

CFLAGS += $(CSTD) $(OPT) $(WARN) -ftree-vectorize -fno-math-errno -D_DEFAULT_SOURCE -Icore
PYTHON ?= python3

.PHONY: all run test clean install bench selftest

all: $(BIN)

$(BIN): $(OBJ)
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDLIBS)

core/%.o: core/%.c core/seed_core.h core/seed_cortex.h core/seed_predict.h core/seed_fold.h core/seed_vm.h core/seed_bridge.h core/seed_sparse.h
	$(CC) $(CFLAGS) -c -o $@ $<

run: $(BIN)
	$(PYTHON) server/app.py --open

test: $(BIN)
	$(PYTHON) tests/smoke_test.py
	$(PYTHON) tests/test_cortex.py
	$(PYTHON) tests/test_syntax.py
	$(PYTHON) tests/test_sensors.py
	$(PYTHON) tests/test_voice.py
	$(PYTHON) tests/test_sleep_biphasic.py
	$(PYTHON) tests/test_ui.py
	$(PYTHON) tests/test_cognition.py
	$(PYTHON) tests/test_persistence.py
	$(PYTHON) tests/test_portability.py
	$(PYTHON) tests/test_scale.py
	$(PYTHON) tests/test_predict.py
	$(PYTHON) tests/test_vita.py
	$(PYTHON) tests/test_entity.py
	$(PYTHON) tests/entity_live.py
	$(PYTHON) tests/test_organs.py
	$(PYTHON) tests/test_tutor.py
	$(PYTHON) tests/test_evolution.py
	$(PYTHON) tests/test_hardening.py

selftest: $(BIN)
	./$(BIN) --selftest

bench: $(BIN)
	./$(BIN) --bench 500

corpus:
	$(PYTHON) scripts/build_corpus.py --out runtime/corpus/large.txt

install: $(BIN)
	bash install.sh

clean:
	rm -f $(OBJ) $(BIN)
	rm -rf bin
