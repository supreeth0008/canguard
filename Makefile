# CANGuard - edge anomaly detection for automotive CAN telemetry
#
#   make          build the detector
#   make demo     regenerate data, retrain the model, build, run
#   make clean    remove build output

CC      ?= cc
CFLAGS  ?= -O2 -std=c99 -Wall -Wextra -pedantic
PYTHON  ?= python3

BIN      = canguard
SRC      = src/canguard.c

all: $(BIN)

$(BIN): $(SRC) src/model.h
	$(CC) $(CFLAGS) $(SRC) -o $(BIN) -lm

# model.h is checked in, so this only runs if you delete it.
src/model.h:
	$(PYTHON) tools/gen_data.py
	$(PYTHON) tools/train.py

train:
	$(PYTHON) tools/gen_data.py
	$(PYTHON) tools/train.py

demo: train $(BIN)
	./$(BIN) data/test.csv

# Run the five-stage rebuild harness against your own attempts.
practice:
	./rebuild/check.sh starter

clean:
	rm -f $(BIN)

.PHONY: all train demo practice clean
