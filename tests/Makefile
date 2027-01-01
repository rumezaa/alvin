# Runs the cocotb tests for one module with Icarus Verilog.
# Usage (from this folder):
#   make                      -> runs test_mac_pe against rtl/mac_pe.v
#   make TOP=other_module     -> runs test_other_module against rtl/other_module.v
#   make net                  -> runs the whole digit net on layer_unit (run_net.py)
#   make digit                -> runs one digit (DIGIT_IN / DIGIT_OUT json files, run_digit.py)
#   make gesture              -> runs the gesture CNN on layer_unit (run_gesture.py, NUM_GESTURES=40)
#   make gesture_engine       -> runs the gesture CNN on tile_engine (run_gesture_engine.py)
#   make gesture_chip         -> the whole CNN on net_engine, real gestures (NUM_GESTURES=20)
#   make chip_server          -> keeps net_engine running, answers gestures on localhost:5050 (serve_net.py)
#   make chip_server PHONE=1  -> the same with 6 channels (phone acceleration + rotation) and the phone weights
# Waveforms are saved to sim_build/<module>/<module>.fst  (open with: gtkwave sim_build/mac_pe/mac_pe.fst)

TOP ?= mac_pe

SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(wildcard $(PWD)/../rtl/*.v)
COCOTB_TOPLEVEL = $(TOP)
TEST_MODULE ?= test_$(TOP)
COCOTB_TEST_MODULES = $(TEST_MODULE)
WAVES = 1
# One build folder per module, so switching TOP never reuses the wrong build
SIM_BUILD = sim_build/$(TOP)

# PHONE=1: net_engine with 6 input channels and the weights from gesture_phone_train.py
ifeq ($(PHONE),1)
COMPILE_ARGS += -Pnet_engine.C_IN=6
SIM_BUILD = sim_build/$(TOP)_phone
export GESTURE_WEIGHTS := $(PWD)/../python/gesture_model/gesture_weights_phone_int8.npz
endif

# Lets test files import python/quantize.py (golden model)
export PYTHONPATH := $(PWD)/../python:$(PWD)/../python/gesture_model:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: net digit gesture gesture_engine gesture_chip chip_server
net:
	$(MAKE) TOP=layer_unit TEST_MODULE=run_net WAVES=0

digit:
	$(MAKE) TOP=layer_unit TEST_MODULE=run_digit WAVES=0

gesture:
	$(MAKE) TOP=layer_unit TEST_MODULE=run_gesture WAVES=0

gesture_engine:
	$(MAKE) TOP=tile_engine TEST_MODULE=run_gesture_engine WAVES=0

gesture_chip:
	$(MAKE) TOP=net_engine WAVES=0 COCOTB_TEST_FILTER=test_real_gestures

chip_server:
	$(MAKE) TOP=net_engine TEST_MODULE=serve_net WAVES=0
