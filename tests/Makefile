# Runs the cocotb tests for one module with Icarus Verilog.
# Usage (from this folder):
#   make                      -> runs test_mac_pe against rtl/mac_pe.v
#   make TOP=other_module     -> runs test_other_module against rtl/other_module.v
# Waveforms are saved to sim_build/<module>/<module>.fst  (open with: gtkwave sim_build/mac_pe/mac_pe.fst)

TOP ?= mac_pe

SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(wildcard $(PWD)/../rtl/*.v)
COCOTB_TOPLEVEL = $(TOP)
COCOTB_TEST_MODULES = test_$(TOP)
WAVES = 1
# One build folder per module, so switching TOP never reuses the wrong build
SIM_BUILD = sim_build/$(TOP)

include $(shell cocotb-config --makefiles)/Makefile.sim
