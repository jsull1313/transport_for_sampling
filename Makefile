CONFIG ?= /Users/johnsullivan/Desktop/transport_methods_for_sampling/configs/overnight_sweep.json

.PHONY: overnight-sweep overnight-plots

overnight-sweep:
	python3 /Users/johnsullivan/Desktop/transport_methods_for_sampling/scripts/run_overnight_sweep.py --config $(CONFIG)

overnight-plots:
	python3 /Users/johnsullivan/Desktop/transport_methods_for_sampling/scripts/plot_overnight_results.py --config $(CONFIG)
