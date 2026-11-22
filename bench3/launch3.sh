#!/bin/bash
# quiet CPU jobs, one after another: third timing pass (faster min-fill), then the long-range benchmark
cd .
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f likelihood_composite.py > /dev/null; do sleep 30; done
caffeinate -i .venv/bin/python3 allocation_benchmark3.py time again > bench3/time3.txt 2>&1
caffeinate -i .venv/bin/python3 hybrid_benchmark3.py > hybrid_benchmark3.txt 2>&1
