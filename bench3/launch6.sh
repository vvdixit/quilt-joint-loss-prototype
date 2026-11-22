#!/bin/bash
cd .
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "launch3.sh|launch4.sh|launch5.sh" > /dev/null; do sleep 30; done
caffeinate -i .venv/bin/python3 sensitivity_exact.py > sensitivity_exact.txt 2>&1
