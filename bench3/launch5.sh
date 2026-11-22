#!/bin/bash
cd .
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "launch3.sh|launch4.sh" > /dev/null; do sleep 30; done
caffeinate -i .venv/bin/python3 allocation_benchmark3.py time again trees pilot > bench3/time4.txt 2>&1
