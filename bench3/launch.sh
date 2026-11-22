#!/bin/bash
# accuracy pass: three workers, cells interleaved so the workers finish together
cd .
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=("" "" "")
i=0
for k in 0 1 2 3 4 5 6 7 8 9; do
  for st in weak strong; do
    for n in 300 100 30 10; do W[$((i%3))]="${W[$((i%3))]} coast $st $n $((n+k))"; i=$((i+1)); done
    for g in 6x6 5x5 4x4; do W[$((i%3))]="${W[$((i%3))]} grid $st $g $((k+1))"; i=$((i+1)); done
  done
done
for j in 0 1 2; do caffeinate -i nohup .venv/bin/python3 allocation_benchmark3.py acc ${W[$j]} > bench3/acc$j.txt 2>&1 & done
wait
