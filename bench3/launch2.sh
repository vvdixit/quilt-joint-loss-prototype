#!/bin/bash
# accuracy pass, second batch: wider coast, 7 x 7 grid, India map (affordable once the shocks are listed in a good order)
cd .
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=("" "" "")
i=0
for k in 0 1 2 3 4 5 6 7 8 9; do
  for st in weak strong; do
    for c in "coast4 $st 100 $((100+k))" "coast4 $st 30 $((30+k))" "grid $st 7x7 $((k+1))" "india $st 36 $((k+1))"; do
      W[$((i%3))]="${W[$((i%3))]} $c"; i=$((i+1)); done
  done
done
for j in 0 1 2; do caffeinate -i nohup .venv/bin/python3 allocation_benchmark3.py acc ${W[$j]} > bench3/acc2_$j.txt 2>&1 & done
wait
