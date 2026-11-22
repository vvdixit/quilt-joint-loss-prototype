#!/bin/bash
cd .
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W1="coast weak 300 300 coast weak 300 301 coast weak 300 302 grid weak 7x7 1 india weak 36 1"
W2="coast strong 300 300 coast strong 300 301 coast strong 300 302 grid strong 7x7 1 india strong 36 1"
W3=""
for st in weak strong; do
  for n in 10 30 100; do for k in 0 1 2; do W3="$W3 coast $st $n $((n+k))"; done; done
  for g in 4x4 5x5 6x6; do for s in 1 2 3; do W3="$W3 grid $st $g $s"; done; done
done
caffeinate -i nohup python3 allocation_benchmark2.py $W1 > bench2/w1.txt 2>&1 &
caffeinate -i nohup python3 allocation_benchmark2.py $W2 > bench2/w2.txt 2>&1 &
caffeinate -i nohup python3 allocation_benchmark2.py $W3 > bench2/w3.txt 2>&1 &
