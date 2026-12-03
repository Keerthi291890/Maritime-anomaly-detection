#!/usr/bin/env bash
# Run on the EC2 HPC instance, from the repo root, after building src/stage4_hybrid_match.
# Usage: bash run_benchmark.sh <stage4_input_dir> <reference_stage4_output_dir> [bench_dir]
# Env:   MPI_EXTRA="--oversubscribe" (needed when the machine has fewer than 4 slots, e.g. a 2-vCPU instance)
#        THREADS="1 2" (OpenMP threads per rank; MPI ranks fixed at 4)   REPS=5   MPI_EXTRA="--oversubscribe" (only if vCPUs < 4)
set -euo pipefail
IN=${1:?stage4_input dir}; REF=${2:?reference stage4_output dir}; B=${3:-bench}
THREADS=${THREADS:-"1 2"}; REPS=${REPS:-5}
mkdir -p "$B/logs"
{ lscpu; free -h; mpirun --version | head -1; gcc --version | head -1; } > "$B/machine.txt" 2>&1
for T in $THREADS; do
  for r in $(seq 1 "$REPS"); do
    D="$B/out_T${T}_r${r}"; rm -rf "$D"; mkdir -p "$D"
    echo "== T=$T run $r =="
    OMP_NUM_THREADS=$T OMP_DYNAMIC=FALSE mpirun ${MPI_EXTRA:-} --bind-to none -np 4 \
      ./src/stage4_hybrid_match "$IN" "$D" | tee "$B/logs/T${T}_r${r}.log"
    python3 src/member3/compare_stage4.py "$REF" "$D" | tail -1 | tee -a "$B/logs/compare.txt"
    [ "$r" -gt 1 ] && rm -rf "$D"   # keep one output per thread setting
  done
done
python3 src/member3/summarize_benchmark.py "$B/logs" | tee "$B/benchmark_summary.csv"
