"""Parse run_benchmark.sh logs. Job time = slowest MPI rank (the job ends when the last rank ends).
Timed region in the C code = the OpenMP matching loop only (file reading and the AIS qsort are not timed).
Speedup S(p)=T(p=1)/T(p), efficiency E(p)=S(p)/p, p = OpenMP threads per rank, MPI ranks fixed at 4."""
import re, sys, glob, os, statistics as st
pat = re.compile(r"Rank (\d+) .*Time: ([\d.]+) s")
runs = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "T*_r*.log"))):
    T = int(re.search(r"T(\d+)_r", f).group(1))
    t = [float(m.group(2)) for m in map(pat.search, open(f)) if m]
    if len(t) != 4: sys.exit(f"{f}: expected 4 rank lines, found {len(t)}")
    runs.setdefault(T, []).append(max(t))
base = st.median(runs[min(runs)]); p0 = min(runs)
print("threads_per_rank,total_threads,runs,median_job_s,min_s,max_s,speedup,efficiency")
for T in sorted(runs):
    med = st.median(runs[T]); S = base / med; E = S / (T / p0)
    print(f"{T},{4*T},{len(runs[T])},{med:.4f},{min(runs[T]):.4f},{max(runs[T]):.4f},{S:.3f},{E:.3f}")
