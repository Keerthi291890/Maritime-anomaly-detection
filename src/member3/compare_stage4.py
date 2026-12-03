"""Check that a re-run of Member 1's MPI+OpenMP matcher (e.g. on EC2) reproduces
the handed-over Stage 4 output exactly.  Pure Python (no pandas needed).

Usage: python compare_stage4.py <reference_dir> <new_dir>
The thread-split of the CSV files may differ between runs, so we compare the
union of rows, keyed by (sar_record_id, ais_record_id)."""
import csv, glob, sys, os

def load(d):
    rows = {}
    for f in sorted(glob.glob(os.path.join(d, "matches_*.csv"))):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                k = (r["sar_record_id"], r["ais_record_id"])
                if k in rows:
                    sys.exit(f"DUPLICATE pair {k} in {d}")
                rows[k] = (r["match_method"], r["match_status"], float(r["distance_km"]))
    return rows

ref, new = load(sys.argv[1]), load(sys.argv[2])
print(f"reference rows: {len(ref):,} | new rows: {len(new):,}")
ok = True
if ref.keys() != new.keys():
    ok = False
    print("PAIR SETS DIFFER:", len(ref.keys() - new.keys()), "missing,", len(new.keys() - ref.keys()), "extra")
else:
    bad = [k for k in ref if ref[k][:2] != new[k][:2] or abs(ref[k][2] - new[k][2]) > 1e-6]
    if bad:
        ok = False
        print("ATTRIBUTE MISMATCHES:", len(bad), "e.g.", bad[:3])
print("RESULT:", "IDENTICAL" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
