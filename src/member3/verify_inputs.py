"""PRE-CHECK: confirm Members 1 and 2 handed over what their README/handoff say,
before any of it is uploaded to AWS.  Run from the repo's parent folder:
    python verify_inputs.py <path-to-Maritime-anomaly-detection> <path-to-folder-with-stage4_output-and-stage5_results>
Needs: pandas, pyarrow."""
import sys, glob, os, hashlib
import pandas as pd

repo, data = sys.argv[1], sys.argv[2]
HANDOVER = "--handover" in sys.argv   # only the handed-over Stage 4 run (4 ranks x 2 threads) has exactly 8 files
results = []
def check(name, cond, detail=""):
    results.append(cond); print(("PASS" if cond else "FAIL"), "-", name, detail)

# ---- Member 1 (stage 4 / 5) ----
s4 = pd.concat([pd.read_csv(f, dtype=str) for f in glob.glob(f"{data}/stage4_output/matches_*.csv")])
check("Stage 4 CSV rows == 132,737", len(s4) == 132_737, f"(got {len(s4):,})")
check("Stage 4 matched == 132,015", (s4.match_status == "matched").sum() == 132_015)
check("Stage 4 unmatched == 722", (s4.match_status == "unmatched").sum() == 722)
nfiles = len(glob.glob(f"{data}/stage4_output/matches_*.csv"))
if HANDOVER: check("Stage 4 handover: 8 files (4 ranks x 2 threads)", nfiles == 8)
else: print("INFO - Stage 4 files:", nfiles, "(a rerun with T threads/rank gives 4*T files; use compare_stage4.py for reruns)")

m = pd.read_parquet(f"{data}/stage5_results/sar_ais_matches.parquet")
check("Stage 5 matches rows == 132,737", len(m) == 132_737)
check("Stage 5 unique SAR == 11,926", m.sar_record_id.nunique() == 11_926)
check("Stage 5 == Stage 4 row count", len(m) == len(s4))
check("No duplicate SAR-AIS pairs", not m.duplicated(["sar_record_id", "ais_record_id"]).any())
check("No cross-region matches", ((m.match_status != "matched") | (m.sar_region == m.ais_region)).all())
l = pd.read_parquet(f"{data}/stage5_results/match_event_links.parquet")
check("Event links rows == 119,630", len(l) == 119_630)

# ---- Member 2 (AI) ----
a = pd.read_parquet(f"{repo}/ai/outputs/ai_vessel_anomaly_results.parquet")
check("AI parquet rows == 68,532", len(a) == 68_532)
check("AI parquet columns == 84", a.shape[1] == 84, f"(got {a.shape[1]})")
check("Models A-D, 17,133 vessels each", a.model.value_counts().to_dict() == {k: 17_133 for k in "ABCD"})
check("(vessel_id, model) is unique", not a.duplicated(["vessel_id", "model"]).any())
need = ["vessel_id","model","tier1_screening_level","tier1_rule_count","tier1_evidence","iforest_anomaly_score",
        "iforest_flag","iforest_rank","autoencoder_reconstruction_error","autoencoder_rank","autoencoder_flag"]
check("API-critical AI columns present", all(c in a.columns for c in need), str([c for c in need if c not in a.columns]))
geo = [c for c in a.columns if c.lower() in ("lat","lon","latitude","longitude") or c.lower().endswith(("_lat","_lon")) or "region" in c.lower()]
print("INFO - geo/region columns in AI table (needed for a map):", geo or "NONE -> map must join to Stage 5 via vessel id")

# ---- Binary inputs, if present (36-byte records) ----
for b in glob.glob(f"{data}/stage4_input/*/*.bin"):
    check(f"{os.path.basename(b)} size multiple of 36", os.path.getsize(b) % 36 == 0)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
