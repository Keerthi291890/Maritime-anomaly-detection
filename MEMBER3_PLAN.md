# Member 3 (Person C) — Plan: AWS deployment, integration, dashboard

## 0. What the repo actually contains (verified from the zip)
- Member 1: Python Stages 1-5 + `stage4_hybrid_match.c` (MPI + OpenMP). Hard-coded to **exactly 4 MPI ranks** (one per region); threads set by `OMP_NUM_THREADS`. Prints per-rank time only (no sequential baseline, no speedup table).
- Member 2: `ai/` (features, Tier 1 rules, Isolation Forest, tabular Autoencoder replacing GRU, A-D ablation). Handoff file: `ai/outputs/ai_vessel_anomaly_results.parquet` (68,532 rows, key = `vessel_id` + `model`).
- No Spark/EMR code exists in the repo (pyspark is only in requirements.txt). With the evaluator's change, the proposal's EMR benchmark is replaced by MPI + OpenMP.
- Data is small: 2,342,734 AIS + 11,926 SAR records x 36 bytes ~ 85 MB of binary input. This is a single-machine job, so a Spark cluster would be wasted money.

## 1. Services chosen (and dropped)
| Service | Role | Why |
|---|---|---|
| EC2 `c7i.2xlarge` (8 vCPU), on-demand, started only for runs | Re-run Member 1's `mpirun -np 4` x OpenMP threads; thread-scaling benchmark (1/2/4/8) | 4 ranks x 2 threads = 8 threads fits 8 vCPU exactly. ~US$0.357/h in us-east-1 / ap-south-1 (confirm on the AWS pricing page) |
| EC2 `t3.small` (free-tier eligible) | FastAPI + Streamlit, always on during demo week | cheap; reads parquet from local disk |
| S3 (one bucket, prefixes) | `stage4_input/`, `stage4_output/`, `stage5_results/`, `ai_outputs/`, `benchmarks/` | ~100 MB total, negligible cost |
| AWS Budgets | Alerts at 50/80/100% of a US$30 self-imposed cap | required in proposal Sec. 8; also earns credits |
| Dropped | EMR, Step Functions, ECS, Lambda, SageMaker | Not needed for ~85 MB; proposal already made them optional |

Estimated spend: 10 h of c7i.2xlarge ~ US$3.6 + dashboard instance + S3 pennies -> far below US$100.

## 2. Account check (do first)
Free-plan EC2 eligibility for accounts created on/after 15 Jul 2025 lists t3.micro, t3.small, t4g.micro, t4g.small, c7i-flex.large, m7i-flex.large (AWS EC2 docs). `c7i.2xlarge` is not on that list, so you may need to **upgrade to the Paid plan** (credits still apply, but charges beyond credits become real — hence Budgets). Check:
`aws ec2 describe-instance-types --filters Name=free-tier-eligible,Values=true --query "InstanceTypes[*].[InstanceType]" --output text | sort`
Fallback if you stay on Free plan: `c7i-flex.large` (2 vCPU) — run `--oversubscribe`, and benchmark threads 1/2 only; state this limitation in the report.

## 3. Steps
**A. Verify BEFORE (local)**
1. Put `stage4_output/` and `stage5_results/` next to the repo (or set `MARITIME_DATA_DIR`).
2. `pip install pandas pyarrow` then `python verify_inputs.py <repo> <data_dir>` -> all checks must pass. Note the "geo columns" INFO line: if the AI table has no lat/lon, the map must join to Stage 5 (decide with Member 2 now).
3. `python make_manifest.py <upload_folder> > manifest_before.txt`
4. Agree the deviations list (GRU->Autoencoder, EMR->MPI/OpenMP, labelled benchmark not done) with Members 1 and 2 so the README says the same thing.

**B. AWS setup**
5. Enable MFA on root; create an IAM admin user; set region (ap-south-1 Mumbai is closest).
6. Billing -> Budgets: monthly cost budget US$30, alerts 50/80/100%.
7. Create bucket `maritime-anomaly-<yourid>` (block public access ON, default encryption ON). `aws s3 sync` each folder to its prefix.
8. Create IAM role for EC2 with read/write limited to that bucket; attach to both instances (no access keys on servers).

**C. Run Member 1's HPC code on EC2**
9. Launch c7i.2xlarge (Ubuntu 24.04, 30 GB gp3). `sudo apt install -y build-essential openmpi-bin libopenmpi-dev`.
10. Copy repo + `stage4_input` from S3. Build: `mpicc -O3 -fopenmp src/stage4_hybrid_match.c -lm -o src/stage4_hybrid_match`
11. Correctness run (same as Member 1): `mkdir -p out_t2; OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE mpirun -np 4 ./src/stage4_hybrid_match stage4_input out_t2` (drop `--oversubscribe` on 8 vCPU; Open MPI may need `--bind-to none`).
12. `python compare_stage4.py stage4_output out_t2` -> must print IDENTICAL.
13. Benchmark: for T in 1 2 4 8, run 5x each, record the per-rank "Time" lines (job time = slowest rank). Report speedup S=T1/Tp and efficiency E=S/p (proposal Sec. 3 definitions). Also run `compare_stage4.py` for T=1 and T=8 (results must not depend on thread count). Save logs to `s3://.../benchmarks/`.
14. **Stop the instance** immediately after.

**D. API + dashboard (t3.small)**
15. FastAPI endpoints: `/models`, `/vessels?model=D&top=50&by=iforest|autoencoder`, `/vessel/{id}?model=D` (returns Tier 1 evidence, both scores and ranks, kept separate), `/health`. Never merge scores or output a combined "confidence".
16. Streamlit: model selector A-D, ranked table, evidence panel, map only if coordinates are available. Use approved wording (behavioural anomaly / investigation candidate / flagged for review); show the disclaimer from Sec. 7 of the proposal.
17. Security group: open only 8501 (and 22 from your IP). Keep the API on localhost behind Streamlit.

**E. Verify AFTER**
18. `aws s3 sync s3://... downloaded/` then `python make_manifest.py downloaded > manifest_after.txt`; `diff manifest_before.txt manifest_after.txt` -> empty.
19. API test: row counts per model = 17,133; a few `vessel_id` lookups equal the parquet values; flagged counts match `ai/outputs/tier2_isolation_forest_summary.json` (A=4,114, B=1,956, C=1,295 ...).
20. Cost: Billing -> Cost Explorer, screenshot for the report appendix; confirm no running instances/EBS leftovers.
21. Update README (section in `README_PersonC_section.md`, fill the TBD cells with your measured numbers only) and commit.

## 4. Things to flag to the team
- Binary input must be present on EC2: `stage4_input/*.bin` was not in the zip — get it from Member 1 (or regenerate with `stage4_prepare_inputs.py`, which needs `processed_v2`).
- Path mismatches: README says `data/...`, zip has `stage4_output/` at top level, `ai/config.py` expects `../hpc_data`. Pick one layout.
- Load imbalance: Argentina has ~1.1M AIS records, Senegal 4,697 SAR records, so rank times will differ; report both per-rank and job time.
- Not done by anyone: labelled benchmark; PySpark/EMR study. Say so plainly.
