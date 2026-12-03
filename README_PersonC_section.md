### 16. Person C: Cloud Deployment, Integration and Application (AWS)

> Status: **in progress**. Cells marked `TBD` are filled only with measured results.

**Scope change (approved by the team):** following the HPC course evaluator's request, parallelism is implemented with MPI + OpenMP in Person A's matching stage. The proposal's PySpark/EMR benchmark is therefore not part of this repository, and Person C deploys the existing MPI + OpenMP program on a single EC2 instance rather than a cluster. The data volume (about 2.34 million AIS and 11,926 SAR records, roughly 85 MB as 36-byte binary records) does not justify a distributed cluster.

#### 16.1 AWS architecture (AWS Free plan)
| Component | Service | Purpose |
|---|---|---|
| Object storage | Amazon S3 (single bucket, prefixed folders) | Binary inputs, Stage 4/5 outputs, AI outputs, benchmark logs |
| HPC reproduction | Amazon EC2 `c7i-flex.large` (Free-plan eligible, 2 vCPUs) | Rebuild and re-run `stage4_hybrid_match` on a cloud VM; check output equivalence |
| Serving | Amazon EC2 (Free-plan eligible type), started only for testing and demo | FastAPI + Streamlit |
| Cost control | AWS Budgets + Billing credit balance | Alerts; the Free plan cannot spend beyond its credits |

#### 16.2 Verification
- Input verification: `member3/verify_inputs.py --handover` (23 of 23 checks passed on the handed-over data).
- Reproducibility of Stage 4 on EC2: `member3/compare_stage4.py` against the handed-over output. Result: `TBD`
- Integrity of S3 transfer: SHA-256 manifests before/after upload. Result: `TBD`

#### 16.3 Parallel performance (4 MPI ranks x OpenMP threads per rank)
The matcher is fixed at 4 MPI ranks (one per region), so the controlled variable is the number of OpenMP threads per rank, p. Definitions: S(p) = T(1)/T(p) and E(p) = S(p)/p with the MPI ranks held at 4. Job time is the slowest rank; the timed region is the OpenMP matching loop only (file reading and the AIS sort are excluded). Each setting was run 5 times; the median is reported. Every run was checked against the handed-over Stage 4 output with `compare_stage4.py`.

**Scaling measurement (local machine, `TBD` logical processors, `TBD` CPU, WSL2):** only settings that do not oversubscribe the hardware are interpreted as scaling.
| Threads per rank | Total threads | Job time (s), median of 5 | Speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 4 | TBD | 1.00 | 1.00 |
| 2 | 8 | TBD | TBD | TBD |

**Cloud reproduction (AWS `c7i-flex.large`, 2 vCPUs, Open MPI `TBD`, GCC `TBD`):** the Free plan offers no larger compute instance, so 4 ranks run with `--oversubscribe`. These runs demonstrate that the program builds and produces the identical result (132,737 rows; 132,015 matched; 722 unmatched) on AWS; their timings are not used as scaling evidence.
| Threads per rank | Job time (s), median of 5 | Output identical to handover |
|---:|---:|---|
| 1 | TBD | TBD |
| 2 | TBD | TBD |

#### 16.4 API and dashboard
Serves `ai/outputs/ai_vessel_anomaly_results.parquet` filtered by `vessel_id` and `model`. Isolation Forest and Autoencoder scores and ranks are shown as separate outputs and are never combined into a single confidence value. Terminology follows Section 12: behavioural anomaly, investigation candidate, flagged for review.

#### 16.5 Measured AWS cost
Actual spend from Cost Explorer: `TBD` (budget cap US$30).
