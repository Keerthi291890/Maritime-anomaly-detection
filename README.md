# Maritime Anomaly Detection

## Scalable Multimodal Maritime Anomaly Detection using Hybrid HPC Processing, AI-Based Behavioral Analysis, and Cloud Deployment

This project develops a scalable maritime anomaly-detection pipeline that combines **AIS data, SAR–AIS matching, high-performance computing, machine-learning-based behavioral analysis, and cloud-based application deployment**.

The project is organized as an end-to-end pipeline:

```text
Raw Maritime Data
       |
       v
Stage 1 — Raw Data Auditing
       |
       v
Stage 2 — Data Normalization
       |
       v
Stage 3 — Independent Dataset Validation
       |
       v
Stage 4 — Hybrid MPI + OpenMP SAR–AIS Matching
       |
       v
Stage 5 — Result Integration and Event Enrichment
       |
       v
Feature Engineering
       |
       v
AI-Based Behavioral Anomaly Analysis
       |
       +-----------------------------+
       |                             |
       v                             v
Deterministic Rules          Machine Learning Models
       |                             |
       +-------------+---------------+
                     |
                     v
              Consolidated
              AI Results
                     |
                     v
          AWS Cloud Integration
                     |
          +----------+----------+
          |                     |
          v                     v
      FastAPI              Streamlit
         API                Dashboard
          |                     |
          +----------+----------+
                     |
                     v
          Vessel-Level Analysis
          + AIS-Presence Context
```

The project therefore combines **data engineering, HPC, machine learning, geospatial processing, cloud computing, and application development** into a single reproducible workflow.

---

## 1. Project Overview

Maritime surveillance produces large amounts of heterogeneous information from sources such as:

- Automatic Identification System (AIS) data;
- Synthetic Aperture Radar (SAR) observations;
- vessel metadata;
- spatial and temporal information.

The central objective of this project is to construct a scalable pipeline capable of processing these data sources, integrating SAR and AIS observations, engineering vessel-level behavioral features, and identifying potentially anomalous vessel behavior.

The project has three major technical layers:

1. **HPC data processing**
   - large-scale data preparation;
   - validation;
   - SAR–AIS matching;
   - hybrid MPI + OpenMP execution.

2. **AI-based anomaly analysis**
   - behavioral feature engineering;
   - deterministic rule baseline;
   - Isolation Forest;
   - tabular Autoencoder;
   - modality ablation;
   - consistency and case-study analysis.

3. **Cloud/application integration**
   - AWS S3 artifact storage;
   - AWS EC2 execution environment;
   - FastAPI service;
   - Streamlit dashboard;
   - reproducibility and deployment validation.

---

## 2. Study Regions

The project uses maritime data from the selected study regions represented in the supplied datasets.

The processing pipeline preserves the spatial metadata associated with the source observations and uses region information during validation and downstream analysis.

The project does not claim that the resulting AI scores constitute legally verified maritime violations or illegal-fishing ground truth.

---

## 3. Source Datasets

The project combines multiple maritime data sources.

### 3.1 AIS data

AIS provides vessel-related observations including vessel identifiers, timestamps, geographic coordinates, and associated metadata.

AIS information is used for:

- vessel identification;
- spatial presence analysis;
- temporal aggregation;
- behavioral feature construction;
- association with SAR observations.

### 3.2 SAR observations

SAR observations provide remote-sensing information that can be associated with AIS observations through spatial and temporal matching.

The SAR–AIS matching stage is implemented using a hybrid MPI + OpenMP HPC program.

### 3.3 Vessel metadata

A vessel dictionary is used to maintain the relationship between vessel codes and internal vessel identifiers.

The validated vessel dictionary contains:

```text
vessel_code
vessel_id
```

### 3.4 AIS-presence metadata

The application layer uses AIS-presence records to provide spatial context for the AI results.

The validated presence metadata contains fields including:

```text
record_id
date
vessel_id
lat
lon
region
h3_cell
pull_id
source_file
```

---

# 4. Project Directory Structure

The repository contains the data-processing, AI, HPC, and application components.

A simplified structure is:

```text
Maritime-anomaly-detection/
│
├── src/
│   ├── stage4_hybrid_match.c
│   └── member3/
│       ├── compare_stage4.py
│       └── run_benchmark.sh
│
├── app/
│   ├── api.py
│   └── dashboard.py
│
├── hpc_data/
│   ├── stage4_input/
│   ├── stage4_output/
│   ├── stage5_results/
│   ├── ai_outputs/
│   └── dashboard_data/
│
├── README.md
└── project-specific validation and configuration files
```

The exact data files used during the project are preserved separately from the source-code repository where appropriate.

---

# 5. End-to-End Processing Pipeline

## Stage 1 — Raw Data Auditing

The first stage examines the supplied maritime datasets before processing.

The purpose is to identify:

- available files;
- schemas;
- missing values;
- malformed records;
- metadata inconsistencies;
- spatial and temporal coverage;
- dataset relationships.

This stage prevents downstream processing from silently operating on inconsistent input data.

---

## Stage 2 — Data Normalization

The raw datasets are normalized into consistent representations required by later processing stages.

This includes:

- schema normalization;
- identifier normalization;
- coordinate handling;
- timestamp handling;
- region metadata preservation;
- preparation of data structures suitable for HPC processing.

---

## Stage 3 — Independent Dataset Validation

Before executing the expensive matching stage, the prepared datasets are independently validated.

The objective is to ensure that:

- required columns exist;
- identifiers are consistent;
- spatial metadata are valid;
- temporal information can be interpreted;
- input partitions are internally consistent.

This establishes the input contract for the HPC stage.

---

# 6. Stage 4 — Hybrid MPI + OpenMP SAR–AIS Matching

Stage 4 is the main HPC component of the project.

The SAR and AIS observations are matched using a hybrid parallel implementation combining:

- **MPI** for distributed processing across ranks;
- **OpenMP** for shared-memory parallelism within each rank.

The core implementation is:

```text
src/stage4_hybrid_match.c
```

The hybrid architecture is:

```text
                 Input data
                     |
                     v
              MPI process launch
                     |
          +----------+----------+
          |          |          |
       MPI Rank 0  Rank 1    Rank N
          |          |          |
       OpenMP      OpenMP    OpenMP
       threads     threads   threads
          |          |          |
          +----------+----------+
                     |
                     v
             SAR–AIS matching
                     |
                     v
              Partitioned output
```

The implementation was compiled with OpenMPI and OpenMP support.

Example compilation:

```bash
mpicc -O3 -fopenmp src/stage4_hybrid_match.c -lm -o src/stage4_hybrid_match
```

---

## 6.1 Stage 4 output

The validated Stage 4 processing produced:

```text
Total output rows: 132,737
```

The output was distributed across:

```text
4 MPI ranks × 2 OpenMP threads
```

with the corresponding output partitions preserved for downstream integration.

---

# 7. Stage 5 — Result Integration and Event Enrichment

Stage 5 integrates the SAR–AIS matching results and enriches the matched observations with event-level information.

The principal output includes:

```text
sar_ais_matches.parquet
```

with:

```text
Rows: 132,737
Columns: 21
Unique SAR observations: 11,926
```

The validation confirmed:

- no duplicate SAR–AIS pairs;
- no cross-region matches;
- event links were generated consistently.

The event-link output contains:

```text
119,630 event links
```

The resulting enriched data provide the foundation for the AI feature-engineering stage.

---

# 8. Final Data-Processing Validation

The Stage 4 and Stage 5 outputs were independently checked before being handed to the AI component.

The validation process checked:

- row counts;
- identifiers;
- duplicate relationships;
- spatial consistency;
- region consistency;
- event relationships;
- output-file structure.

This separation between data processing and AI analysis allows errors in the HPC pipeline to be distinguished from errors in the downstream machine-learning pipeline.

---

# 9. Handover Between Data Processing and AI Components

The validated Stage 5 outputs were handed over to the AI component.

The AI component does not treat the SAR–AIS matching output as a single anomaly label.

Instead, the integrated data are transformed into vessel-level behavioral features.

The resulting workflow is:

```text
Validated SAR–AIS matches
          |
          v
Event-level integration
          |
          v
Feature engineering
          |
          v
Vessel-level behavioral representation
          |
          v
Rule + ML anomaly analysis
```

---

# 10. AI-Based Behavioral Anomaly Analysis

The AI component performs behavioral anomaly analysis using several complementary approaches.

The purpose is not to claim that every high anomaly score represents a confirmed maritime violation.

Instead, the models identify observations or vessels whose observed behavior differs from the learned or rule-defined patterns.

---

## 10.1 Feature Engineering

Features are constructed from the integrated maritime data.

The feature-engineering stage converts lower-level observations into vessel-level behavioral information suitable for anomaly detection.

The engineered representation incorporates information from the available modalities while preserving the distinction between:

- observed data;
- derived features;
- model outputs.

---

## 10.2 Tier 1 — Deterministic Rule Baseline

A deterministic rule-based baseline is implemented first.

This provides an interpretable reference against which the machine-learning approaches can be compared.

The rule layer is useful because:

- it is easy to inspect;
- it provides transparent triggers;
- it provides a baseline for model comparison;
- it helps identify whether ML detections are consistent with obvious behavioral patterns.

---

## 10.3 Tier 2 — Isolation Forest

Isolation Forest is used as an unsupervised anomaly-detection model.

The model identifies observations that are relatively easy to isolate from the learned population.

Its role in the project is to provide a classical machine-learning anomaly baseline.

The Isolation Forest output is evaluated together with the deterministic baseline rather than being treated as ground truth.

---

## 10.4 Tier 3 — Tabular Autoencoder

A tabular Autoencoder is used as a second machine-learning approach.

The Autoencoder learns to reconstruct the feature representation.

Large reconstruction errors can indicate observations that differ from the learned behavioral distribution.

This provides a complementary anomaly signal to Isolation Forest.

---

## 10.5 A–D Modality Ablation

A modality-ablation analysis is used to investigate the contribution of different feature groups.

Instead of evaluating only the final feature set, different combinations of available information are compared.

This helps answer:

> Does the anomaly signal depend on one particular modality, or does it remain present when different feature groups are removed?

The ablation analysis therefore supports interpretation of the model results rather than simply reporting one final score.

---

## 10.6 Rule–ML Consistency and Case-Study Inspection

The AI results are compared with the deterministic rule outputs.

The purpose is to determine:

- where rules and ML models agree;
- where they disagree;
- whether high-scoring observations exhibit meaningful behavioral characteristics;
- whether individual cases deserve further inspection.

Case studies are used for qualitative inspection rather than as statistically verified ground truth.

---

## 10.7 Consolidated AI Output

The AI component produces the consolidated result:

```text
ai/outputs/ai_vessel_anomaly_results.parquet
```

The validated consolidated AI table contains:

```text
Rows: 68,532
Columns: 84
Vessels: 17,133
Models/components represented: 4
```

The resulting table provides the main analytical output used by the application layer.

---

# 11. Evaluation Strategy

The project separates quantitative validation from qualitative case-study analysis.

## 11.1 Controlled Labelled Benchmark

A compatible labelled benchmark dataset was not available in the supplied project data.

Therefore, a controlled labelled benchmark was **not claimed as completed**.

This distinction is important because unsupervised anomaly scores cannot automatically be interpreted as verified anomaly labels.

---

## 11.2 Real-World GFW Case Study

A real-world case-study component is used to inspect anomaly results in relation to the available maritime context.

The case study is intended for interpretation and demonstration.

It is not presented as independently verified ground truth for illegal fishing or other legal violations.

---

# 12. Scientific Limitations and Interpretation

Several limitations are explicitly preserved in the project.

### 12.1 Anomaly score is not ground truth

A model-generated anomaly score indicates unusual behavior according to the model.

It does not by itself establish that a vessel committed an illegal or suspicious activity.

### 12.2 No legal classification

The project does not provide legal classification of vessel behavior.

### 12.3 No illegal-fishing ground truth

The available project data do not provide independently verified illegal-fishing labels.

### 12.4 AIS limitations

AIS observations are subject to the limitations of the source data, including coverage, reporting behavior, and aggregation effects.

### 12.5 Dashboard location interpretation

The dashboard uses aggregated AIS-presence cells.

These represent observed vessel presence aggregated spatially.

They are **not**:

- live vessel positions;
- continuous vessel trajectories;
- exact historical vessel paths.

Therefore, the dashboard does not claim live tracking or trajectory reconstruction.

---

# 13. Software and Technical Environment

The project uses multiple technologies across its processing and application layers.

## HPC

- C
- MPI / OpenMPI
- OpenMP
- GCC / `mpicc`

## Data processing

- Python
- Pandas
- Parquet
- geospatial/data-processing utilities

## Machine learning

- Python-based machine-learning tooling
- Isolation Forest
- tabular Autoencoder
- deterministic rule-based analysis

## Cloud

- AWS S3
- AWS EC2
- IAM
- AWS CLI

## Application

- FastAPI
- Streamlit
- systemd

---

# 14. Reproducibility and Data Preservation

The project preserves reproducibility evidence at multiple levels.

## 14.1 Data-processing reproducibility

The Stage 4 reference output was compared against a fresh execution.

The comparison returned:

```text
reference rows: 132,737 | new rows: 132,737
RESULT: IDENTICAL
```

This establishes that the cloud execution reproduced the tested Stage 4 output.

---

## 14.2 Cloud environment

The cloud execution environment used:

```text
AWS Region: ap-south-1
EC2 instance: c7i-flex.large
Operating system: Ubuntu 24.04
vCPUs: 2
```

The EC2 instance was configured with:

- OpenMPI;
- C build tools;
- Python;
- Python virtual environment;
- Git;
- AWS CLI.

---

## 14.3 S3 artifact preservation

Validated project artifacts were stored in an AWS S3 bucket.

The major storage prefixes are:

```text
stage4_input/
stage4_output/
stage5_results/
ai_outputs/
dashboard_data/
benchmarks/
final_evidence/
```

The S3 storage provides a centralized location for validated processing results and cloud reproducibility evidence.

---

# 15. Person C — Cloud/HPC Integration and Application Deployment

The cloud/application component connects the validated HPC and AI outputs to a reproducible cloud execution environment and an interactive application.

The architecture is:

```text
Validated HPC / AI outputs
          |
          v
       AWS S3
          |
     +----+----------------+
     |                     |
     v                     v
   EC2 HPC            Application data
     |                     |
     v                +----+----+
Stage 4              |         |
MPI + OpenMP       FastAPI  Streamlit
                     API      Dashboard
                       \        /
                        \      /
                         v    v
                    Vessel-level
                      analysis
                         +
                 AIS-presence context
```

---

## 15.1 AWS Architecture

AWS S3 stores:

- validated processing outputs;
- AI outputs;
- dashboard data;
- benchmark artifacts;
- final cloud-validation evidence.

The EC2 environment provides the execution environment for:

- hybrid HPC validation;
- FastAPI;
- Streamlit.

IAM permissions allow the EC2 environment to access the required S3 artifacts.

---

## 15.2 Cloud Reproducibility of Stage 4

The validated Stage 4 implementation was executed again on EC2.

The cloud output was compared with the previously validated reference output.

| Metric | Result |
|---|---:|
| Reference rows | 132,737 |
| Cloud rows | 132,737 |
| Comparison | IDENTICAL |

The comparison output was:

```text
reference rows: 132,737 | new rows: 132,737
RESULT: IDENTICAL
```

Therefore, the tested Stage 4 computation was reproduced successfully in the AWS environment.

---

## 15.3 AWS Benchmark

A constrained benchmark was executed on:

```text
EC2: c7i-flex.large
vCPUs: 2
```

Five runs were performed for each OpenMP configuration.

| OpenMP threads/rank | MPI ranks | Total configured threads | Runs | Median runtime |
|---:|---:|---:|---:|---:|
| 1 | 4 | 4 | 5 | 0.0883 s |
| 2 | 4 | 8 | 5 | 0.0767 s |

The measured runtime ratio was approximately:

```text
1.151×
```

All corresponding correctness comparisons returned:

```text
RESULT: IDENTICAL
```

The benchmark is deliberately reported as a **constrained cloud benchmark**.

The EC2 instance provides only 2 vCPUs, while the tested configurations use 4 MPI ranks and up to 8 OpenMP threads. Therefore, the configurations oversubscribe the available CPUs.

The measured runtime ratio should consequently **not** be interpreted as a clean strong-scaling efficiency measurement.

---

# 16. Application Data

The application environment was populated from the validated S3 artifacts.

The loaded application datasets contain:

| Dataset | Value |
|---|---:|
| AI result rows | 68,532 |
| AI vessels | 17,133 |
| AIS presence records | 2,342,734 |
| AIS-presence cells | 1,129,748 |
| AI vessels with presence | 17,133 |
| AI vessels without presence | 0 |
| Presence vessels not in AI | 0 |
| Vessels in more than one region | 3,534 |

The coverage validation therefore confirms that every AI vessel represented in the application dataset has corresponding AIS-presence data.

---

# 17. FastAPI Service

A FastAPI service provides programmatic access to the application data.

The API exposes:

```text
/
 /health
 /coverage
 /vessels
 /vessels/{vessel_id}
 /vessels/{vessel_id}/presence
```

The health endpoint returned:

```json
{
  "status": "healthy",
  "ai_rows": 68532,
  "ai_vessels": 17133,
  "presence_cells": 1129748
}
```

The coverage endpoint exposes application-level consistency metrics.

The FastAPI service is managed using `systemd`, allowing it to run independently of an interactive terminal session.

---

# 18. Streamlit Dashboard

A Streamlit dashboard provides an interactive interface over the validated application data.

The dashboard provides:

- overall AI statistics;
- AIS-presence statistics;
- vessel search;
- vessel selection;
- vessel-level summary information;
- AI anomaly results;
- observed AIS-presence locations;
- application coverage validation.

The dashboard was tested using multiple vessels.

Changing the selected vessel changes the displayed anomaly results and associated AIS-presence locations.

The Streamlit service is managed using `systemd`.

---

# 19. AIS-Presence Visualization

The dashboard displays aggregated AIS-presence cells associated with each vessel.

The visualization provides spatial context for the AI results.

The displayed locations represent:

```text
observed AIS presence
        ↓
spatial aggregation
        ↓
AIS-presence cells
        ↓
dashboard visualization
```

They do **not** represent:

- live vessel tracking;
- continuous vessel trajectories;
- exact historical vessel paths.

The dashboard therefore provides spatial context without making a stronger trajectory-reconstruction claim than the available data support.

---

# 20. Cloud Service Persistence

Both application services are configured as `systemd` services.

The deployment was tested by:

1. starting the services;
2. verifying their active state;
3. explicitly restarting the services;
4. checking the application endpoints again.

The final validation included:

```text
FastAPI /health       -> healthy
FastAPI /coverage     -> verified
Streamlit             -> HTTP 200 OK
```

This demonstrates that the application can be deployed as persistent services rather than requiring manual execution from an interactive shell.

---

# 21. Final Cloud Evidence

Final cloud-validation artifacts are preserved under:

```text
final_evidence/
```

The evidence package contains:

```text
FINAL_RESULTS.txt
SHA256SUMS.txt
application_validation.txt
benchmark_summary.csv
cloud_environment.txt
compare.txt
machine.txt
stage4_cloud_correctness.txt
```

The evidence was uploaded to S3 and downloaded again for independent hash verification.

The evidence package records:

- cloud environment;
- Stage 4 correctness;
- benchmark results;
- application validation;
- service status;
- final project results.

---

# 22. Overall Results

The project produced a complete validated pipeline from data preparation through AI analysis and cloud deployment.

The principal validated outputs are:

| Component | Result |
|---|---|
| Stage 4 output | 132,737 rows |
| Stage 4 cloud reproduction | IDENTICAL |
| Stage 5 SAR–AIS matches | 132,737 rows |
| Unique SAR observations | 11,926 |
| Event links | 119,630 |
| AI result rows | 68,532 |
| AI vessels | 17,133 |
| AIS presence records | 2,342,734 |
| AIS-presence cells | 1,129,748 |
| AI vessels with presence | 17,133 |
| FastAPI | Validated |
| Streamlit | Validated |
| Cloud evidence | Preserved in S3 |

---

# 23. What the Project Demonstrates

The project demonstrates an end-to-end workflow combining:

### High-performance computing

Hybrid MPI + OpenMP processing was used for the SAR–AIS matching workload.

### Data engineering

The project performs auditing, normalization, validation, matching, integration, and event enrichment.

### Artificial intelligence

Multiple anomaly-analysis approaches are combined:

- deterministic rules;
- Isolation Forest;
- tabular Autoencoder;
- modality ablation;
- consistency analysis;
- case-study inspection.

### Cloud computing

AWS S3 and EC2 provide:

- artifact storage;
- reproducible execution;
- application hosting;
- benchmark infrastructure.

### Application engineering

FastAPI provides programmatic access while Streamlit provides an interactive dashboard.

### Reproducibility

The project preserves:

- validated outputs;
- cloud comparison results;
- benchmark logs;
- environment information;
- application validation;
- checksum evidence.

---

# 24. Important Interpretation

The final system should be interpreted as a **research and analytical prototype for maritime anomaly detection**, not as an operational legal-decision system.

An anomaly score means that the observed behavior differs from the patterns learned or defined by the system.

It does not independently establish:

- illegal fishing;
- unlawful activity;
- intentional wrongdoing;
- legal violations;
- exact vessel trajectories.

Similarly, the dashboard's AIS-presence locations provide spatial context but are not live tracking or continuous trajectory reconstruction.

These limitations are part of the project's scientific interpretation rather than defects that are hidden from the user.

---

# 25. Project Status

The project currently contains the implemented and validated components of the pipeline:

```text
[✓] Raw data auditing
[✓] Data normalization
[✓] Independent dataset validation
[✓] Hybrid MPI + OpenMP SAR–AIS matching
[✓] Stage 4 output validation
[✓] Stage 5 result integration
[✓] Event enrichment
[✓] Feature engineering
[✓] Deterministic anomaly baseline
[✓] Isolation Forest
[✓] Tabular Autoencoder
[✓] Modality ablation
[✓] Rule–ML consistency analysis
[✓] Consolidated AI output
[✓] AWS S3 integration
[✓] AWS EC2 deployment
[✓] Cloud Stage 4 correctness validation
[✓] Cloud benchmark
[✓] FastAPI deployment
[✓] Streamlit deployment
[✓] Application coverage validation
[✓] Service persistence validation
[✓] Final cloud evidence preservation
```

The controlled labelled benchmark remains uncompleted because a compatible labelled benchmark dataset was not available in the supplied project data.

The project therefore reports each component according to its actual validated implementation status rather than presenting proposed future work as completed experimentation.

---

# 26. Conclusion

This project establishes a complete pipeline for scalable maritime anomaly analysis:

```text
Raw Maritime Data
        ↓
Data Auditing
        ↓
Normalization
        ↓
Independent Validation
        ↓
Hybrid MPI + OpenMP Processing
        ↓
SAR–AIS Matching
        ↓
Event Enrichment
        ↓
Behavioral Feature Engineering
        ↓
Rule + ML Anomaly Analysis
        ↓
Consolidated AI Results
        ↓
AWS S3 Preservation
        ↓
AWS EC2 Deployment
        ↓
FastAPI + Streamlit
        ↓
Interactive Vessel-Level Analysis
        ↓
AIS-Presence Spatial Context
```

The resulting system combines **HPC processing, multimodal maritime data analysis, machine learning, cloud computing, and application deployment** into a reproducible research workflow.

The key achievement is not a single anomaly score or model, but the construction and validation of the **complete computational pipeline from raw maritime data to reproducible AI analysis and cloud-based application delivery**.
