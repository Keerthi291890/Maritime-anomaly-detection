# Maritime-anomaly-detection
# Scalable Multimodal Maritime Anomaly Detection
## Data Preparation, Hybrid HPC Processing and Dataset Handover

### 1. Project Overview

This project implements a scalable data-processing pipeline for integrating maritime vessel observations from multiple sources using High-Performance Computing (HPC) techniques.

The pipeline combines:

- Automatic Identification System (AIS) vessel-presence data.
- Synthetic Aperture Radar (SAR) vessel detections.
- Fishing activity events.
- Loitering events.
- AIS gap events.
- Encounter events.

The primary computational task is matching SAR detections with AIS observations using spatial and temporal information.

The implementation uses a hybrid parallel programming approach combining:

- **MPI (Message Passing Interface):** distributes regional processing across multiple processes.
- **OpenMP:** parallelizes matching operations within each MPI process.

The final output is a structured, integrated dataset used by the project's multimodal behavioral anomaly-analysis pipeline.

**Project scope:** The repository combines data auditing, normalization, preparation, hybrid HPC-based SAR–AIS matching, result integration, feature engineering, rule-based screening, machine-learning anomaly ranking, modality ablation, and case-study analysis. The data-processing and AI components are documented separately below.

---

### 2. Study Regions

The pipeline processes four maritime regions:

| Region | Description |
|---|---|
| Argentina | Argentina maritime region |
| Ecuador/Galápagos | Ecuador and Galápagos maritime region |
| Ghana | Ghana maritime region |
| Senegal | Senegal maritime region |

The processing is organized by region to enable independent parallel execution and prevent cross-region matching.

### 3. Source Datasets

The project uses six datasets obtained from Global Fishing Watch.

| Dataset | Records |
|---|---:|
| AIS presence | 2,342,734 |
| SAR presence | 11,926 |
| Fishing events | 93,650 |
| Loitering events | 47,565 |
| Gap events | 1,904 |
| Encounter events | 304 |
| **Total** | **2,498,083** |

The original source data are retained separately from the normalized and processed datasets.

### 4. Project Directory Structure

The main project directory is organized as follows:

```text
Maritime-anomaly-detection/
│
├── data/
│   ├── raw/
│   │
│   ├── processed/
│   │
│   ├── processed_v2/
│   │   ├── ais_presence/
│   │   ├── sar_presence/
│   │   ├── fishing_events/
│   │   ├── loitering_events/
│   │   ├── gap_events/
│   │   └── encounter_events/
│   │
│   ├── stage4_input/
│   │   ├── ais_presence/
│   │   ├── sar_presence/
│   │   └── vessel_dictionary.csv
│   │
│   ├── stage4_output/
│   │
│   ├── stage5_results/
│   │   ├── sar_ais_matches.parquet
│   │   ├── match_event_links.parquet
│   │   └── event_enrichment_summary.csv
│   │
│   └── stage4_validation_report.txt
│
├── src/
│   ├── stage2_normalization.py
│   ├── stage4_prepare_inputs.py
│   ├── stage4_hybrid_match.c
│   ├── stage4_validate_matches.py
│   └── stage5_integrate_results.py
│
└── README.md
```

Additional audit and validation scripts may also be present in the `src` directory.

The original raw and processed datasets are preserved and should not be overwritten.

---

### 5. Processing Pipeline

The project consists of five main stages.

#### Stage 1: Raw Data Auditing

The original datasets were inspected to establish:

- Record counts.
- Dataset schemas.
- Unique vessel identifiers.
- Geographic coverage.
- Missing values.
- Data consistency across regions.

The audit covered 2,498,083 records.

#### Stage 2: Data Normalization

Source JSON data were converted into structured Parquet datasets.

Processing included:

- Extraction of relevant vessel attributes.
- Coordinate and date normalization.
- Extraction of event locations.
- Handling of nested JSON attributes.
- Region-based and monthly partitioning.
- Preservation of source-file metadata.

The normalized datasets are stored in:

`data/processed_v2/`

#### Stage 3: Independent Dataset Validation

The normalized datasets were independently validated.

| Validation item | Result |
|---|---:|
| Regions | 4 |
| Datasets | 6 |
| Parquet files | 314 |
| Expected records | 2,498,083 |
| Readable records | 2,498,083 |
| Read errors | 0 |

All expected records were successfully recovered from the normalized Parquet datasets.

The validation also checked schemas, required fields, vessel identifiers, and coordinate validity.

**Result: All Stage 3 validation checks passed.**

#### Stage 4: Hybrid MPI + OpenMP SAR–AIS Matching

This stage performs the main computational operation of the project.

**Input preparation**

AIS and SAR records were converted into compact binary records for efficient processing.

Each binary record occupies 36 bytes and contains:

| Field | Data type |
|---|---|
| Record ID | uint64 |
| Day | int32 |
| Vessel code | int64 |
| Latitude | float64 |
| Longitude | float64 |

The prepared files are stored in:

`data/stage4_input/`

Metadata are maintained separately in Parquet files, allowing the C program to operate on compact binary records and Python to perform subsequent metadata integration.

**Parallel processing architecture**

The implementation uses four MPI processes and two OpenMP threads per process in the completed execution.

| MPI rank | Assigned region |
|---|---|
| Rank 0 | Argentina |
| Rank 1 | Ecuador/Galápagos |
| Rank 2 | Ghana |
| Rank 3 | Senegal |

Each MPI process independently processes its assigned region.

OpenMP parallelizes SAR record processing within each MPI process.

**Matching methodology**

Two matching methods are implemented.

1. Same-vessel-ID matching:
   - Searches for AIS records with the same internal vessel identifier.
   - Requires the same region and calendar date.
   - Selects the nearest AIS observation.
   - Does not impose a distance cutoff on this identifier-based matching path.

2. Spatial-temporal matching:
   - Used when the SAR vessel identifier is missing.
   - Searches AIS observations from the same region and date.
   - Calculates geographic distance using the Haversine formula.
   - Retains all candidates within 25 km.
   - Allows multiple AIS candidates for a single SAR detection.

When no candidate is available, the SAR detection is retained as unmatched.

The 25 km threshold is a provisional candidate-search threshold, not a general vessel-position accuracy threshold.

**Important interpretation:** A same-vessel-ID association is not proof of positional identity. A spatial-temporal association is a candidate vessel association, not confirmed vessel identity.

**Execution configuration**

The completed implementation was compiled using GCC and Open MPI in WSL2 Ubuntu.

Compilation:

```bash
mpicc -O3 -fopenmp \
src/stage4_hybrid_match.c \
-lm -o src/stage4_hybrid_match
```

Execution:

```bash
OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE \
mpirun --oversubscribe -np 4 \
./src/stage4_hybrid_match \
./data/stage4_input \
./data/stage4_output
```

The output directory must exist before execution.

**Completed Stage 4 results**

| Region | AIS records | SAR records | Output rows |
|---|---:|---:|---:|
| Argentina | 1,101,669 | 4,089 | 32,529 |
| Ecuador/Galápagos | 465,977 | 804 | 8,772 |
| Ghana | 323,192 | 2,336 | 28,807 |
| Senegal | 451,896 | 4,697 | 62,629 |
| **Total** | **2,342,734** | **11,926** | **132,737** |

The matching computation completed successfully with four MPI ranks and two OpenMP threads per rank.

**Independent Stage 4 validation**

The matching results were checked against the source metadata and independently recalculated geographic distances.

Validation covered:

- SAR record references.
- AIS record references.
- Duplicate SAR–AIS pairs.
- Same-region and same-date constraints.
- Nearest-candidate selection for identifier-based matches.
- All qualifying candidates within 25 km for missing-ID matches.
- Haversine distance calculations.
- Correct unmatched-record handling.

All Stage 4 validation checks passed.

#### Stage 5: Result Integration and Event Enrichment

Stage 5 combines the HPC matching output with SAR and AIS metadata.

The matching results are enriched with:

- SAR vessel identifiers.
- AIS vessel identifiers.
- Coordinates.
- Dates.
- Regions.
- H3 spatial cells.
- Pull identifiers.
- Source-file information.

The consolidated matching dataset contains 132,737 rows.

**Event enrichment**

The four contextual event datasets are associated separately with the AIS candidate vessel.

The association uses the internal Global Fishing Watch vessel identifier, extracted from the event's `vessel.id`.

For encounter events, both primary and secondary participant identifiers are considered.

The SAR observation date must fall within the event's start and end dates, inclusive.

Event records are kept in a separate association table to prevent event enrichment from multiplying the consolidated matching rows.

Events provide contextual information only. They do not determine whether a SAR–AIS match exists.

---

### 6. Final Output Datasets

All final outputs are stored in:

`data/stage5_results/`

#### 6.1 sar_ais_matches.parquet

This is the primary integrated dataset.

**Records:** 132,737

**Columns:**

| Column | Description |
|---|---|
| sar_record_id | SAR record identifier |
| ais_record_id | AIS record identifier; zero is used as the unmatched sentinel |
| distance_km | Distance between SAR and AIS coordinates |
| match_method | Matching method |
| match_status | Matched or unmatched status |
| sar_date | SAR observation date |
| sar_vessel_id | SAR internal vessel identifier |
| sar_lat | SAR latitude |
| sar_lon | SAR longitude |
| sar_region | SAR region |
| sar_h3_cell | SAR H3 spatial cell |
| sar_pull_id | SAR data pull identifier |
| sar_source_file | SAR source file |
| ais_date | AIS observation date |
| ais_vessel_id | AIS internal vessel identifier |
| ais_lat | AIS latitude |
| ais_lon | AIS longitude |
| ais_region | AIS region |
| ais_h3_cell | AIS H3 spatial cell |
| ais_pull_id | AIS data pull identifier |
| ais_source_file | AIS source file |

**Matching method values:**

- `same_vessel_id`
- `spatiotemporal`

**Matching status values:**

- `matched`
- `unmatched`

For unmatched records, the AIS record ID uses zero as a sentinel. The corresponding AIS fields must not be interpreted as an actual matched AIS observation.

#### 6.2 match_event_links.parquet

This dataset stores associations between matched SAR–AIS pairs and contextual maritime events.

**Records:** 119,630

| Column | Description |
|---|---|
| sar_record_id | SAR record identifier |
| ais_record_id | Associated AIS record identifier |
| sar_region | SAR region |
| sar_date | SAR observation date |
| ais_vessel_id | Internal AIS vessel identifier |
| event_dataset | Source event dataset |
| event_id | Event record identifier |
| event_type | Event category |
| participant_role | Primary or secondary participant |
| participant_ssvid | Participant SSVID/MMSI |
| event_start | Event start timestamp |
| event_end | Event end timestamp |
| event_lat | Event latitude |
| event_lon | Event longitude |
| event_source_file | Event source file |

This table should be joined to the primary dataset using the SAR and AIS record identifiers.

An event association represents contextual overlap, not a confirmed anomaly.

#### 6.3 event_enrichment_summary.csv

This file provides aggregated event association counts.

| Event dataset | Event links | Unique SAR records | Unique AIS records | Unique events |
|---|---:|---:|---:|---:|
| Fishing | 97,308 | 3,933 | 15,067 | 7,561 |
| Loitering | 21,799 | 2,638 | 6,595 | 3,173 |
| Gap | 139 | 61 | 94 | 34 |
| Encounter | 384 | 22 | 56 | 16 |
| **Total** | **119,630** | — | — | — |

Unique counts are calculated separately for each event category and should not be summed to infer globally unique vessels or detections.

---

### 7. Final Independent Validation

The integrated datasets underwent a separate validation after Stage 5 completed.

| Validation check | Result |
|---|---|
| Matching row count | PASS |
| Unique SAR record count | PASS |
| Matched record count | PASS |
| Unmatched record count | PASS |
| Event link count | PASS |
| Matched AIS metadata completeness | PASS |
| No cross-region matches | PASS |
| No duplicate SAR–AIS pairs | PASS |
| Event links reference valid matched pairs | PASS |
| Event dates within event intervals | PASS |
| All four event datasets represented | PASS |

**Final validation: 11 out of 11 checks passed.**

Final counts:

| Metric | Result |
|---|---:|
| Consolidated matching rows | 132,737 |
| Unique SAR records | 11,926 |
| Matched rows | 132,015 |
| Unmatched records | 722 |
| Event links | 119,630 |
| Unique event-linked SAR–AIS pairs | 45,996 |

All unmatched records were retained in the primary integrated dataset.

The independent validation found no invalid event references or event date interval violations.

---

### 8. Known Limitations and Interpretation

The following points should be considered when using the datasets.

1. **Vessel identity:** Same-vessel-ID matching is an identifier-based association and does not independently prove that the two observations represent the same physical vessel position.

2. **Spatial matching:** Missing-ID spatial matches are candidate associations within a provisional 25 km threshold. Multiple candidates may exist for one SAR detection.

3. **Unmatched records:** Unmatched SAR records are retained. Their AIS record ID uses zero as a sentinel and must not be interpreted as an actual AIS record.

4. **SAR identifiers:** Some SAR records contain blank vessel identifiers. These records were not discarded and were processed through the spatial-temporal matching method.

5. **Event associations:** Fishing, loitering, gap, and encounter events provide contextual information. They are not ground-truth anomaly or illegal-fishing labels.

6. **Encounter records:** Encounter event records and participant roles are retained as supplied by the source. Reciprocal records should not automatically be counted as unique physical encounters.

7. **Temporal matching:** Matching uses the same calendar date within each region. Event enrichment uses inclusive UTC calendar-date intervals.

8. **Data coverage:** Results reflect the available source datasets and their temporal and geographic coverage. They should not be interpreted as exhaustive observations of maritime activity.

9. **Anomaly interpretation:** The presence of an event or a SAR–AIS association does not establish illegal fishing or any other unlawful activity.

---

### 9. Handover Between Data Processing and AI Components

The final integrated datasets provide the data-processing outputs used by the AI component.

Recommended starting points:

- Use `sar_ais_matches.parquet` as the primary integrated observation table.
- Use `match_status` to distinguish matched and unmatched records.
- Use `match_method` to distinguish identifier-based and spatial-temporal associations.
- Use `distance_km` as a matching-distance attribute, with care when interpreting identifier-based matches.
- Join `match_event_links.parquet` when contextual event information is needed.
- Use `event_enrichment_summary.csv` for event-level descriptive summaries.

The AI feature-engineering stage uses the available AIS vessel-presence and GFW-derived event/SAR context tables. It does not reinterpret unmatched observations or event associations as ground-truth anomaly labels.

No verified illegal-fishing labels are supplied by the data-processing pipeline.

---

### 10. Person B: Feature Engineering and AI-Based Behavioral Anomaly Analysis

Person B implemented the AI analysis component using the vessel-level data and contextual event information prepared by Person A.

#### 10.1 Feature engineering

The feature-engineering pipeline creates a vessel-level feature table from AIS vessel-presence, AIS gap, loitering, fishing, encounter, and SAR-related information.

The resulting table contains 17,133 vessels and 68 columns, including identifiers and metadata. The model feature groups are:

| Modality model | Feature groups | Number of model features |
|---|---|---:|
| A | AIS vessel-presence features | 12 |
| B | AIS vessel-presence + gap features | 26 |
| C | AIS vessel-presence + gaps + SAR features | 33 |
| D | AIS vessel-presence + gaps + SAR + interaction/context features | 61 |

The source AIS data represent vessel presence on a vessel-day-cell basis. They do not provide continuous vessel trajectories for this implementation. Therefore, Model A is described as AIS vessel-presence features rather than continuous trajectory analysis.

The GFW event fields are algorithmic estimates and contextual inputs. They are not treated as verified anomaly labels. Future-leaking transmission-date fields are excluded, and unmatched SAR sentinel values are masked rather than treated as real measurements.

#### 10.2 Tier 1 — deterministic rule baseline

Four deterministic screening rules are implemented:

- Prolonged GFW gap: a gap event exists and the maximum gap duration is at least 72 hours.
- Extended loitering: a loitering event exists and the maximum loitering duration is at least 72 hours.
- Gap and loitering co-presence: both indicators occur within the study window. This is annual co-occurrence, not proof that they occurred simultaneously.
- SAR during event: SAR-related evidence is recorded during a gap or loitering event according to the available event associations.

The 72-hour threshold is a provisional operational threshold, not a scientifically validated decision boundary. Rule outputs are screening categories (`no_rule_triggered`, `single_indicator`, and `multiple_indicators`), not probabilities or legal classifications.

#### 10.3 Tier 2 — Isolation Forest

Four separate Isolation Forest models are trained using the A, B, C, and D feature groups.

| Configuration | Value |
|---|---|
| Estimators | 300 |
| Contamination | `auto` |
| Random state | 42 |
| Parallel jobs | -1 |

The anomaly score is derived from the negative Isolation Forest score, so higher values indicate more unusual observations relative to the fitted model. Scores from different modality models are not calibrated to a common scale; comparisons use ranks and appropriate overlap analyses rather than treating raw scores as directly comparable.

The number of flagged vessels differs by modality because the model's automatic threshold is data-dependent. These flags are model outputs, not ground-truth classifications.

#### 10.4 Tier 3 — tabular Autoencoder

The proposal initially specified a small GRU sequence model. The implemented Tier 3 was changed, with team agreement, to a tabular Autoencoder because the available feature representation is vessel-level tabular data rather than a continuous time-ordered trajectory sequence.

The Autoencoder is implemented using an `MLPRegressor` trained to reconstruct its input features. The architecture uses hidden layers `(32, 8, 32)`, with standardization, median imputation, and clipping. Five-fold out-of-fold scoring is used so each vessel is scored by a model that did not train on that vessel.

The reconstruction mean squared error is used as the anomaly score. A higher reconstruction error indicates poorer reconstruction relative to the training-fold distribution; it is not an anomaly probability. The top 5% is used as a descriptive review shortlist, not as a validated classification threshold.

**The implemented Tier 3 is a tabular Autoencoder, not a GRU.**

#### 10.5 A–D modality ablation

The four feature groups are evaluated separately to examine how adding information changes anomaly rankings:

| Model | Inputs | Analysis question |
|---|---|---|
| A | AIS vessel-presence | What ranking is produced from AIS presence features alone? |
| B | AIS vessel-presence + gaps | How do gap indicators change the ranking? |
| C | AIS vessel-presence + gaps + SAR | How does SAR-related context change the ranking? |
| D | AIS vessel-presence + gaps + SAR + interactions/context | How do additional behavioral and contextual features change the ranking? |

The ablation compares rank correlations and top-5% candidate overlap. For Isolation Forest, the A–D Spearman rank correlation is 0.704947 and the top-5% overlap is 26 of 857 candidates. For the Autoencoder, the A–D Spearman rank correlation is 0.375561 and the top-5% overlap is 144 of 857 candidates.

These results show that the feature groups change candidate ordering. They do not establish that Model D is more accurate or superior, because the GFW case-study data do not contain verified anomaly labels.

#### 10.6 Rule–ML consistency and case-study inspection

Rule–ML consistency is examined by comparing Tier 1 screening categories with the model-specific Isolation Forest and Autoencoder flags.

For Model D, 380 of 406 vessels in the Tier 1 `multiple_indicators` group are also flagged by Isolation Forest (93.60%). For the Autoencoder, 260 of 406 are flagged (64.04%). This is consistency analysis, not independent validation: the rules and models use overlapping engineered features.

A Model D case-study file contains 20 illustrative candidates: the top 10 Isolation Forest results and top 10 Autoencoder results. The records include ranks, scores, Tier 1 screening evidence, and selected gap, loitering, SAR, fishing, and encounter context. These examples are for qualitative inspection and are not a representative sample or confirmed illegal-activity cases.

#### 10.7 Consolidated AI output

The AI outputs are consolidated into:

`ai/outputs/ai_vessel_anomaly_results.parquet`

The consolidated table contains 68,532 vessel-model rows: 17,133 vessels for each of the four models (A, B, C, and D). It combines the feature table, Tier 1 results, Tier 2 Isolation Forest results, and Tier 3 Autoencoder results.

Additional analysis artifacts include:

- `ai/outputs/ablation_modality_comparison.csv`
- `ai/outputs/ablation_algorithm_agreement.csv`
- `ai/outputs/ablation_feature_counts.csv`
- `ai/outputs/rule_ml_consistency.csv`
- `ai/outputs/model_d_case_studies.csv`
- `ai/outputs/plots/`

The AI test suite completed with 22 passing tests in the reported run.

---

### 11. Evaluation Strategy and Benchmark Status

The proposal defines two separate evaluation tracks. They must not be combined.

#### 11.1 Controlled labelled benchmark

The planned controlled benchmark requires a compatible labelled anomaly dataset, such as the DTU Danish AIS anomaly dataset or Sandia HawaiiCoast, and metrics including Precision, Recall, F1, PR-AUC, and Precision@K.

A compatible labelled benchmark dataset was not present in the supplied project data used for this implementation. Therefore, the controlled labelled benchmark was not completed and these classification metrics are not reported. GFW-derived rules or model predictions are not substituted for ground-truth labels.

#### 11.2 Real-world GFW case study

The implemented AI analysis uses the available GFW AIS vessel-presence, SAR, and event/context data as an unlabelled case study. Its evaluation consists of anomaly ranking, A–D ranking/overlap comparisons, rule–ML consistency analysis, and qualitative inspection of selected Model D candidates.

No accuracy claim is made on the GFW case-study data.

---

### 12. Scientific Limitations and Interpretation

The following limitations apply to the AI outputs as well as the data-processing outputs:

1. **No ground truth:** GFW gap, loitering, fishing, encounter, and SAR-derived event information are not verified illegal-fishing or anomaly labels.
2. **No legal determination:** Outputs are behavioral anomaly rankings and investigation candidates for review, not determinations of illegal activity.
3. **AIS representation:** The available AIS input is vessel-presence data aggregated by vessel, day, and spatial cell. Continuous trajectories, route deviation, and trajectory-derived speed are not implemented.
4. **Event timing:** Gap and loitering co-presence is measured over the study window and does not establish simultaneity.
5. **SAR association:** Same-ID associations are derived from the available GFW correlation and are not independent confirmation. Spatial candidates within 25 km are candidate associations and may be affected by local vessel density.
6. **Feature interpretation:** Loitering and fishing patterns can be normal for some vessel types and gear. Contextual features should not be interpreted in isolation.
7. **Model scores:** Isolation Forest and Autoencoder scores are model-specific anomaly-ranking values, not probabilities. Raw scores across models are not directly comparable.
8. **Ablation interpretation:** Changes in rankings and top-candidate overlap describe sensitivity to feature groups; they do not prove predictive improvement without labelled evaluation.
9. **Rule–ML consistency:** Agreement is not independent validation because the rules and models use overlapping engineered information.
10. **Case studies:** The 20 extracted Model D candidates are illustrative examples, not a representative sample or confirmed cases.

Approved interpretation is **behavioral anomaly**, **investigation candidate**, or **flagged for review**. The project does not claim to detect or confirm illegal fishing or IUU activity.

---

### 13. Software and Technical Environment

The completed pipeline was developed and executed using:

| Component | Environment |
|---|---|
| Operating system | Windows 11 with WSL2 Ubuntu |
| Python | Python virtual environment |
| pandas | 2.3.3 |
| PyArrow | 25.0.1 |
| NumPy | 2.5.3 |
| C compiler | GCC 13.3.0 |
| MPI implementation | Open MPI 4.1.6 |
| Parallel programming | MPI + OpenMP |
| Storage format | Apache Parquet and binary records |

The project uses Python for data processing and integration, and C with MPI and OpenMP for the parallel matching computation.

---

### 14. Reproducibility and Data Preservation

The completed outputs are the validated handover artifacts.

For reproducibility:

- Preserve the original source datasets.
- Preserve the normalized `processed_v2` datasets.
- Preserve the Stage 4 binary inputs and metadata.
- Preserve the Stage 4 matching outputs and validation report.
- Preserve the Stage 5 integrated Parquet datasets and event summary.
- Do not overwrite validated outputs without first retaining a backup.

The matching executable can be rebuilt using the compilation command documented in Stage 4. Full pipeline regeneration requires the original source datasets and the corresponding processing scripts.

---

### 12. Final Project Status

| Project stage | Status |
|---|---|
| Raw data auditing | Completed |
| Data normalization | Completed |
| Independent Parquet validation | Passed |
| Stage 4 input preparation | Completed |
| Hybrid MPI + OpenMP implementation | Completed |
| SAR–AIS matching execution | Completed |
| Stage 4 independent validation | Passed |
| Stage 5 result integration | Completed |
| Event enrichment | Completed |
| Stage 5 independent validation | Passed |
| Final dataset handover | Ready |

**Final outcome**

A validated multimodal maritime dataset has been prepared by integrating AIS vessel observations, SAR detections, and contextual maritime events across four study regions.

The core SAR–AIS matching operation was executed using a hybrid MPI + OpenMP implementation. The resulting datasets passed all independent validation checks and are ready for downstream behavioral anomaly-detection research.

**End of README.**

### 15. Person C: Cloud/HPC Integration and Application Deployment

Person C implemented the cloud integration and application layer for the validated HPC and AI outputs.

#### 15.1 AWS architecture

The cloud deployment uses AWS S3 for reproducible artifact storage and an EC2 instance for executing and exposing the application components.

The deployment architecture is:

```text
Validated HPC / AI outputs
          |
          v
     AWS S3 bucket
          |
    +-----+----------------+
    |                      |
    v                      v
 EC2 HPC environment    Application data
    |                      |
    |                +-----+------+
    |                |            |
    v                v            v
Stage 4         FastAPI       Streamlit
MPI + OpenMP       API         dashboard
    |                |            |
    +----------------+------------+
                     |
                     v
             Vessel-level results
             + AIS-presence cells
             + validation coverage






























The S3 bucket stores the validated processing outputs, AI outputs, dashboard data, benchmark artifacts, and final cloud-validation evidence.

The EC2 environment was configured with OpenMPI, the required C build tools, Python, and the application virtual environment.
#### 15.2 Cloud reproducibility of Stage 4
The validated Stage 4 output was executed again in the EC2 environment using the hybrid MPI + OpenMP implementation.

The cloud result was independently compared against the reference output.
Validation	Result
Reference rows	132,737
Cloud rows	132,737
Comparison	IDENTICAL


The comparison produced:
reference rows: 132,737 | new rows: 132,737
RESULT: IDENTICAL

This establishes cloud reproducibility of the Stage 4 output for the tested dataset and configuration.
#### 15.3 AWS benchmark
A constrained cloud benchmark was executed on an AWS c7i-flex.large EC2 instance with 2 vCPUs.

Five runs were performed for each OpenMP configuration.
OpenMP threads/rank	MPI ranks	Total configured threads	Runs	Median runtime
1	4	4	5	0.0883 s
2	4	8	5	0.0767 s


The measured runtime ratio between the two configurations was approximately 1.151x.

Because the EC2 instance provides only 2 vCPUs while the tested configurations use 4 MPI ranks and up to 8 OpenMP threads, the benchmark oversubscribes the available CPUs. Therefore, the measured ratio is reported as a constrained cloud benchmark and reproducibility result rather than as a clean strong-scaling efficiency measurement.

All 10 corresponding correctness comparisons returned:
RESULT: IDENTICAL

#### 15.4 Application data on EC2
The application environment was populated from the validated S3 artifacts.

The loaded datasets contain:
Dataset	Result
AI result rows	68,532
AI vessels	17,133
AIS presence records	2,342,734
AIS-presence cells	1,129,748
AIS vessels with presence	17,133
AI vessels without presence	0
Presence vessels not in AI	0
Vessels in more than one region	3,534


The coverage validation therefore confirms that every AI vessel in the application dataset has corresponding AIS-presence data.
#### 15.5 FastAPI service
A FastAPI service was deployed on the EC2 instance.

The service exposes:
- /
- /health
- /coverage
- /vessels
- /vessels/{vessel_id}
- /vessels/{vessel_id}/presence
The health endpoint returned:
{
  "status": "healthy",
  "ai_rows": 68532,
  "ai_vessels": 17133,
  "presence_cells": 1129748
}

The coverage endpoint exposes the application-level data consistency metrics.

The FastAPI service is managed as a systemd service and was verified after service restart.
#### 15.6 Streamlit dashboard
A Streamlit dashboard was deployed alongside the FastAPI service.

The dashboard provides:
- overall AI and AIS-presence statistics;
- vessel-level summary information;
- vessel selection;
- AI anomaly results for the selected vessel;
- observed AIS-presence locations;
- application data-coverage validation.
The dashboard was tested using multiple vessels. Vessel selection changed the displayed anomaly results and associated AIS-presence locations as expected.

The dashboard service is managed as a systemd service and was verified after restart.
#### 15.7 Interpretation of AIS-presence visualization
The dashboard visualizes aggregated AIS-presence cells associated with each vessel.

These locations represent observed AIS presence aggregated into spatial cells. They are not live vessel positions and do not constitute continuous vessel trajectories.

Accordingly, the dashboard does not claim:
- live vessel tracking;
- continuous trajectory reconstruction;
- exact historical vessel paths;
- illegal-fishing ground truth;
- legal classification.
The visualization is intended to provide spatial context for the AI anomaly results while preserving the limitations of the available AIS data.
#### 15.8 Cloud service persistence
The FastAPI and Streamlit services were configured as systemd services with automatic restart behavior.

Both services were verified as active after deployment and after an explicit service restart.

The application endpoints were then checked locally on EC2:
FastAPI /health  -> healthy
FastAPI /coverage -> verified
Streamlit         -> HTTP 200 OK

This provides a reproducible application deployment rather than requiring the services to be manually launched in an interactive shell.
#### 15.9 Final cloud evidence
Final cloud-validation artifacts are preserved under the S3 prefix:
final_evidence/

The evidence includes:
- FINAL_RESULTS.txt
- SHA256SUMS.txt
- application_validation.txt
- benchmark_summary.csv
- cloud_environment.txt
- compare.txt
- machine.txt
- stage4_cloud_correctness.txt
The evidence files were uploaded to S3 and independently downloaded again for hash verification.
### 15. Overall Project Status

The repository documents the implemented data/HPC and AI components. Person A's data pipeline includes raw-data auditing, normalization, validation, hybrid MPI + OpenMP SAR–AIS matching, result integration, and event enrichment. Person B's AI component includes feature engineering, Tier 1 rules, Tier 2 Isolation Forest, Tier 3 tabular Autoencoder, A–D modality ablation, rule–ML consistency, case-study extraction, consolidated outputs, and visualizations.

The controlled labelled benchmark remains uncompleted because a compatible labelled benchmark dataset was not available in the supplied project data. The proposal's PySpark/EMR scalability study and Person C's cloud/application deployment should be reported according to their separately verified implementation status; this README does not claim those components are complete merely because they appear in the proposal.

