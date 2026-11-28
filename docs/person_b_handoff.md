# Person B — AI Implementation Handoff

## 1. Ownership

Owner: Person B — AI / Research

This directory contains the feature engineering, anomaly screening models, modality ablation and GFW case-study evaluation.

Person A owns data ingestion, normalization and AIS-SAR matching.
Person C owns application, cloud integration, API and dashboard.

Person B does not modify Person A's ingestion or matching implementation or Person C's application implementation.

## 2. Completed AI components

| Component | File | Status |
|---|---|---|
| Feature engineering | ai/features/build_features.py | Complete |
| Feature registry | ai/features/feature_registry.py | Complete |
| Tier 1 deterministic rules | ai/tier1_rules.py | Complete |
| Tier 2 Isolation Forest | ai/tier2_isolation_forest.py | Complete |
| Tier 3 Autoencoder | ai/tier3_autoencoder.py | Complete |
| A-D ablation analysis | ai/ablation_analysis.py | Complete |
| AI output consolidation | ai/consolidate_ai_results.py | Complete |

Tier 3 uses a tabular Autoencoder. It is the team-approved replacement for the GRU in the original proposal. Do not describe the implementation as a GRU.

## 3. Main integration artifact

File:

ai/outputs/ai_vessel_anomaly_results.parquet

Validated dimensions:
- 68,532 rows
- 84 columns
- 17,133 vessels per modality configuration
- Four configurations: A, B, C and D
- One row per vessel and modality configuration

The consolidated file combines:
- Engineered vessel features.
- Tier 1 screening rules and evidence.
- Tier 2 Isolation Forest scores, flags and ranks.
- Tier 3 Autoencoder reconstruction errors, labels and ranks.

Join key:
- vessel_id identifies a vessel.
- model identifies the modality configuration.

The dashboard or API should filter by both vessel_id and model when retrieving a particular model result.

## 4. Modality configurations

| Model | Input features |
|---|---|
| A | AIS vessel-presence features |
| B | A + AIS date gaps and GFW gap events |
| C | B + SAR features |
| D | C + loitering, fishing, encounter, region context and interaction features |

The AIS source consists of vessel-presence records, not continuous trajectory messages. Do not describe Model A as a continuous trajectory model.

## 5. Important output fields

| Field | Meaning |
|---|---|
| vessel_id | Vessel identifier |
| model | A, B, C or D |
| tier1_screening_level | no_rule_triggered, single_indicator or multiple_indicators |
| tier1_rule_count | Number of triggered deterministic rules |
| tier1_evidence | Rule evidence |
| iforest_anomaly_score | Isolation Forest anomaly score |
| iforest_flag | Isolation Forest screening flag |
| iforest_label | Isolation Forest screening label |
| iforest_rank | Isolation Forest rank within the modality model |
| autoencoder_reconstruction_error | Autoencoder reconstruction-error score |
| autoencoder_rank | Autoencoder rank within the modality model |
| autoencoder_label | Autoencoder top-5% label |
| autoencoder_flag | Autoencoder screening flag |

The consolidated file also retains the engineered feature columns.

Higher Isolation Forest anomaly scores and higher Autoencoder reconstruction errors indicate more unusual observations within their respective model outputs.

These scores are not probabilities and must not be compared directly across algorithms or modality configurations.

## 6. Reproduction commands

Run commands from the repository root after activating the project's Python virtual environment.

Build features:

python -m ai.features.build_features

Run Tier 1:

python -m ai.tier1_rules

Run Tier 2:

python -m ai.tier2_isolation_forest

Run Tier 3:

python -m ai.tier3_autoencoder

Run A-D ablation:

python -m ai.ablation_analysis

Consolidate outputs:

python -m ai.consolidate_ai_results

Run AI tests:

python -m pytest ai/tests -q

The completed outputs are already generated. Person C can consume the consolidated Parquet file without rerunning model training.

## 7. Evaluation artifacts

Evaluation matrix:

docs/person_b_evaluation_matrix.md

A-D results:

- ai/outputs/ablation_modality_comparison.csv
- ai/outputs/ablation_algorithm_agreement.csv
- ai/outputs/ablation_feature_counts.csv

Other model outputs:

- ai/outputs/tier1_rule_results.parquet
- ai/outputs/tier2_isolation_forest_results.parquet
- ai/outputs/tier2_isolation_forest_summary.json
- ai/outputs/tier3_autoencoder_results.parquet
- ai/outputs/tier3_autoencoder_summary.json

## 8. Evaluation limitations

The supplied GFW dataset does not contain verified anomaly ground-truth labels.

Consequently:
- Do not report supervised accuracy, precision, recall, F1 or PR-AUC for GFW.
- Do not treat Tier 1 rules as ground-truth labels.
- Do not treat model predictions as ground truth.
- Report anomaly rankings, screening counts, modality comparisons and evidence inspection.
- Labelled benchmark evaluation remains pending until a suitable labelled dataset is obtained.

## 9. Interpretation and terminology

The AI system produces behavioural anomaly rankings and investigation candidates.

Use:
- Behavioural anomaly.
- Investigation candidate.
- Flagged for review.

Do not claim:
- Illegal vessel.
- Illegal fishing detected.
- Confirmed IUU activity.

GFW event records are algorithmic estimates, not verified ground truth. AIS gaps and unmatched SAR detections do not establish illegal activity.

## 10. Person C integration instructions

1. Read ai_vessel_anomaly_results.parquet.
2. Select the required modality using the model column.
3. Retrieve vessel-specific results using vessel_id.
4. Display Tier 1 rules and evidence in the evidence panel.
5. Display Tier 2 and Tier 3 scores and ranks as separate model outputs.
6. Preserve the distinction between anomaly screening and legal determination.

Do not interpret anomaly scores as probabilities.
Do not merge scores from different models into a single confidence score without a separately validated method.

## 11. Handoff status

Person B AI implementation:
- Feature engineering: complete.
- Tier 1 rules: complete.
- Tier 2 Isolation Forest: complete.
- Tier 3 Autoencoder: complete.
- A-D descriptive ablation: complete.
- Consolidated AI output: generated and structurally validated.
- GFW case-study evaluation: descriptive results documented.
- Labelled benchmark evaluation: pending availability of verified labels.

The consolidated Parquet file is the primary integration artifact for Person C.

## 12. Rule–ML consistency analysis

Script:
`ai/rule_ml_consistency.py`

Output:
`ai/outputs/rule_ml_consistency.csv`

This analysis compares Tier 1 screening levels with Isolation Forest and Autoencoder flags for each modality.

For Model D:
- Isolation Forest flagged 380 of 406 vessels with multiple Tier 1 indicators (93.60%).
- Autoencoder flagged 260 of 406 vessels with multiple Tier 1 indicators (64.04%).
- Isolation Forest flagged 381 of 16,047 vessels with no Tier 1 rule triggered (2.37%).
- Autoencoder flagged 344 of 16,047 vessels with no Tier 1 rule triggered (2.14%).

These results indicate consistency between rule-based screening and unsupervised models. They are not independent validation because the methods use overlapping engineered features.

## 13. Model D case-study extraction

Script:
`ai/extract_case_studies.py`

Output:
`ai/outputs/model_d_case_studies.csv`

The output contains:
- Top 10 Model D Isolation Forest candidates.
- Top 10 Model D Autoencoder candidates.
- Anomaly ranks and scores.
- Tier 1 screening levels and evidence.
- Relevant GFW gap, loitering and SAR evidence fields.

The Isolation Forest top 10 all had multiple Tier 1 indicators. The Autoencoder top 10 contained seven multiple-indicator candidates, two single-indicator candidates and one candidate with no Tier 1 rule triggered.

These are illustrative investigation candidates, not confirmed anomalies or illegal fishing cases.

## 14. Final Person B deliverable status

| Deliverable | Status |
|---|---|
| Feature engineering | Complete |
| Tier 1 deterministic rules | Complete |
| Tier 2 Isolation Forest | Complete |
| Tier 3 Autoencoder | Complete |
| A-D modality ablation | Complete |
| AI output consolidation | Complete |
| Rule–ML consistency analysis | Complete |
| Model D case-study extraction | Complete |
| GFW descriptive evaluation | Complete |
| Labelled controlled benchmark | Not performed; compatible labelled data unavailable |

The consolidated Parquet file remains the primary Person C integration artifact.

