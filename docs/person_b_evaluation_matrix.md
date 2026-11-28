# Person B — AI Evaluation Matrix

## 1. Evaluation scope

The AI pipeline was evaluated using GFW vessel data. The available GFW data does not contain verified anomaly ground-truth labels.

Therefore, this evaluation reports:
- Deterministic rule screening counts.
- Unsupervised anomaly scores and rankings.
- Top-5% anomaly candidate overlap.
- A-D modality ranking changes.
- Agreement between Isolation Forest and Autoencoder.

It does not report supervised classification accuracy, precision, recall, F1 or PR-AUC.

## 2. Tier 1 — Deterministic rules

| Screening level | Vessel count |
|---|---:|
| No rule triggered | 16,047 |
| Single indicator | 680 |
| Multiple indicators | 406 |
| Total | 17,133 |

Four rules were implemented:
1. Prolonged GFW gap.
2. Extended loitering.
3. Gap and loitering co-presence.
4. SAR during gap or loiter event.

The 72-hour thresholds are provisional operational thresholds, not scientifically validated anomaly boundaries.

## 3. Tier 2 — Isolation Forest

| Modality | Features | Vessels | Flagged |
|---|---:|---:|---:|
| A | 12 | 17,133 | 4,114 |
| B | 26 | 17,133 | 1,956 |
| C | 33 | 17,133 | 1,295 |
| D | 61 | 17,133 | 1,201 |

Configuration: 300 estimators, contamination="auto", random_state=42.

Higher anomaly scores represent more unusual observations. Flagged counts are screening outputs, not verified anomalies.

## 4. Tier 3 — Tabular Autoencoder

| Modality | Features | Vessels scored | Top-5% candidates |
|---|---:|---:|---:|
| A | 12 | 17,133 | 857 |
| B | 26 | 17,133 | 857 |
| C | 33 | 17,133 | 857 |
| D | 61 | 17,133 | 857 |

The Autoencoder uses five-fold out-of-fold reconstruction-error scoring. Higher reconstruction error indicates poorer reconstruction relative to the training-fold distribution.

The top-5% threshold is a descriptive candidate-selection threshold, not a classification threshold.

## 5. A-D modality ablation

A = AIS vessel-presence features.
B = A + AIS date gaps and GFW gap events.
C = B + SAR features.
D = C + loitering, fishing, encounter, region context and interaction features.

### 5.1 Isolation Forest

| Comparison | Spearman rank correlation | Top-5% overlap |
|---|---:|---:|
| A-B | 0.9334 | 238 |
| A-C | 0.7648 | 110 |
| A-D | 0.7049 | 26 |
| B-C | 0.8263 | 643 |
| B-D | 0.7543 | 418 |
| C-D | 0.9032 | 504 |

### 5.2 Autoencoder

| Comparison | Spearman rank correlation | Top-5% overlap |
|---|---:|---:|
| A-B | 0.5794 | 183 |
| A-C | 0.5314 | 159 |
| A-D | 0.3756 | 144 |
| B-C | 0.7872 | 563 |
| B-D | 0.5280 | 407 |
| C-D | 0.6891 | 463 |

Each top-5% shortlist contains 857 vessels.

### 5.3 Cross-algorithm agreement

| Modality | Features | IF-Autoencoder top-5% overlap | Spearman rank correlation |
|---|---:|---:|---:|
| A | 12 | 18 | 0.2145 |
| B | 26 | 621 | 0.4774 |
| C | 33 | 582 | 0.6197 |
| D | 61 | 523 | 0.7075 |

## 6. Interpretation

1. Adding feature groups changes the highest-ranked vessel candidates.
2. Isolation Forest A-B rankings are highly correlated overall (0.9334), but only 238 of 857 top-ranked vessels overlap.
3. Autoencoder A-D rankings show a stronger change, with a rank correlation of 0.3756.
4. Cross-algorithm rank agreement is highest for D (0.7075).
5. These results describe ranking behaviour. They do not establish that D is more accurate or that any flagged vessel is involved in illegal activity.

## 7. Two-track evaluation status

| Track | Data | Status | Evaluation |
|---|---|---|---|
| Controlled benchmark | Labelled anomaly dataset | Not performed | No labelled benchmark was available in the supplied project data |
| Real-world case study | GFW AIS, SAR and event data | Descriptive evaluation completed | Anomaly rankings, modality comparisons and evidence inspection |

Do not calculate or claim benchmark Precision, Recall, F1, PR-AUC or Precision@K without verified benchmark labels.

## 8. Limitations

- GFW event records are algorithmic estimates, not ground truth.
- AIS gaps and unmatched SAR detections do not establish illegal activity.
- AIS input represents vessel presence, not continuous trajectory messages.
- A-D results are descriptive comparisons on the unlabeled GFW dataset.
- Isolation Forest and Autoencoder scores are not probabilities and are not directly comparable in magnitude.
- Tier 1 thresholds are provisional.
- The Autoencoder top-5% selection is not a validated classification boundary.

## 9. Approved reporting terminology

Use:
- Behavioural anomaly.
- Investigation candidate.
- Flagged for review.
- Unsupervised anomaly ranking.

Do not use:
- Illegal vessel.
- Illegal fishing detected.
- Confirmed IUU activity.

## 10. Person C integration artifact

Main consolidated output:

`ai/outputs/ai_vessel_anomaly_results.parquet`

Shape: 68,532 rows × 84 columns.

Contains engineered vessel features, Tier 1 screening evidence, Tier 2 Isolation Forest outputs and Tier 3 Autoencoder outputs for A-D configurations.

## 11. Rule–ML consistency analysis

The rule–ML consistency analysis compares Tier 1 screening levels with Tier 2 Isolation Forest and Tier 3 Autoencoder flags for each modality.

Key observations:
- For Model D, 380 of 406 vessels with multiple Tier 1 indicators were flagged by Isolation Forest (93.60%).
- For Model D, 260 of 406 vessels with multiple Tier 1 indicators were flagged by the Autoencoder (64.04%).
- For Model D, 381 of 16,047 vessels with no Tier 1 rule triggered were flagged by Isolation Forest (2.37%).
- For Model D, 344 of 16,047 vessels with no Tier 1 rule triggered were flagged by the Autoencoder (2.14%).

The results show consistency between rule-based screening and unsupervised model rankings, particularly for vessels with multiple indicators. This is not independent validation because the rules and models use overlapping engineered features.

Output:
`ai/outputs/rule_ml_consistency.csv`

Script:
`ai/rule_ml_consistency.py`

## 12. Model D case-study inspection

The top 10 Isolation Forest candidates and top 10 Autoencoder candidates were extracted for Model D.

Isolation Forest:
- All 10 candidates had multiple Tier 1 indicators.
- All 10 had gap–loitering co-presence and SAR-during-event evidence.

Autoencoder:
- 7 candidates had multiple Tier 1 indicators.
- 2 candidates had a single indicator.
- 1 candidate had no Tier 1 rule triggered.
- One candidate triggered all four Tier 1 rules.

The different candidate profiles demonstrate that the two unsupervised algorithms can rank vessels differently. The case studies are illustrative evidence inspections, not verified anomaly classifications.

Output:
`ai/outputs/model_d_case_studies.csv`

Script:
`ai/extract_case_studies.py`

