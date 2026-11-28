"""Paths and study settings for Person B's AI module.

Location: <repo>/ai/config.py  (repo = Maritime-anomaly-detection).
Person A's data folder is expected next to the repo: <Maritime-Project>/hpc_data.
Override with the MARITIME_DATA_DIR environment variable if it lives elsewhere.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MARITIME_DATA_DIR", REPO.parent / "hpc_data"))
OUTPUT = REPO / "ai" / "outputs"

PROCESSED = DATA / "processed_v2"
AIS_DIR = PROCESSED / "ais_presence"
EVENT_DIRS = {
    "gap": PROCESSED / "gap_events",
    "loiter": PROCESSED / "loitering_events",
    "fishing": PROCESSED / "fishing_events",
    "encounter": PROCESSED / "encounter_events",
}
SAR_MATCH_PATH = DATA / "stage5_results" / "sar_ais_matches.parquet"

# Study window of Person A's pull (stage1 default: 2025-01-01 .. 2026-01-01 exclusive).
# Events are kept only if their [start, end] interval overlaps this window.
WINDOW_START = "2025-01-01"
WINDOW_END = "2025-12-31"   # inclusive

# Reporting threshold only (does not change any feature): pairs of features with
# |Pearson r| above this are listed in the quality report as redundant candidates.
HIGH_CORRELATION = 0.98
