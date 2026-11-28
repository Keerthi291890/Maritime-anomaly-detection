"""Single source of truth for every Person B vessel-level feature.

Each feature belongs to exactly one group; ablation Models A-D are defined from groups
(never from name prefixes), so a feature cannot leak into a lower model by accident.

  Model A = ais
  Model B = A + ais_date_gap + gap
  Model C = B + sar
  Model D = C + loitering + fishing + encounter + region_context + interaction
"""
from dataclasses import dataclass

MODEL_GROUPS = {
    "A": ["ais"],
    "B": ["ais", "ais_date_gap", "gap"],
    "C": ["ais", "ais_date_gap", "gap", "sar"],
    "D": ["ais", "ais_date_gap", "gap", "sar", "loitering", "fishing",
          "encounter", "region_context", "interaction"],
}

# Identifier / descriptive columns: kept in the table for ranking and evidence panels,
# but NEVER used as model inputs.
METADATA_COLUMNS = ["primary_region", "flag", "gear_type", "vessel_type", "ship_name", "mmsi"]

# Source fields deliberately not used, with the verified reason.
EXCLUDED_FIELDS = {
    "ais.detections": "100% null in the AIS data.",
    "ais.entry_timestamp / exit_timestamp": "Constant per vessel; equal to first/last observed date inside "
        "the queried chunk (verified on Argentina chunk 1). A chunk artefact, not behaviour.",
    "ais.first_transmission_date / last_transmission_date": "Vessel-registry metadata; last transmission is "
        "after the observation date in 100% of rows (up to 2026-09). Future information = leakage risk.",
    "gap.intentional_disabling": "True for all 1,904 gap events (pull is pre-filtered by GFW); zero information.",
    "fishing/encounter.potential_risk": "GFW's own flag (True for ~0.1% / 0%); not ground truth, not a label.",
    "sar_ais_matches.distance_km == -1": "Sentinel for unmatched rows; masked, never averaged.",
    "regions.fao / rfmo / eez ids": "Properties of location (region-specific), not behaviour.",
}


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    source: str
    formula: str
    missing: str
    note: str


AIS = "ais_presence"
GAP = "gap_events"
SARM = "sar_ais_matches"
_ZERO = "0 when vessel has no such records"
_NAN = "NaN when not computable (model stage must impute)"

FEATURES = [
    # ---- A: AIS presence (vessel-day-cell, 0.1 degree grid) ----
    Feature("ais_active_days", "ais", AIS, "count of distinct dates with >=1 presence row", "n/a", "Exposure measure."),
    Feature("ais_unique_cells", "ais", AIS, "count of distinct h3_cell", "n/a", "Spatial footprint."),
    Feature("ais_total_hours", "ais", AIS, "sum of hours after de-duplication", "null hours count as 0", "hours = hours present in the cell that day (daily sum <= 24 verified)."),
    Feature("ais_mean_hours_per_day", "ais", AIS, "ais_total_hours / ais_active_days", "n/a", ""),
    Feature("ais_max_hours_per_day", "ais", AIS, "max over days of daily hour sum", "n/a", ""),
    Feature("ais_cells_per_day_mean", "ais", AIS, "mean over days of distinct cells that day", "n/a", "Movement within a day."),
    Feature("ais_cells_per_day_max", "ais", AIS, "max over days of distinct cells that day", "n/a", ""),
    Feature("ais_top_cell_hours_share", "ais", AIS, "hours in vessel's most-used cell / ais_total_hours", _NAN, "High = stationary, low = wide-ranging."),
    Feature("ais_cell_change_rate", "ais", AIS, "dominant-cell changes between consecutive calendar days / number of such day pairs", _NAN + " (no consecutive days)", "Dominant cell = cell with most hours that day. Resolution is 0.1 deg, so small moves are invisible."),
    Feature("ais_daily_extent_km_mean", "ais", AIS, "mean over days of bounding-box diagonal (km) of that day's cells", "n/a", "Approximation: 111.195 km/deg, longitude scaled by cos(mean lat)."),
    Feature("ais_daily_extent_km_max", "ais", AIS, "max over days of the same extent", "n/a", ""),
    Feature("ais_region_count", "ais", AIS, "count of distinct study regions with presence rows", "n/a", "Regions are the 4 pulled EEZs only."),
    # ---- B: date gaps derived from AIS dates ----
    Feature("ais_span_days", "ais_date_gap", AIS, "(last date - first date) + 1", "n/a", ""),
    Feature("ais_coverage_ratio", "ais_date_gap", AIS, "ais_active_days / ais_span_days", "n/a", "LIMITATION: a vessel leaving the pulled EEZs also has missing days; not proof of AIS switch-off."),
    Feature("ais_max_date_gap_days", "ais_date_gap", AIS, "max missing days between consecutive observed dates", "0 for single-day vessels", "Same limitation."),
    Feature("ais_date_gap_interval_count", "ais_date_gap", AIS, "number of consecutive observed-date pairs more than 1 day apart", "0 for single-day vessels", "Same limitation."),
    # ---- B: GFW gap events ----
    Feature("gap_event_count", "gap", GAP, "distinct gap events overlapping the study window", _ZERO, "Only 1,904 events overall: sparse."),
    Feature("gap_events_per_active_day", "gap", GAP, "gap_event_count / ais_active_days", _ZERO, "Controls for exposure."),
    Feature("gap_duration_hours_sum", "gap", GAP, "sum of gap.duration_hours", _NAN, "Heavy tail (max 28,721 h); transform before modelling. Events can start before the window."),
    Feature("gap_duration_hours_max", "gap", GAP, "max gap.duration_hours", _NAN, ""),
    Feature("gap_distance_km_mean", "gap", GAP, "mean gap.distance_km (off to on position)", _NAN, "Stored as string in source; coerced."),
    Feature("gap_distance_km_max", "gap", GAP, "max gap.distance_km", _NAN, ""),
    Feature("gap_implied_speed_knots_mean", "gap", GAP, "mean gap.implied_speed_knots", _NAN, "Computed by GFW from off/on positions."),
    Feature("gap_implied_speed_knots_max", "gap", GAP, "max gap.implied_speed_knots", _NAN, ""),
    Feature("gap_sat_reception_mean", "gap", GAP, "mean gap.positions_per_day_sat_reception", _NAN, "Reception quality: low values make a gap more benign."),
    Feature("gap_max_dist_from_shore_km", "gap", GAP, "max over events of max(start,end distance from shore)", _NAN, "From events.distances."),
    # ---- C: SAR association ----
    Feature("sar_same_id_record_count", "sar", SARM, "distinct SAR records matched to the vessel by same_vessel_id", _ZERO, "SAR ID comes from GFW's own correlation; not independent evidence."),
    Feature("sar_same_id_distance_km_max", "sar", SARM, "max distance_km over same_vessel_id matches", _NAN, "Median is 0 (same grid cell); only large values are informative."),
    Feature("sar_same_id_distance_km_mean", "sar", SARM, "mean distance_km over same_vessel_id matches", _NAN, ""),
    Feature("sar_unmatched_same_id_count", "sar", SARM, "distinct SAR records carrying this vessel ID with no AIS record that day", _ZERO, "SAR saw the vessel but it had no AIS presence that day (397 such records overall)."),
    Feature("sar_spatial_candidate_record_count", "sar", SARM, "distinct SAR records for which the vessel was a spatiotemporal candidate (<=25 km)", _ZERO, "Candidate only: mean 47 candidates per SAR record. Crowding-sensitive."),
    Feature("sar_spatial_weighted_count", "sar", SARM, "sum over those SAR records of 1 / (number of candidate vessels)", _ZERO, "Ambiguity-weighted attribution."),
    Feature("sar_spatial_distance_km_mean", "sar", SARM, "mean distance_km over spatiotemporal candidates", _NAN, ""),
    # ---- D: contextual events ----
    Feature("loiter_event_count", "loitering", "loitering_events", "distinct loitering events overlapping window", _ZERO, "95% of Argentina loitering is by fishing vessels: routine for some gear. Interpret relative to gear_type."),
    Feature("loiter_events_per_active_day", "loitering", "loitering_events", "loiter_event_count / ais_active_days", _ZERO, ""),
    Feature("loiter_time_hours_sum", "loitering", "loitering_events", "sum of loitering.total_time_hours", _NAN, ""),
    Feature("loiter_time_hours_max", "loitering", "loitering_events", "max of loitering.total_time_hours", _NAN, ""),
    Feature("loiter_distance_km_mean", "loitering", "loitering_events", "mean loitering.total_distance_km", _NAN, ""),
    Feature("loiter_speed_knots_mean", "loitering", "loitering_events", "mean loitering.average_speed_knots", _NAN, ""),
    Feature("loiter_dist_shore_km_mean", "loitering", "loitering_events", "mean loitering.average_distance_from_shore_km", _NAN, ""),
    Feature("loiter_dist_shore_km_max", "loitering", "loitering_events", "max loitering.average_distance_from_shore_km", _NAN, ""),
    Feature("fishing_event_count", "fishing", "fishing_events", "distinct fishing events overlapping window", _ZERO, "Normal behaviour for fishing vessels; context only."),
    Feature("fishing_events_per_active_day", "fishing", "fishing_events", "fishing_event_count / ais_active_days", _ZERO, ""),
    Feature("fishing_distance_km_mean", "fishing", "fishing_events", "mean fishing.total_distance_km", _NAN, ""),
    Feature("fishing_distance_km_max", "fishing", "fishing_events", "max fishing.total_distance_km", _NAN, ""),
    Feature("fishing_speed_knots_mean", "fishing", "fishing_events", "mean fishing.average_speed_knots", _NAN, ""),
    Feature("fishing_speed_knots_max", "fishing", "fishing_events", "max fishing.average_speed_knots", _NAN, ""),
    Feature("encounter_event_count", "encounter", "encounter_events", "distinct PHYSICAL encounters (reciprocal records merged by sorted vessel pair + start + end), either participant role", _ZERO, "304 records = 152 physical encounters (verified)."),
    Feature("encounter_events_per_active_day", "encounter", "encounter_events", "encounter_event_count / ais_active_days", _ZERO, ""),
    Feature("encounter_median_distance_km_mean", "encounter", "encounter_events", "mean encounter.median_distance_kilometers", _NAN, ""),
    Feature("encounter_median_speed_knots_mean", "encounter", "encounter_events", "mean encounter.median_speed_knots", _NAN, ""),
    Feature("context_mpa_event_count", "region_context", "all four event types", "distinct events with a non-empty regions.mpa list", _ZERO, "Counts events, not distinct area IDs."),
    Feature("context_mpa_no_take_event_count", "region_context", "all four event types", "distinct events with non-empty mpa_no_take or mpa_no_take_partial", _ZERO, "Nearly always 0; removed automatically if constant."),
    Feature("context_eez12nm_event_count", "region_context", "all four event types", "distinct events with non-empty regions.eez_12_nm", _ZERO, ""),
    Feature("context_high_seas_event_count", "region_context", "all four event types", "distinct events with non-empty regions.high_seas", _ZERO, "Very rare (10 fishing events in a 10k sample)."),
    # ---- D: interactions ----
    Feature("interaction_gap_x_loiter", "interaction", "derived", "1 if gap_event_count>0 and loiter_event_count>0", "n/a", "Same-vessel co-occurrence over the year, not simultaneity."),
    Feature("interaction_gap_x_sar_same_id", "interaction", "derived", "1 if gap_event_count>0 and sar_same_id_record_count>0", "n/a", ""),
    Feature("interaction_loiter_x_sar_same_id", "interaction", "derived", "1 if loiter_event_count>0 and sar_same_id_record_count>0", "n/a", ""),
    Feature("interaction_sar_during_gap_count", "interaction", "sar_ais_matches + gap_events", "distinct SAR records carrying the vessel ID dated inside one of its gap events (inclusive UTC dates)", _ZERO, "Time-aware. 19 vessel-days overall in raw data: very sparse."),
    Feature("interaction_sar_during_loiter_count", "interaction", "sar_ais_matches + loitering_events", "same, for loitering events", _ZERO, "1,254 vessel-days overall in raw data."),
    Feature("interaction_evidence_type_count", "interaction", "derived", "number of present evidence types among: gap, loitering, encounter, SAR same-ID match, SAR unmatched same-ID", "n/a", "Fishing excluded on purpose (routine behaviour)."),
]

FEATURE_NAMES = [f.name for f in FEATURES]
_by_group = {}
for _f in FEATURES:
    _by_group.setdefault(_f.group, []).append(_f.name)
GROUP_FEATURES = _by_group


def model_features(model):
    """Ordered feature names for ablation model 'A'..'D' (before constant-column removal)."""
    names = []
    for group in MODEL_GROUPS[model]:
        names += GROUP_FEATURES[group]
    return names
