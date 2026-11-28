"""Unit tests for ai.features (in-memory synthetic data only; no Parquet needed).

Run from the repository root:  python -m pytest ai/tests -q
"""
import json

import numpy as np
import pandas as pd
import pytest

from ai.features import build_features as bf
from ai.features import feature_registry as reg


# ----------------------------- helpers -----------------------------------

def ais_rows(rows):
    """rows: (vessel, date, lat, lon, cell, hours)"""
    return pd.DataFrame(
        [dict(vessel_id=v, date=d, lat=la, lon=lo, h3_cell=c, hours=h, region="argentina",
              flag="ARG", gear_type="TRAWLERS", vessel_type="fishing", ship_name="S", mmsi="1")
         for v, d, la, lo, c, h in rows])


def event(eid, vessel, start, end, key, payload, regions=None, other=None):
    rec = {"id": eid, "start": start, "end": end, "vessel": json.dumps({"id": vessel}),
           "regions": json.dumps(regions or {}), "distances": json.dumps(
               {"start_distance_from_shore_km": 10.0, "end_distance_from_shore_km": 30.0})}
    for k in ("gap", "loitering", "fishing", "encounter"):
        rec[k] = None
    rec[key] = json.dumps(payload)
    if other is not None:
        rec["other_vessel_id"] = other
    return rec


def empty_events():
    cols = ["id", "start", "end", "vessel", "regions", "distances", "gap", "loitering", "fishing", "encounter"]
    return {p: pd.DataFrame(columns=cols) for p in bf.EVENT_SPECS}


def empty_matches():
    return pd.DataFrame(columns=bf.SAR_REQUIRED)


def match_row(sar, ais, dist, method, status, sar_vid, ais_vid, date="2025-03-01"):
    return dict(sar_record_id=sar, ais_record_id=ais, distance_km=dist, match_method=method,
                match_status=status, sar_date=date, sar_vessel_id=sar_vid, ais_vessel_id=ais_vid)


# ----------------------------- AIS features -------------------------------

def test_ais_basic_values():
    ais = ais_rows([
        ("V1", "2025-01-01", -34.0, -58.0, "c1", 10),
        ("V1", "2025-01-02", -34.0, -58.0, "c1", 12),      # consecutive, same cell
        ("V1", "2025-01-03", -34.1, -58.0, "c2", 5),       # consecutive, cell change
        ("V1", "2025-01-06", -34.1, -58.0, "c2", 24),      # 2 missing days
    ])
    f, _ = bf.build_ais_features(ais)
    r = f.set_index("vessel_id").loc["V1"]
    assert r.ais_active_days == 4
    assert r.ais_total_hours == 51
    assert r.ais_unique_cells == 2
    assert r.ais_max_hours_per_day == 24
    assert r.ais_cell_change_rate == pytest.approx(1 / 2)          # pairs: d1-d2, d2-d3 (d3-d6 not consecutive)
    assert r.ais_span_days == 6
    assert r.ais_coverage_ratio == pytest.approx(4 / 6)
    assert r.ais_max_date_gap_days == 2
    assert r.ais_date_gap_interval_count == 1
    assert r.ais_top_cell_hours_share == pytest.approx(29 / 51)


def test_ais_duplicates_collapse_to_max_hours_and_are_reported():
    ais = ais_rows([("V1", "2025-01-01", -34.0, -58.0, "c1", 3),
                    ("V1", "2025-01-01", -34.0, -58.0, "c1", 7),      # conflicting duplicate
                    ("V1", "2025-01-01", -34.0, -58.0, "c1", 7)])     # exact duplicate
    f, stats = bf.build_ais_features(ais)
    assert f.set_index("vessel_id").loc["V1", "ais_total_hours"] == 7
    assert stats["ais_rows_after_dedup"] == 1
    assert stats["ais_conflicting_hours_groups"] == 1


def test_ais_missing_values_do_not_crash_and_are_counted():
    ais = ais_rows([("V1", "2025-01-01", -34.0, -58.0, "c1", np.nan),
                    ("V1", "2025-01-02", -34.0, -58.0, "c1", 4),
                    (None, "2025-01-02", -34.0, -58.0, "c1", 4),         # no vessel id
                    ("V2", "not-a-date", -34.0, -58.0, "c1", 4),         # bad date
                    ("V3", "2025-01-02", np.nan, -58.0, "c1", 4)])       # bad lat
    f, stats = bf.build_ais_features(ais)
    assert list(f["vessel_id"]) == ["V1"]
    assert f.loc[0, "ais_total_hours"] == 4          # null hours counted as 0
    assert stats["ais_rows_dropped_invalid"] == 3
    assert stats["ais_rows_null_hours"] == 1


def test_ais_single_day_vessel_has_defined_gap_features_and_nan_change_rate():
    f, _ = bf.build_ais_features(ais_rows([("V1", "2025-01-01", -34.0, -58.0, "c1", 5)]))
    r = f.iloc[0]
    assert r.ais_coverage_ratio == 1 and r.ais_max_date_gap_days == 0 and r.ais_date_gap_interval_count == 0
    assert np.isnan(r.ais_cell_change_rate)


def test_ais_empty_input_returns_empty_frame_with_columns():
    f, stats = bf.build_ais_features(ais_rows([]).reindex(columns=bf.AIS_REQUIRED + bf.AIS_ATTRS))
    assert len(f) == 0 and "ais_active_days" in f.columns
    assert stats["ais_rows_input"] == 0


def test_ais_missing_required_column_raises():
    with pytest.raises(ValueError):
        bf.build_ais_features(ais_rows([("V1", "2025-01-01", 0, 0, "c", 1)]).drop(columns=["hours"]))


# ----------------------------- events ------------------------------------

def test_events_window_filter_and_aggregation():
    gap = pd.DataFrame([
        event("g1", "V1", "2025-02-01T00:00:00Z", "2025-02-03T00:00:00Z", "gap",
              {"duration_hours": "48", "distance_km": "100.5", "implied_speed_knots": "1.0",
               "positions_per_day_sat_reception": 50, "intentional_disabling": True}),
        event("g2", "V1", "2023-01-01T00:00:00Z", "2023-01-02T00:00:00Z", "gap", {"duration_hours": 24}),  # outside
        event("g3", "V1", "2024-12-30T00:00:00Z", "2025-01-02T00:00:00Z", "gap", {"duration_hours": 72}),  # overlaps
    ])
    long, st = bf.prepare_events(gap, "gap", "2025-01-01", "2025-12-31")
    assert st["gap_events_in_window"] == 2
    agg = bf.aggregate_events(long, "gap")
    r = agg.loc["V1"]
    assert r.gap_event_count == 2
    assert r.gap_duration_hours_sum == 120 and r.gap_duration_hours_max == 72
    assert r.gap_distance_km_max == 100.5                    # string coerced to number
    assert r.gap_max_dist_from_shore_km == 30.0


def test_encounter_reciprocal_records_count_as_one_physical_encounter():
    p = {"median_distance_kilometers": 0.1, "median_speed_knots": 1.5}
    enc = pd.DataFrame([
        event("e.1", "A", "2025-01-15T13:00:00Z", "2025-01-15T22:00:00Z", "encounter", dict(p, vessel={"id": "B"}), other="B"),
        event("e.2", "B", "2025-01-15T13:00:00Z", "2025-01-15T22:00:00Z", "encounter", dict(p, vessel={"id": "A"}), other="A"),
    ])
    long, _ = bf.prepare_events(enc, "encounter", "2025-01-01", "2025-12-31")
    agg = bf.aggregate_events(long, "encounter")
    assert agg.loc["A", "encounter_event_count"] == 1        # not 2
    assert agg.loc["B", "encounter_event_count"] == 1


def test_events_empty_and_missing_payload_are_safe():
    long, st = bf.prepare_events(empty_events()["loiter"], "loiter", "2025-01-01", "2025-12-31")
    assert long.empty and st["loiter_events_in_window"] == 0
    assert bf.aggregate_events(long, "loiter").empty
    broken = pd.DataFrame([event("l1", "V1", "2025-02-01T00:00:00Z", "2025-02-02T00:00:00Z", "loitering", {})])
    broken.loc[0, "loitering"] = "not json"
    long, _ = bf.prepare_events(broken, "loiter", "2025-01-01", "2025-12-31")
    agg = bf.aggregate_events(long, "loiter")
    assert agg.loc["V1", "loiter_event_count"] == 1 and np.isnan(agg.loc["V1", "loiter_time_hours_sum"])


def test_context_counts_events_not_distinct_ids():
    loit = pd.DataFrame([
        event("l1", "V1", "2025-02-01T00:00:00Z", "2025-02-01T05:00:00Z", "loitering",
              {"total_time_hours": 5}, regions={"mpa": ["1"], "eez_12_nm": []}),
        event("l2", "V1", "2025-03-01T00:00:00Z", "2025-03-01T05:00:00Z", "loitering",
              {"total_time_hours": 5}, regions={"mpa": ["1"], "eez_12_nm": ["8466"]}),
    ])
    long, _ = bf.prepare_events(loit, "loiter", "2025-01-01", "2025-12-31")
    ctx = bf.build_context_features({"loiter": long})
    assert ctx.loc["V1", "context_mpa_event_count"] == 2
    assert ctx.loc["V1", "context_eez12nm_event_count"] == 1


# ----------------------------- SAR ----------------------------------------

def test_sar_separates_methods_masks_sentinel_and_weights_ambiguity():
    m = pd.DataFrame([
        match_row("s1", "a1", 0.0, "same_vessel_id", "matched", "V1", "V1"),
        match_row("s2", "a2", 12.0, "same_vessel_id", "matched", "V1", "V1"),
        match_row("s3", "0", -1.0, "same_vessel_id", "unmatched", "V1", None),     # ID known, no AIS that day
        match_row("s4", "a3", 10.0, "spatiotemporal", "matched", "", "V1"),
        match_row("s4", "a4", 20.0, "spatiotemporal", "matched", "", "V2"),        # 2 candidates for s4
        match_row("s5", "0", -1.0, "spatiotemporal", "unmatched", "", None),
    ])
    feats, rec, stats = bf.build_sar_features(m)
    v1 = feats.loc["V1"]
    assert v1.sar_same_id_record_count == 2
    assert v1.sar_same_id_distance_km_max == 12.0 and v1.sar_same_id_distance_km_mean == 6.0
    assert v1.sar_unmatched_same_id_count == 1
    assert v1.sar_spatial_candidate_record_count == 1
    assert v1.sar_spatial_weighted_count == pytest.approx(0.5)
    assert feats.loc["V2", "sar_spatial_weighted_count"] == pytest.approx(0.5)
    assert set(rec["sar_record_id"]) == {"s1", "s2", "s3"}       # only records with a vessel id


def test_sar_empty_and_missing_columns():
    feats, rec, _ = bf.build_sar_features(empty_matches())
    assert feats.empty and rec.empty
    with pytest.raises(ValueError):
        bf.build_sar_features(empty_matches().drop(columns=["distance_km"]))


# ----------------------------- assembly -----------------------------------

def _scenario():
    ais = ais_rows([("V1", "2025-03-01", -34.0, -58.0, "c1", 5),
                    ("V1", "2025-03-02", -34.0, -58.0, "c1", 5),
                    ("V2", "2025-03-01", -35.0, -58.0, "c9", 2)])
    ev = empty_events()
    ev["gap"] = pd.DataFrame([event("g1", "V1", "2025-03-03T00:00:00Z", "2025-03-10T00:00:00Z", "gap",
                                    {"duration_hours": 100, "distance_km": 50, "implied_speed_knots": 1})])
    ev["loiter"] = pd.DataFrame([event("l1", "V1", "2025-03-04T00:00:00Z", "2025-03-04T09:00:00Z", "loitering",
                                       {"total_time_hours": 9})])
    m = pd.DataFrame([
        match_row("s1", "a1", 0.0, "same_vessel_id", "matched", "V1", "V1", "2025-03-01"),
        match_row("s2", "0", -1.0, "same_vessel_id", "unmatched", "V1", None, "2025-03-05"),  # inside gap
        match_row("s3", "0", -1.0, "same_vessel_id", "unmatched", "V1", None, "2025-03-04"),  # inside gap + loiter
    ])
    return ais, ev, m


def test_assemble_end_to_end_and_interactions():
    ais, ev, m = _scenario()
    f, stats = bf.assemble_features(ais, ev, m)
    bf.validate_features(f)
    f = f.set_index("vessel_id")
    v1, v2 = f.loc["V1"], f.loc["V2"]
    assert v1.gap_event_count == 1 and v2.gap_event_count == 0       # counts zero-filled
    assert np.isnan(v2.gap_duration_hours_sum)                        # summaries stay NaN
    assert v1.interaction_gap_x_loiter == 1 and v2.interaction_gap_x_loiter == 0
    assert v1.interaction_sar_during_gap_count == 2
    assert v1.interaction_sar_during_loiter_count == 1
    assert v1.interaction_evidence_type_count == 4                    # gap, loiter, same-id, unmatched same-id
    assert v1.gap_events_per_active_day == pytest.approx(1 / 2)
    assert list(f.columns) == reg.METADATA_COLUMNS + reg.FEATURE_NAMES


def test_assemble_is_deterministic_and_order_independent():
    ais, ev, m = _scenario()
    a, _ = bf.assemble_features(ais, ev, m)
    b, _ = bf.assemble_features(ais.sample(frac=1, random_state=1).reset_index(drop=True), ev, m)
    pd.testing.assert_frame_equal(a, b)


def test_assemble_handles_everything_empty():
    ais = ais_rows([]).reindex(columns=bf.AIS_REQUIRED + bf.AIS_ATTRS)
    f, _ = bf.assemble_features(ais, empty_events(), empty_matches())
    assert len(f) == 0 and list(f.columns) == ["vessel_id"] + reg.METADATA_COLUMNS + reg.FEATURE_NAMES


def test_unmatched_sar_vessel_outside_ais_universe_is_reported_not_silently_lost():
    ais, ev, m = _scenario()
    extra = pd.DataFrame([match_row("s9", "0", -1.0, "same_vessel_id", "unmatched", "GHOST", None)])
    _, stats = bf.assemble_features(ais, ev, pd.concat([m, extra], ignore_index=True))
    assert stats["sar_unmatched_same_id_vessels_not_in_ais"] == 1


# ----------------------------- registry / ablation -------------------------

def test_registry_names_unique_and_each_feature_in_one_group():
    assert len(reg.FEATURE_NAMES) == len(set(reg.FEATURE_NAMES))
    assert all(f.group in reg.GROUP_FEATURES for f in reg.FEATURES)


def test_ablation_sets_are_nested_and_interactions_only_in_d():
    sets = bf.build_ablation_sets(constants=[])
    assert set(sets["A"]) < set(sets["B"]) < set(sets["C"]) < set(sets["D"])
    inter = set(reg.GROUP_FEATURES["interaction"])
    for m in "ABC":
        assert not inter & set(sets[m])                 # the bug in the old prefix-based version
    assert inter <= set(sets["D"])
    assert not any(c in sets["C"] for c in reg.GROUP_FEATURES["loitering"])


def test_ablation_sets_drop_constants():
    sets = bf.build_ablation_sets(constants=["context_mpa_no_take_event_count"])
    assert "context_mpa_no_take_event_count" not in sets["D"]


def test_no_excluded_field_is_used_as_feature_name():
    banned = ["detections", "entry_timestamp", "exit_timestamp", "transmission", "intentional", "potential_risk"]
    assert not [n for n in reg.FEATURE_NAMES if any(b in n for b in banned)]


def test_quality_report_flags_constant_and_correlated_columns():
    ais, ev, m = _scenario()
    f, _ = bf.assemble_features(ais, ev, m)
    report, constants, _ = bf.quality_report(f)
    assert "context_mpa_no_take_event_count" in constants
    assert set(report["feature"]) == set(reg.FEATURE_NAMES)


def test_validate_rejects_duplicates_nulls_inf_and_negatives():
    ais, ev, m = _scenario()
    f, _ = bf.assemble_features(ais, ev, m)
    with pytest.raises(ValueError):
        bf.validate_features(pd.concat([f, f.iloc[[0]]], ignore_index=True))
    bad = f.copy(); bad.loc[0, "vessel_id"] = None
    with pytest.raises(ValueError):
        bf.validate_features(bad)
    bad = f.copy(); bad["ais_total_hours"] = bad["ais_total_hours"].astype(float); bad.loc[0, "ais_total_hours"] = np.inf
    with pytest.raises(ValueError):
        bf.validate_features(bad)
    bad = f.copy(); bad["ais_total_hours"] = bad["ais_total_hours"].astype(float); bad.loc[0, "ais_total_hours"] = -1
    with pytest.raises(ValueError):
        bf.validate_features(bad)
