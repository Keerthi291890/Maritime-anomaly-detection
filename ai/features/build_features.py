"""Vessel-level feature engineering (Person B).

Run from the repository root:
    python -m ai.features.build_features

Reads Person A's outputs read-only and writes only to <repo>/ai/outputs/.
Loading (I/O) is separated from computation: assemble_features() is a pure function
of three DataFrames, which is what the unit tests exercise.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ai import config
from ai.features import feature_registry as reg

KM_PER_DEG = 111.195
_NULL_TEXT = ["", "nan", "None", "null", "<NA>"]

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def parse_nested(value):
    """Return a dict from a dict or a JSON string; anything else gives {}."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def clean_id(series: pd.Series) -> pd.Series:
    """String ids with blanks / 'nan' / 'None' converted to missing."""
    s = series.astype("string").str.strip()
    return s.mask(s.isin(_NULL_TEXT))


def _day(ts: pd.Series) -> pd.Series:
    """UTC timestamps -> timezone-naive calendar dates (midnight)."""
    return ts.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()


# ---------------------------------------------------------------------------
# AIS presence features
# ---------------------------------------------------------------------------

AIS_REQUIRED = ["vessel_id", "date", "lat", "lon", "h3_cell", "hours", "region"]
AIS_ATTRS = ["flag", "gear_type", "vessel_type", "ship_name", "mmsi"]


def _empty_ais_frame() -> pd.DataFrame:
    cols = ["vessel_id"] + reg.METADATA_COLUMNS + reg.GROUP_FEATURES["ais"] + reg.GROUP_FEATURES["ais_date_gap"]
    return pd.DataFrame(columns=cols)


def build_ais_features(ais: pd.DataFrame):
    """One row per vessel. Input rows are vessel-day-cell presence records."""
    missing = [c for c in AIS_REQUIRED if c not in ais.columns]
    if missing:
        raise ValueError(f"AIS table is missing required columns: {missing}")

    stats = {"ais_rows_input": int(len(ais))}
    df = ais.copy()
    df["vessel_id"] = clean_id(df["vessel_id"])
    df["day"] = pd.to_datetime(df["date"].astype("string").str[:10], errors="coerce")
    df["hours"] = pd.to_numeric(df["hours"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["h3_cell"] = df["h3_cell"].astype("string")
    df["region"] = df["region"].astype("string")
    for attr in AIS_ATTRS:
        if attr not in df.columns:
            df[attr] = pd.NA

    valid = (df["vessel_id"].notna() & df["day"].notna() & df["lat"].notna()
             & df["lon"].notna() & df["h3_cell"].notna())
    stats["ais_rows_dropped_invalid"] = int((~valid).sum())
    df = df[valid]
    stats["ais_rows_null_hours"] = int(df["hours"].isna().sum())
    if df.empty:
        stats.update(ais_rows_after_dedup=0, ais_conflicting_hours_groups=0, ais_vessel_days_over_24h=0)
        return _empty_ais_frame(), stats

    # --- de-duplicate repeated vessel/day/position rows (policy: keep MAX hours) ---
    key = ["vessel_id", "day", "lat", "lon"]
    dup = df.duplicated(key, keep=False)
    stats["ais_conflicting_hours_groups"] = (
        int((df[dup].groupby(key)["hours"].nunique() > 1).sum()) if dup.any() else 0
    )
    attrs = df.groupby("vessel_id")[AIS_ATTRS].first()
    dedup = df.groupby(key, as_index=False).agg(
        h3_cell=("h3_cell", "first"), region=("region", "first"), hours=("hours", "max"))
    dedup["hours"] = dedup["hours"].fillna(0.0)
    stats["ais_rows_after_dedup"] = int(len(dedup))

    # --- daily table ---
    daily = dedup.groupby(["vessel_id", "day"], as_index=False).agg(
        day_hours=("hours", "sum"), n_cells=("h3_cell", "nunique"),
        lat_min=("lat", "min"), lat_max=("lat", "max"),
        lon_min=("lon", "min"), lon_max=("lon", "max"), lat_mean=("lat", "mean"))
    stats["ais_vessel_days_over_24h"] = int((daily["day_hours"] > 24 + 1e-9).sum())
    dlat = (daily["lat_max"] - daily["lat_min"]) * KM_PER_DEG
    dlon = (daily["lon_max"] - daily["lon_min"]) * KM_PER_DEG * np.cos(np.radians(daily["lat_mean"]))
    daily["extent_km"] = np.hypot(dlat, dlon)

    v = daily.groupby("vessel_id").agg(
        ais_active_days=("day", "nunique"), ais_total_hours=("day_hours", "sum"),
        ais_max_hours_per_day=("day_hours", "max"),
        ais_cells_per_day_mean=("n_cells", "mean"), ais_cells_per_day_max=("n_cells", "max"),
        ais_daily_extent_km_mean=("extent_km", "mean"), ais_daily_extent_km_max=("extent_km", "max"),
        _first_day=("day", "min"), _last_day=("day", "max"))
    v["ais_mean_hours_per_day"] = v["ais_total_hours"] / v["ais_active_days"]

    # --- cell-level footprint ---
    cell_hours = dedup.groupby(["vessel_id", "h3_cell"], as_index=False)["hours"].sum()
    cs = cell_hours.groupby("vessel_id").agg(ais_unique_cells=("h3_cell", "nunique"), _top=("hours", "max"))
    v = v.join(cs)
    v["ais_top_cell_hours_share"] = v["_top"] / v["ais_total_hours"].where(v["ais_total_hours"] > 0)

    # --- dominant cell per day, day-to-day changes and date gaps ---
    cell_day = dedup.groupby(["vessel_id", "day", "h3_cell"], as_index=False)["hours"].sum()
    dom = (cell_day.sort_values(["vessel_id", "day", "hours", "h3_cell"], ascending=[True, True, False, True])
           .drop_duplicates(["vessel_id", "day"]).sort_values(["vessel_id", "day"]).reset_index(drop=True))
    grp = dom.groupby("vessel_id")
    dom["prev_day"] = grp["day"].shift()
    dom["prev_cell"] = grp["h3_cell"].shift()
    step = (dom["day"] - dom["prev_day"]).dt.days
    consec = step.eq(1)
    differs = (dom["h3_cell"] != dom["prev_cell"]).fillna(False).astype(bool)
    dom["consec"] = consec
    dom["changed"] = consec & differs
    dom["missing_between"] = (step - 1).clip(lower=0).fillna(0)
    dom["gap_interval"] = step.gt(1)
    t = dom.groupby("vessel_id").agg(
        _pairs=("consec", "sum"), _changes=("changed", "sum"),
        ais_max_date_gap_days=("missing_between", "max"),
        ais_date_gap_interval_count=("gap_interval", "sum"))
    v = v.join(t)
    v["ais_cell_change_rate"] = v["_changes"] / v["_pairs"].where(v["_pairs"] > 0)
    v["ais_span_days"] = (v["_last_day"] - v["_first_day"]).dt.days + 1
    v["ais_coverage_ratio"] = v["ais_active_days"] / v["ais_span_days"]

    # --- region + descriptive attributes ---
    rh = dedup.groupby(["vessel_id", "region"], as_index=False)["hours"].sum()
    v["ais_region_count"] = rh.groupby("vessel_id")["region"].nunique().reindex(v.index).fillna(0).astype(int)
    v["primary_region"] = (rh.sort_values(["vessel_id", "hours", "region"], ascending=[True, False, True])
                           .drop_duplicates("vessel_id").set_index("vessel_id")["region"])
    v = v.join(attrs)

    v = v.drop(columns=[c for c in v.columns if c.startswith("_")]).reset_index()
    ordered = ["vessel_id"] + reg.METADATA_COLUMNS + reg.GROUP_FEATURES["ais"] + reg.GROUP_FEATURES["ais_date_gap"]
    return v[ordered], stats


# ---------------------------------------------------------------------------
# Event features (gap, loitering, fishing, encounter)
# ---------------------------------------------------------------------------

EVENT_SPECS = {
    "gap": {"key": "gap", "fields": {
        "duration_hours": "duration_hours", "distance_km": "distance_km",
        "implied_speed_knots": "implied_speed_knots",
        "sat_reception": "positions_per_day_sat_reception"}},
    "loiter": {"key": "loitering", "fields": {
        "time_hours": "total_time_hours", "distance_km": "total_distance_km",
        "speed_knots": "average_speed_knots", "dist_shore_km": "average_distance_from_shore_km"}},
    "fishing": {"key": "fishing", "fields": {
        "distance_km": "total_distance_km", "speed_knots": "average_speed_knots"}},
    "encounter": {"key": "encounter", "fields": {
        "median_distance_km": "median_distance_kilometers", "median_speed_knots": "median_speed_knots"}},
}

_SUM = lambda s: s.sum(min_count=1)  # noqa: E731  (NaN, not 0, when all values missing)

EVENT_AGGS = {
    "gap": dict(
        gap_event_count=("event_key", "nunique"),
        gap_duration_hours_sum=("duration_hours", _SUM), gap_duration_hours_max=("duration_hours", "max"),
        gap_distance_km_mean=("distance_km", "mean"), gap_distance_km_max=("distance_km", "max"),
        gap_implied_speed_knots_mean=("implied_speed_knots", "mean"),
        gap_implied_speed_knots_max=("implied_speed_knots", "max"),
        gap_sat_reception_mean=("sat_reception", "mean"),
        gap_max_dist_from_shore_km=("shore_max", "max")),
    "loiter": dict(
        loiter_event_count=("event_key", "nunique"),
        loiter_time_hours_sum=("time_hours", _SUM), loiter_time_hours_max=("time_hours", "max"),
        loiter_distance_km_mean=("distance_km", "mean"), loiter_speed_knots_mean=("speed_knots", "mean"),
        loiter_dist_shore_km_mean=("dist_shore_km", "mean"), loiter_dist_shore_km_max=("dist_shore_km", "max")),
    "fishing": dict(
        fishing_event_count=("event_key", "nunique"),
        fishing_distance_km_mean=("distance_km", "mean"), fishing_distance_km_max=("distance_km", "max"),
        fishing_speed_knots_mean=("speed_knots", "mean"), fishing_speed_knots_max=("speed_knots", "max")),
    "encounter": dict(
        encounter_event_count=("event_key", "nunique"),
        encounter_median_distance_km_mean=("median_distance_km", "mean"),
        encounter_median_speed_knots_mean=("median_speed_knots", "mean")),
}

LONG_COLS = ["vessel_id", "event_key", "start_day", "end_day", "shore_max",
             "in_mpa", "in_mpa_no_take", "in_eez12nm", "in_high_seas"]


def _empty_long(prefix: str) -> pd.DataFrame:
    return pd.DataFrame(columns=LONG_COLS + list(EVENT_SPECS[prefix]["fields"]))


def prepare_events(raw: pd.DataFrame, prefix: str, window_start: str, window_end: str):
    """Raw event table -> one row per (vessel, event). Encounters give one row per participant."""
    spec = EVENT_SPECS[prefix]
    needed = ["start", "end", "vessel", spec["key"]]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError(f"{prefix} events missing required columns: {missing}")
    stats = {f"{prefix}_events_input": int(len(raw))}
    if raw.empty:
        stats[f"{prefix}_events_in_window"] = 0
        return _empty_long(prefix), stats

    df = raw.reset_index(drop=True).copy()
    df["start_ts"] = pd.to_datetime(df["start"], utc=True, errors="coerce")
    df["end_ts"] = pd.to_datetime(df["end"], utc=True, errors="coerce").fillna(df["start_ts"])
    w0 = pd.Timestamp(window_start, tz="UTC")
    w1 = pd.Timestamp(window_end, tz="UTC") + pd.Timedelta(days=1)
    keep = df["start_ts"].notna() & (df["start_ts"] < w1) & (df["end_ts"] >= w0)
    df = df[keep].copy()
    stats[f"{prefix}_events_in_window"] = int(len(df))
    if df.empty:
        return _empty_long(prefix), stats

    payload = df[spec["key"]].map(parse_nested)
    for out, field in spec["fields"].items():
        df[out] = pd.to_numeric(payload.map(lambda d, f=field: d.get(f)), errors="coerce")

    dist = df["distances"].map(parse_nested) if "distances" in df.columns else pd.Series([{}] * len(df), index=df.index)
    shore = pd.concat([pd.to_numeric(dist.map(lambda d: d.get("start_distance_from_shore_km")), errors="coerce"),
                       pd.to_numeric(dist.map(lambda d: d.get("end_distance_from_shore_km")), errors="coerce")], axis=1)
    df["shore_max"] = shore.max(axis=1)

    reg_ = df["regions"].map(parse_nested) if "regions" in df.columns else pd.Series([{}] * len(df), index=df.index)
    has = lambda *keys: reg_.map(lambda d: any(bool(d.get(k)) for k in keys))  # noqa: E731
    df["in_mpa"] = has("mpa")
    df["in_mpa_no_take"] = has("mpa_no_take", "mpa_no_take_partial")
    df["in_eez12nm"] = has("eez_12_nm")
    df["in_high_seas"] = has("high_seas")

    df["start_day"] = _day(df["start_ts"])
    df["end_day"] = _day(df["end_ts"])
    primary = clean_id(df["vessel"].map(parse_nested).map(lambda v: v.get("id")))

    if prefix == "encounter":
        other = clean_id(payload.map(lambda d: (d.get("vessel") or {}).get("id") if isinstance(d.get("vessel"), dict) else None))
        if "other_vessel_id" in df.columns:
            other = other.fillna(clean_id(df["other_vessel_id"]))
        # Each physical encounter is recorded once per participant: key on the sorted pair + times.
        pair = pd.Series([("|".join(sorted([a, b])) if pd.notna(a) and pd.notna(b) else None)
                          for a, b in zip(primary, other)], index=df.index, dtype="string")
        solo = "solo:" + df.index.astype(str)
        stamp = "@" + df["start_ts"].astype(str) + "@" + df["end_ts"].astype(str)
        df["event_key"] = (pair + stamp.astype("string")).fillna(pd.Series(solo, index=df.index, dtype="string"))
    else:
        ids = clean_id(df["id"]) if "id" in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
        df["event_key"] = ids.fillna(pd.Series(f"{prefix}:" + df.index.astype(str), index=df.index))

    base_cols = [c for c in LONG_COLS if c != "vessel_id"] + list(spec["fields"])
    rows = [df.assign(vessel_id=primary)[["vessel_id"] + base_cols]]
    if prefix == "encounter":
        rows.append(df.assign(vessel_id=other)[["vessel_id"] + base_cols])
    long = pd.concat(rows, ignore_index=True)
    long = long[long["vessel_id"].notna()].drop_duplicates(["vessel_id", "event_key"]).reset_index(drop=True)
    long["vessel_id"] = long["vessel_id"].astype("string")
    long["event_key"] = long["event_key"].astype("string")
    return long, stats


def aggregate_events(long: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if long.empty:
        return pd.DataFrame(columns=list(EVENT_AGGS[prefix])).rename_axis("vessel_id")
    return long.groupby("vessel_id").agg(**EVENT_AGGS[prefix])


def build_context_features(long_events: dict) -> pd.DataFrame:
    """Counts of distinct events that fall in MPAs / 12 nm zone / high seas, over all event types."""
    frames = []
    for prefix, ev in long_events.items():
        if ev.empty:
            continue
        x = ev[["vessel_id", "event_key", "in_mpa", "in_mpa_no_take", "in_eez12nm", "in_high_seas"]].copy()
        x["event_key"] = prefix + ":" + x["event_key"].astype(str)
        frames.append(x)
    names = {"in_mpa": "context_mpa_event_count", "in_mpa_no_take": "context_mpa_no_take_event_count",
             "in_eez12nm": "context_eez12nm_event_count", "in_high_seas": "context_high_seas_event_count"}
    if not frames:
        return pd.DataFrame(columns=list(names.values())).rename_axis("vessel_id")
    allev = pd.concat(frames, ignore_index=True)
    parts = []
    for col, name in names.items():
        sub = allev[allev[col].astype(bool)]
        parts.append(sub.groupby("vessel_id")["event_key"].nunique().rename(name))
    return pd.concat(parts, axis=1)


# ---------------------------------------------------------------------------
# SAR association features
# ---------------------------------------------------------------------------

SAR_REQUIRED = ["sar_record_id", "ais_record_id", "distance_km", "match_method", "match_status",
                "sar_date", "sar_vessel_id", "ais_vessel_id"]
SAR_COLS = reg.GROUP_FEATURES["sar"]


def build_sar_features(matches: pd.DataFrame):
    """Returns (vessel-indexed features, SAR records with a vessel id, stats)."""
    missing = [c for c in SAR_REQUIRED if c not in matches.columns]
    if missing:
        raise ValueError(f"SAR match table is missing required columns: {missing}")
    empty_records = pd.DataFrame(columns=["sar_record_id", "sar_vessel_id", "sar_day"])
    stats = {"sar_rows_input": int(len(matches))}
    if matches.empty:
        stats.update(sar_unmatched_same_id_vessels_not_in_ais=0)
        return pd.DataFrame(columns=SAR_COLS).rename_axis("vessel_id"), empty_records, stats

    m = matches.copy()
    m["sar_record_id"] = m["sar_record_id"].astype("string")
    m["ais_record_id"] = m["ais_record_id"].astype("string")
    m["match_method"] = m["match_method"].astype("string").str.strip().str.lower()
    m["match_status"] = m["match_status"].astype("string").str.strip().str.lower()
    m["sar_vessel_id"] = clean_id(m["sar_vessel_id"])
    m["ais_vessel_id"] = clean_id(m["ais_vessel_id"])
    m["distance_km"] = pd.to_numeric(m["distance_km"], errors="coerce")
    m.loc[m["distance_km"] < 0, "distance_km"] = np.nan   # -1 sentinel on unmatched rows

    matched = m[(m["match_status"] == "matched") & m["ais_vessel_id"].notna()]
    same = matched[matched["match_method"] == "same_vessel_id"].drop_duplicates(["sar_record_id", "ais_record_id"])
    spat = matched[matched["match_method"] == "spatiotemporal"].drop_duplicates(["sar_record_id", "ais_record_id"]).copy()

    f_same = same.groupby("ais_vessel_id").agg(
        sar_same_id_record_count=("sar_record_id", "nunique"),
        sar_same_id_distance_km_max=("distance_km", "max"),
        sar_same_id_distance_km_mean=("distance_km", "mean"))
    spat["_w"] = 1.0 / spat.groupby("sar_record_id")["ais_record_id"].transform("nunique")
    f_spat = spat.groupby("ais_vessel_id").agg(
        sar_spatial_candidate_record_count=("sar_record_id", "nunique"),
        sar_spatial_weighted_count=("_w", "sum"),
        sar_spatial_distance_km_mean=("distance_km", "mean"))
    unm = m[(m["match_status"] == "unmatched") & (m["match_method"] == "same_vessel_id") & m["sar_vessel_id"].notna()]
    f_unm = unm.groupby("sar_vessel_id")["sar_record_id"].nunique().rename("sar_unmatched_same_id_count")

    feats = pd.concat([f_same, f_unm, f_spat], axis=1).rename_axis("vessel_id")
    for c in SAR_COLS:
        if c not in feats.columns:
            feats[c] = np.nan
    stats["sar_unmatched_same_id_vessels"] = int(f_unm.index.nunique())

    rec = (m[m["sar_vessel_id"].notna()][["sar_record_id", "sar_vessel_id", "sar_date"]]
           .drop_duplicates("sar_record_id").copy())
    rec["sar_day"] = pd.to_datetime(rec["sar_date"].astype("string").str[:10], errors="coerce")
    rec = rec.dropna(subset=["sar_day"]).drop(columns=["sar_date"])
    return feats[SAR_COLS], rec, stats


def count_sar_in_events(sar_records: pd.DataFrame, long_events: pd.DataFrame) -> pd.Series:
    """Distinct SAR records dated (inclusive) inside an event interval of the same vessel."""
    if sar_records.empty or long_events.empty:
        return pd.Series(dtype=float)
    ev = long_events[["vessel_id", "start_day", "end_day"]]
    mrg = sar_records.merge(ev, left_on="sar_vessel_id", right_on="vessel_id")
    mrg = mrg[(mrg["sar_day"] >= mrg["start_day"]) & (mrg["sar_day"] <= mrg["end_day"])]
    return mrg.groupby("sar_vessel_id")["sar_record_id"].nunique()


# ---------------------------------------------------------------------------
# Assembly, validation, quality report
# ---------------------------------------------------------------------------


def assemble_features(ais: pd.DataFrame, events: dict, matches: pd.DataFrame,
                      window_start: str = config.WINDOW_START, window_end: str = config.WINDOW_END):
    """Pure function: raw tables in, (vessel feature table, stats) out."""
    ais_f, stats = build_ais_features(ais)
    features = ais_f.set_index("vessel_id")
    universe = set(features.index)

    long = {}
    for prefix in EVENT_SPECS:
        if prefix not in events:
            raise ValueError(f"events dict is missing '{prefix}'")
        long[prefix], s = prepare_events(events[prefix], prefix, window_start, window_end)
        stats.update(s)
        stats[f"{prefix}_event_vessels_not_in_ais"] = int(len(set(long[prefix]["vessel_id"]) - universe))
        features = features.join(aggregate_events(long[prefix], prefix))
    features = features.join(build_context_features(long))

    sar_f, sar_records, s = build_sar_features(matches)
    stats.update(s)
    unm_ids = set(sar_f.index[sar_f["sar_unmatched_same_id_count"].fillna(0) > 0]) if len(sar_f) else set()
    stats["sar_unmatched_same_id_vessels_not_in_ais"] = int(len(unm_ids - universe))
    features = features.join(sar_f)

    # Zero-fill counts / rates (absence of records means zero); other summaries stay NaN.
    for c in features.columns:
        if c.endswith("_count") or c.startswith("context_") or c == "sar_spatial_weighted_count":
            if c in reg.FEATURE_NAMES:
                features[c] = features[c].fillna(0)
    for prefix in EVENT_SPECS:
        features[f"{prefix}_events_per_active_day"] = (
            features[f"{prefix}_event_count"].fillna(0) / features["ais_active_days"])

    has_gap = features["gap_event_count"] > 0
    has_loit = features["loiter_event_count"] > 0
    has_enc = features["encounter_event_count"] > 0
    has_same = features["sar_same_id_record_count"] > 0
    has_unm = features["sar_unmatched_same_id_count"] > 0
    features["interaction_gap_x_loiter"] = (has_gap & has_loit).astype(int)
    features["interaction_gap_x_sar_same_id"] = (has_gap & has_same).astype(int)
    features["interaction_loiter_x_sar_same_id"] = (has_loit & has_same).astype(int)
    features["interaction_sar_during_gap_count"] = (
        count_sar_in_events(sar_records, long["gap"]).reindex(features.index).fillna(0).astype(int))
    features["interaction_sar_during_loiter_count"] = (
        count_sar_in_events(sar_records, long["loiter"]).reindex(features.index).fillna(0).astype(int))
    features["interaction_evidence_type_count"] = (
        has_gap.astype(int) + has_loit.astype(int) + has_enc.astype(int) + has_same.astype(int) + has_unm.astype(int))

    features = features.sort_index()
    ordered = reg.METADATA_COLUMNS + reg.FEATURE_NAMES
    absent = [c for c in ordered if c not in features.columns]
    if absent:
        raise RuntimeError(f"Features declared in registry but not produced: {absent}")
    out = features[ordered].reset_index()
    stats["vessel_count"] = int(len(out))
    return out, stats


def validate_features(features: pd.DataFrame) -> None:
    if features["vessel_id"].isna().any():
        raise ValueError("Feature table contains null vessel_id values.")
    if features["vessel_id"].duplicated().any():
        raise ValueError(f"Feature table contains {int(features['vessel_id'].duplicated().sum())} duplicate vessel_id rows.")
    X = features[reg.FEATURE_NAMES].apply(pd.to_numeric, errors="coerce").astype(float)
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Feature table contains infinite values.")
    negative = [c for c in X.columns if (X[c] < 0).any()]
    if negative:
        raise ValueError(f"Features with negative values (not expected): {negative}")


def quality_report(features: pd.DataFrame, threshold: float = config.HIGH_CORRELATION):
    """Per-feature quality table, constant-feature list and highly correlated pairs."""
    X = features[reg.FEATURE_NAMES].apply(pd.to_numeric, errors="coerce").astype(float)
    group_of = {f.name: f.group for f in reg.FEATURES}
    rows = []
    for c in X.columns:
        s = X[c]
        rows.append({"feature": c, "group": group_of[c], "missing_rate": float(s.isna().mean()),
                     "zero_rate": float((s == 0).mean()), "n_unique": int(s.nunique(dropna=True)),
                     "min": s.min(), "median": s.median(), "max": s.max(),
                     "constant": bool(s.nunique(dropna=True) <= 1)})
    report = pd.DataFrame(rows)
    constants = report.loc[report["constant"], "feature"].tolist()
    varying = X.loc[:, [c for c in X.columns if c not in constants]]
    pairs = []
    if varying.shape[1] > 1 and len(varying) > 2:
        corr = varying.corr()
        cols = list(corr.columns)
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                r = corr.loc[a, b]
                if pd.notna(r) and abs(r) >= threshold:
                    pairs.append({"feature_a": a, "feature_b": b, "pearson_r": float(r)})
    return report, constants, pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"])


def build_ablation_sets(constants) -> dict:
    """Model A-D feature lists from registry groups, constant columns removed."""
    drop = set(constants)
    sets = {m: [f for f in reg.model_features(m) if f not in drop] for m in reg.MODEL_GROUPS}
    order = ["A", "B", "C", "D"]
    for lo, hi in zip(order, order[1:]):
        if not set(sets[lo]) <= set(sets[hi]):
            raise RuntimeError(f"Model {lo} features are not a subset of Model {hi}")
    return sets


# ---------------------------------------------------------------------------
# I/O (not unit-tested; thin wrappers around pandas/pyarrow)
# ---------------------------------------------------------------------------

AIS_LOAD_COLS = AIS_REQUIRED + AIS_ATTRS
EVENT_LOAD_COLS = ["id", "start", "end", "vessel", "regions", "distances", "gap", "loitering",
                   "fishing", "encounter", "other_vessel_id"]
SAR_LOAD_COLS = SAR_REQUIRED


def read_parquet_folder(folder: Path, columns) -> pd.DataFrame:
    import pyarrow.parquet as pq
    files = sorted(Path(folder).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files in {folder}")
    frames = []
    for f in files:
        names = set(pq.read_schema(f).names)
        frame = pd.read_parquet(f, columns=[c for c in columns if c in names])
        if len(frame):
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(columns))


def main() -> None:
    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    print("Loading AIS presence ...")
    ais = read_parquet_folder(config.AIS_DIR, AIS_LOAD_COLS)
    print(f"  {len(ais):,} rows")
    events = {}
    for prefix, folder in config.EVENT_DIRS.items():
        print(f"Loading {prefix} events ...")
        events[prefix] = read_parquet_folder(folder, EVENT_LOAD_COLS)
        print(f"  {len(events[prefix]):,} rows")
    print("Loading SAR matches ...")
    matches = pd.read_parquet(config.SAR_MATCH_PATH, columns=SAR_LOAD_COLS)
    print(f"  {len(matches):,} rows")

    print("Building features ...")
    features, stats = assemble_features(ais, events, matches)
    validate_features(features)
    report, constants, corr_pairs = quality_report(features)
    ablation = build_ablation_sets(constants)

    features.to_parquet(config.OUTPUT / "vessel_features.parquet", index=False)
    report.to_csv(config.OUTPUT / "feature_quality_report.csv", index=False)
    corr_pairs.to_csv(config.OUTPUT / "feature_high_correlation_pairs.csv", index=False)
    pd.DataFrame([f.__dict__ for f in reg.FEATURES]).to_csv(config.OUTPUT / "feature_specification.csv", index=False)
    (config.OUTPUT / "ablation_feature_sets.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "study_window": [config.WINDOW_START, config.WINDOW_END],
        "unit_of_analysis": "vessel (whole study window)",
        "ais_representation": "vessel-day-cell presence on a 0.1 degree grid; not position messages",
        "dedup_policy": "rows sharing vessel/day/lat/lon are collapsed keeping the maximum hours",
        "modality_assumption": "Model D 'contextual' = loitering, fishing, encounter, region context and interactions; "
                               "Model B 'AIS gaps' = GFW gap events plus gaps derived from missing AIS dates.",
        "constant_features_removed": constants,
        "metadata_columns_not_for_modelling": reg.METADATA_COLUMNS,
        "excluded_source_fields": reg.EXCLUDED_FIELDS,
        "stats": stats,
        "ablation_feature_counts": {k: len(v) for k, v in ablation.items()},
    }
    (config.OUTPUT / "feature_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    print(f"\nVessels: {len(features):,} | model features: {len(reg.FEATURE_NAMES)}")
    print("Constant features removed:", constants or "none")
    print("Highly correlated pairs:", len(corr_pairs))
    print("Ablation feature counts:", {k: len(v) for k, v in ablation.items()})
    print("Key stats:", {k: v for k, v in stats.items() if "not_in_ais" in k or "conflicting" in k or "over_24h" in k})
    print(f"Saved to {config.OUTPUT}")


if __name__ == "__main__":
    main()
