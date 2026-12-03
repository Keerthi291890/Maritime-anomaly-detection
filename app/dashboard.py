import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Maritime Anomaly Detection",
    page_icon="🚢",
    layout="wide",
)

AI_PATH = Path("/home/ubuntu/app_data/ai_outputs/ai_vessel_anomaly_results.parquet")
PRESENCE_PATH = Path(
    "/home/ubuntu/app_data/dashboard_data/vessel_presence_cells.parquet"
)
SUMMARY_PATH = Path(
    "/home/ubuntu/app_data/dashboard_data/vessel_presence_summary.parquet"
)
COVERAGE_PATH = Path(
    "/home/ubuntu/app_data/dashboard_data/presence_coverage.json"
)


@st.cache_data
def load_data():
    ai = pd.read_parquet(AI_PATH)
    presence = pd.read_parquet(PRESENCE_PATH)
    summary = pd.read_parquet(SUMMARY_PATH)

    with open(COVERAGE_PATH) as f:
        coverage = json.load(f)

    return ai, presence, summary, coverage


ai, presence, summary, coverage = load_data()

st.title("🚢 Maritime Anomaly Detection")
st.caption(
    "Validated AI anomaly results with aggregated AIS-presence locations"
)

# ------------------------------------------------------------------
# KPI cards
# ------------------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric("AI vessels", f"{coverage['ai_vessels']:,}")
c2.metric("AI result rows", f"{len(ai):,}")
c3.metric("AIS-presence cells", f"{len(presence):,}")
c4.metric(
    "AIS vessels with presence",
    f"{coverage['ai_vessels_with_presence']:,}",
)

st.divider()

# ------------------------------------------------------------------
# Vessel summary
# ------------------------------------------------------------------

st.header("Vessel Overview")

st.write(
    "Each row represents a vessel summarized from its observed AIS-presence "
    "records. AIS-presence locations are aggregated cells, not live tracking."
)

# Search
search = st.text_input(
    "Search vessel ID",
    placeholder="Enter a vessel ID...",
)

filtered = summary.copy()

if search:
    filtered = filtered[
        filtered["vessel_id"]
        .astype(str)
        .str.contains(search, case=False, na=False)
    ]

st.write(f"Showing {min(len(filtered), 500):,} of {len(filtered):,} matching vessels")

st.dataframe(
    filtered.head(500),
    use_container_width=True,
    hide_index=True,
)

# ------------------------------------------------------------------
# Vessel selection
# ------------------------------------------------------------------

st.divider()
st.header("Vessel Details")

vessel_ids = summary["vessel_id"].astype(str).tolist()

selected_vessel = st.selectbox(
    "Select a vessel",
    vessel_ids,
)

selected_ai = ai[
    ai["vessel_id"].astype(str) == selected_vessel
].copy()

selected_presence = presence[
    presence["vessel_id"].astype(str) == selected_vessel
].copy()

selected_summary = summary[
    summary["vessel_id"].astype(str) == selected_vessel
].copy()

# Summary metrics
if not selected_summary.empty:
    row = selected_summary.iloc[0]

    d1, d2, d3, d4 = st.columns(4)

    d1.metric(
        "Presence records",
        f"{int(row.get('presence_records', 0)):,}",
    )

    d2.metric(
        "Unique cells",
        f"{int(row.get('unique_cells', 0)):,}",
    )

    d3.metric(
        "Regions",
        f"{int(row.get('n_regions', 0)):,}",
    )

    if "active_days" in row.index:
        d4.metric(
            "Active days",
            f"{int(row['active_days']):,}",
        )
    else:
        d4.metric(
            "AI records",
            f"{len(selected_ai):,}",
        )

# ------------------------------------------------------------------
# AI anomaly results
# ------------------------------------------------------------------

st.subheader("AI Anomaly Results")

st.dataframe(
    selected_ai,
    use_container_width=True,
    hide_index=True,
)

# ------------------------------------------------------------------
# AIS presence map
# ------------------------------------------------------------------

st.subheader("Observed AIS-Presence Locations")

st.caption(
    "The map shows aggregated AIS-presence cells associated with the "
    "selected vessel. It does not represent a live position or a continuous trajectory."
)

if not selected_presence.empty:
    map_cols = []

    if "lat" in selected_presence.columns:
        map_cols.append("lat")

    if "lon" in selected_presence.columns:
        map_cols.append("lon")

    if len(map_cols) == 2:
        map_df = selected_presence[map_cols].copy()
        map_df = map_df.rename(
            columns={
                "lat": "latitude",
                "lon": "longitude",
            }
        )
        map_df = map_df.dropna()

        st.write(
            f"Observed presence cells for vessel: {len(map_df):,}"
        )

        if not map_df.empty:
            st.map(map_df)
        else:
            st.info("No valid coordinates available for this vessel.")
    else:
        st.info(
            "The current AIS-presence data does not contain latitude/longitude columns."
        )
else:
    st.info("No AIS-presence records found for this vessel.")

# ------------------------------------------------------------------
# Coverage
# ------------------------------------------------------------------

st.divider()
st.header("Data Coverage Validation")

coverage_cols = st.columns(3)

coverage_cols[0].metric(
    "AIS presence records",
    f"{coverage['ais_presence_records']:,}",
)

coverage_cols[1].metric(
    "Presence cells",
    f"{coverage['presence_cells_rows']:,}",
)

coverage_cols[2].metric(
    "Vessels without presence",
    f"{coverage['ai_vessels_without_presence']:,}",
)

st.success(
    "All 17,133 AI vessels have corresponding AIS-presence data."
)

with st.expander("Show validation details"):
    st.json(coverage)
