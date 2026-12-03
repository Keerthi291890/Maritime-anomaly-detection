"""Build the dashboard's spatial layer from the AIS-presence metadata (0.1-degree vessel-day-cell presence,
NOT trajectories), and verify it against Member 2's AI table.
Run from the repo root:
    python src/member3/build_vessel_presence.py <hpc_data_dir> <ai_parquet> <out_dir>
Outputs (out_dir): vessel_presence_cells.parquet, vessel_presence_summary.parquet, presence_coverage.json
Needs: pandas, pyarrow."""
import sys, glob, json, os
import pandas as pd

COLS = ["vessel_id", "date", "lat", "lon", "region", "h3_cell"]

def build(ais: pd.DataFrame):
    ais = ais[COLS].dropna(subset=["vessel_id", "lat", "lon"]).copy()
    cells = (ais.groupby(["vessel_id", "region", "h3_cell", "lat", "lon"], as_index=False)
                .agg(n_days=("date", "nunique"), first_date=("date", "min"), last_date=("date", "max")))
    summ = (ais.groupby("vessel_id")
               .agg(presence_records=("date", "size"), active_days=("date", "nunique"),
                    unique_cells=("h3_cell", "nunique"), n_regions=("region", "nunique"))
               .reset_index())
    return cells, summ

def main(data_dir, ai_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(f"{data_dir}/stage4_input/ais_presence/*_metadata.parquet"))
    assert len(files) == 4, f"expected 4 AIS metadata files, found {len(files)}"
    ais = pd.concat([pd.read_parquet(f, columns=COLS) for f in files], ignore_index=True)
    print(f"AIS presence records read: {len(ais):,}")
    cells, summ = build(ais)
    cells.to_parquet(f"{out_dir}/vessel_presence_cells.parquet", index=False)
    summ.to_parquet(f"{out_dir}/vessel_presence_summary.parquet", index=False)

    ai = (pd.read_parquet(ai_path, columns=["vessel_id", "primary_region", "ais_active_days", "ais_unique_cells"])
            .drop_duplicates("vessel_id"))
    m = ai.merge(summ, on="vessel_id", how="left")
    has = m.presence_records.notna()
    both = m[has]
    rep = {
        "ais_presence_records": int(len(ais)),
        "presence_cells_rows": int(len(cells)),
        "ai_vessels": int(len(ai)),
        "ai_vessels_with_presence": int(has.sum()),
        "ai_vessels_without_presence": int((~has).sum()),
        "presence_vessels_not_in_ai": int((~summ.vessel_id.isin(ai.vessel_id)).sum()),
        "active_days_equal_feature": int((both.active_days == both.ais_active_days).sum()),
        "unique_cells_equal_feature": int((both.unique_cells == both.ais_unique_cells).sum()),
        "vessels_in_more_than_one_region": int((summ.n_regions > 1).sum()),
    }
    json.dump(rep, open(f"{out_dir}/presence_coverage.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))
    print("\nInterpretation: *_without_presence vessels must be shown as 'no spatial record' in the dashboard;"
          "\nactive_days/unique_cells *_equal_feature compare presence-derived values with Member 2's features (report any gap, do not hide it).")

if __name__ == "__main__":
    main(*sys.argv[1:4])
