"""
registry/build_tier1.py

Tier 1 registry: one row per judgment from the metadata parquet.
  - dedupes the 5,181 duplicated paths (same judgment listed under two folders)
  - decision_date is dd-mm-YYYY in the metadata
  - bench is UNKNOWN here; Tier 2 parsing fills it in later
  - writes data/interim/nc_display_collisions.csv (INSC ids shared by different paths)

Usage:  python registry/build_tier1.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

from shared.schemas import COURT_RANK, REGISTRY_DDL, Authority, CourtLevel

META_GLOB = "data/metadata/parquet/year=*/metadata.parquet"
DB_PATH = "data/registry.duckdb"

DEDUPED_SQL = f"""
WITH m AS (
    SELECT *,
           TRY_CAST(regexp_extract(filename, 'year=(\\d+)', 1) AS INTEGER) AS part_year,
           TRY_STRPTIME(decision_date, '%d-%m-%Y')::DATE AS dd
    FROM read_parquet('{META_GLOB}', filename=true, union_by_name=true)
)
SELECT * EXCLUDE (rn) FROM (
    SELECT *, row_number() OVER (
        PARTITION BY path
        ORDER BY (year(dd) = part_year) DESC, part_year
    ) AS rn
    FROM m
) WHERE rn = 1
"""


def clean(v) -> str | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    v = str(v).strip()
    return v or None


def main() -> None:
    Path("data/interim").mkdir(parents=True, exist_ok=True)
    src = duckdb.connect()
    df = src.execute(DEDUPED_SQL).fetchdf()
    raw_rows = src.execute(f"SELECT count(*) FROM read_parquet('{META_GLOB}', union_by_name=true)").fetchone()[0]
    print(f"metadata rows: {raw_rows:,} -> unique paths: {len(df):,}")

    # Same judgment listed under two different paths (e.g. 2018_11_154_165 / 2018_11_155_165):
    # same title + decision_date + INSC id + same LAST page number in the path.
    df["_nc"] = df["nc_display"].map(clean)
    df["_end"] = df["path"].str.rsplit("_", n=1).str[-1]
    df["_start"] = pd.to_numeric(df["path"].str.split("_").str[-2], errors="coerce")
    cand = df[df["_nc"].notna()].copy()
    cand["_grp"] = cand.groupby(["title", "decision_date", "_nc", "_end"]).ngroup()
    cand = cand[cand.groupby("_grp")["path"].transform("nunique") > 1].sort_values(["_grp", "_start", "path"])
    cand["canonical_path"] = cand.groupby("_grp")["path"].transform("first")
    dups = cand[cand["path"] != cand["canonical_path"]]
    dups[["path", "canonical_path", "title", "decision_date", "nc_display", "citation"]].to_csv(
        "data/interim/duplicate_paths.csv", index=False)
    extra_cites: dict[str, list[str]] = {}
    for d in dups.itertuples():
        if clean(d.citation):
            extra_cites.setdefault(d.canonical_path, []).append(clean(d.citation))
    df = df[~df["path"].isin(set(dups["path"]))].reset_index(drop=True)
    print(f"duplicate listings removed: {len(dups)} -> unique judgments: {len(df):,} (-> data/interim/duplicate_paths.csv)")
    # INSC ids shared by different judgments (kept as aliases; flagged for L3)
    coll = (
        df[df["nc_display"].map(clean).notna()]
        .groupby("nc_display")["path"].nunique()
        .loc[lambda s: s > 1].index
    )
    df[df["nc_display"].isin(coll)].sort_values("nc_display")[
        ["nc_display", "path", "decision_date", "title"]
    ].to_csv("data/interim/nc_display_collisions.csv", index=False)
    print(f"INSC ids shared by different judgments: {len(coll)} (-> data/interim/nc_display_collisions.csv)")

    records = []
    for r in df.itertuples():
        forms = []
        for c in (clean(r.citation), clean(r.nc_display), *extra_cites.get(r.path, [])):
            if c and c not in forms:
                forms.append(c)
        a = Authority(
            authority_id=r.path,
            title=clean(r.title) or r.path,
            nc_display=clean(r.nc_display),
            citation_forms=forms,
            court=CourtLevel.SUPREME_COURT,       # dataset = Supreme Court judgments
            court_name=clean(r.court),
            court_rank=COURT_RANK[CourtLevel.SUPREME_COURT],
            decision_date=r.dd.date() if pd.notna(r.dd) else None,
        )
        records.append(a.model_dump(mode="json"))
    reg = pd.DataFrame(records)

    db = duckdb.connect(DB_PATH)
    db.execute("DROP TABLE IF EXISTS authority_registry")
    db.execute(REGISTRY_DDL)
    db.execute("INSERT INTO authority_registry BY NAME SELECT * FROM reg")
    n = db.execute("SELECT count(*) FROM authority_registry").fetchone()[0]
    print(f"authority_registry rows written: {n:,} -> {DB_PATH}")

    # Quick facts for slice selection
    print("\nno nc_display:", db.execute("SELECT count(*) FROM authority_registry WHERE nc_display IS NULL").fetchone()[0])
    print("\ncourt_name values (top 10):")
    print(db.execute("SELECT court_name, count(*) n FROM authority_registry GROUP BY 1 ORDER BY 2 DESC LIMIT 10").fetchdf().to_string(index=False))
    per_year = db.execute("SELECT year, count(*) AS judgments FROM authority_registry GROUP BY 1 ORDER BY 1").fetchdf()
    per_year.to_csv("ingest/reports/judgments_per_year_deduped.csv", index=False)
    print("\njudgments per decision year (1990+):")
    print(per_year[per_year.year >= 1990].to_string(index=False))


if __name__ == "__main__":
    main()