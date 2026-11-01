"""
ingest/01_count_metadata.py

L0 - Subset selection helper.
Counts judgments per year and the spread of (rough) bench sizes from the
Tier 1 metadata parquet, then ranks contiguous year windows so you can pick
the Tier 2 slice. Writes CSVs to ingest/reports/.

NOTE: bench size here is a ROUGH estimate (count of names in the `judge`
field). The real, hand-verified bench parsing is L2 (registry/). This is only
good enough to choose a slice.

Usage:
    python ingest/01_count_metadata.py
    python ingest/01_count_metadata.py --window 3 --meta-dir data/metadata/parquet
"""
import argparse
import re
from pathlib import Path

import duckdb
import pandas as pd

BENCH_BUCKETS = ["1", "2", "3", "4", "5", "6", "7+"]


def estimate_bench(judge) -> int | None:
    """Rough bench size: number of non-empty name chunks in the judge field."""
    if judge is None or (isinstance(judge, float) and pd.isna(judge)):
        return None
    parts = [p.strip() for p in re.split(r",|;|&|\||\band\b", str(judge)) if p.strip()]
    return len(parts) or None


def bucket(n) -> str | None:
    if n is None or pd.isna(n):
        return None
    n = int(n)
    return "7+" if n >= 7 else str(n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", default="data/metadata/parquet")
    ap.add_argument("--window", type=int, default=3, help="contiguous years per candidate slice")
    ap.add_argument("--out-dir", default="ingest/reports")
    args = ap.parse_args()

    glob = f"{args.meta_dir}/year=*/metadata.parquet"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(
        f"""
        CREATE VIEW meta AS
        SELECT *, CAST(regexp_extract(filename, 'year=(\\d+)', 1) AS INTEGER) AS part_year
        FROM read_parquet('{glob}', filename=true, union_by_name=true)
        """
    )

    # 1) Schema + a few raw judge values, so we can confirm the field format.
    print("=== COLUMNS ===")
    print(con.execute("DESCRIBE meta").fetchdf()[["column_name", "column_type"]].to_string(index=False))

    if "judge" not in {r[0] for r in con.execute("DESCRIBE meta").fetchall()}:
        raise SystemExit("No 'judge' column found - paste the COLUMNS list above and I'll adapt the script.")

    print("\n=== SAMPLE judge VALUES ===")
    for (j,) in con.execute("SELECT judge FROM meta WHERE judge IS NOT NULL USING SAMPLE 8 ROWS").fetchall():
        print(" -", j)

    # 2) Pull what we need and compute rough bench size in pandas.
    df = con.execute("SELECT part_year AS year, judge FROM meta").fetchdf()
    df["bench_est"] = df["judge"].map(estimate_bench)
    df["bench_bucket"] = df["bench_est"].map(bucket)

    print(f"\nTotal judgments in metadata: {len(df):,}")
    print(f"Missing/unparseable judge field: {df['bench_est'].isna().sum():,}")

    # 3) Judgments per year
    per_year = df.groupby("year").size().rename("judgments").reset_index()
    per_year.to_csv(out / "judgments_per_year.csv", index=False)
    print("\n=== JUDGMENTS PER YEAR (first/last 5) ===")
    print(pd.concat([per_year.head(5), per_year.tail(5)]).to_string(index=False))

    # 4) Bench-size spread overall and per year
    overall = (
        df["bench_bucket"].value_counts().reindex(BENCH_BUCKETS).fillna(0).astype(int)
        .rename("judgments").reset_index().rename(columns={"index": "bench_est", "bench_bucket": "bench_est"})
    )
    overall.to_csv(out / "bench_spread_overall.csv", index=False)
    print("\n=== ROUGH BENCH-SIZE SPREAD (all years) ===")
    print(overall.to_string(index=False))

    pivot = (
        df.pivot_table(index="year", columns="bench_bucket", values="judge", aggfunc="size", fill_value=0)
        .reindex(columns=BENCH_BUCKETS, fill_value=0)
    )
    pivot.to_csv(out / "bench_by_year.csv")

    # 5) Rank contiguous windows: size, and whether it has any 5+ bench (rule 8 coverage)
    years = sorted(per_year["year"].tolist())
    counts = per_year.set_index("year")["judgments"]
    rows = []
    for i in range(len(years) - args.window + 1):
        w = years[i : i + args.window]
        if w[-1] - w[0] != args.window - 1:  # skip gaps
            continue
        sub = pivot.loc[w]
        rows.append(
            {
                "years": f"{w[0]}-{w[-1]}",
                "judgments": int(counts.loc[w].sum()),
                "bench_5plus": int(sub[["5", "6", "7+"]].sum().sum()),
                "bench_1_2": int(sub[["1", "2"]].sum().sum()),
                "bench_3_4": int(sub[["3", "4"]].sum().sum()),
            }
        )
    win = pd.DataFrame(rows)
    win.to_csv(out / f"windows_{args.window}y.csv", index=False)
    print(f"\n=== CANDIDATE {args.window}-YEAR WINDOWS: smallest 10 that still contain a 5+ bench ===")
    cand = win[win["bench_5plus"] > 0].sort_values("judgments").head(10)
    print(cand.to_string(index=False) if len(cand) else "None contain a 5+ bench - test rule 8 with hand-made registry cases.")

    print(f"\nCSVs written to {out}/")


if __name__ == "__main__":
    main()