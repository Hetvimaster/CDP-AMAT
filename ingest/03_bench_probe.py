"""
ingest/03_bench_probe.py

Run registry.bench_parser over every PDF of one year and report:
  - parse status counts, bench-size distribution
  - agreement with the metadata `judge` field (sanity check)
  - sample failures with their raw page-1 text

Usage:
    python ingest/03_bench_probe.py --year 2018
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd
import pymupdf

from registry.bench_parser import parse_bench


def name_key(s: str) -> str:
    return re.sub(r"[^A-Z]", "", str(s).upper())

def surname_key(s: str) -> str:
    words = re.findall(r"[A-Z]{3,}", str(s).upper())
    return words[-1] if words else ""
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--meta-dir", default="data/metadata/parquet")
    ap.add_argument("--show-failures", type=int, default=5)
    args = ap.parse_args()

    root = Path(args.raw_dir) / f"year={args.year}" / "english"
    meta = duckdb.connect().execute(
        f"SELECT nc_display, path, judge FROM read_parquet('{args.meta_dir}/year={args.year}/metadata.parquet')"
    ).fetchdf()

    rows, failures = [], []
    for r in meta.itertuples():
        pdf = root / f"{r.path}_EN.pdf"
        if not pdf.exists():
            rows.append(dict(nc=r.nc_display, status="missing_pdf"))
            continue
        with pymupdf.open(pdf) as doc:
            page1 = doc[0].get_text()
        res = parse_bench(page1)
        meta_keys = {surname_key(x) for x in str(r.judge).split(",")} - {""}
        parsed_keys = {surname_key(j) for j in res.judges} - {""}
        rows.append(
            dict(
                nc=r.nc_display, status=res.status, bench_size=res.bench_size,
                judges=" | ".join(res.judges), raw=res.raw,
                meta_judge=r.judge,
                meta_overlap=bool(meta_keys & parsed_keys) if res.judges else None,
            )
        )
        if res.status != "ok":
            failures.append((r.nc_display, page1))

    df = pd.DataFrame(rows)
    out = Path("data/interim")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"bench_probe_{args.year}.csv", index=False)

    print(f"\n=== {args.year}: {len(df)} judgments ===")
    print(df["status"].value_counts().to_string())
    ok = df[df["status"] == "ok"]
    print("\nbench_size distribution (parsed):")
    print(ok["bench_size"].value_counts().sort_index().to_string())
    print(f"\nmetadata judge name appears in parsed bench: {ok['meta_overlap'].mean():.1%}")
    disagree = ok[ok["meta_overlap"] == False]
    print(f"disagreements: {len(disagree)}")
    print(disagree[["nc", "meta_judge", "judges"]].head(5).to_string(index=False))

    print(f"\n=== {min(args.show_failures, len(failures))} FAILURES (page-1 text, first 700 chars) ===")
    for nc, page1 in failures[: args.show_failures]:
        print("\n---", nc)
        print(re.sub(r"\n(?:[A-H]\n)+", "\n", page1)[:700])


if __name__ == "__main__":
    main()