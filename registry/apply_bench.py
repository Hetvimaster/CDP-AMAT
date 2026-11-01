"""
registry/apply_bench.py

Write bench data parsed from PDFs (data/parsed/year=Y/*.json) into data/registry.duckdb.
Only judgments with bench status 'ok' get a bench; everything else stays UNKNOWN.

Usage:  python registry/apply_bench.py --years 2018 [--mark-tier2]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

DB_PATH = "data/registry.duckdb"
CONSTITUTION_MIN = 5   # ASSUMPTION: Constitution Bench = 5 or more judges. Confirm against the brief.


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--mark-tier2", action="store_true", help="also set in_tier2 = TRUE for these judgments")
    args = ap.parse_args()

    rows = []
    for y in args.years:
        for f in sorted(Path(f"data/parsed/year={y}").glob("*.json")):
            d = json.loads(f.read_text())
            b = d.get("bench") or {}
            ok = b.get("status") == "ok" and b.get("bench_size")
            rows.append({
                "authority_id": d["authority_id"],
                "judges": b["judges"] if ok else None,
                "bench_size": int(b["bench_size"]) if ok else None,
                "bench_size_known": bool(ok),
                "bench_size_source": b.get("source") if ok else None,
                "is_constitution_bench": (int(b["bench_size"]) >= CONSTITUTION_MIN) if ok else None,
            })
    upd = pd.DataFrame(rows)
    print(f"parsed judgments read: {len(upd):,} | bench ok: {int(upd['bench_size_known'].sum()):,}")

    db = duckdb.connect(DB_PATH)
    in_reg = set(r[0] for r in db.execute("SELECT authority_id FROM authority_registry").fetchall())
    missing = upd[~upd["authority_id"].isin(in_reg)]
    if len(missing):
        print(f"not in registry (e.g. dropped duplicate listings): {len(missing)} -> {missing['authority_id'].tolist()[:5]}")
    upd = upd[upd["authority_id"].isin(in_reg)]

    db.register("upd", upd)
    db.execute("""
        UPDATE authority_registry AS r SET
            judges = CAST(u.judges AS VARCHAR[]),
            bench_size = u.bench_size,
            bench_size_known = u.bench_size_known,
            bench_size_source = u.bench_size_source,
            is_constitution_bench = u.is_constitution_bench
        FROM upd AS u WHERE r.authority_id = u.authority_id
    """)
    if args.mark_tier2:
        db.execute("UPDATE authority_registry SET in_tier2 = TRUE WHERE authority_id IN (SELECT authority_id FROM upd)")

    print("\nregistry after update, by bench_size_known / bench_size:")
    print(db.execute("""
        SELECT bench_size_known, bench_size, count(*) AS n FROM authority_registry
        WHERE authority_id IN (SELECT authority_id FROM upd) GROUP BY 1, 2 ORDER BY 1, 2""").fetchdf().to_string(index=False))
    print("\nconstitution benches in this update:")
    print(db.execute("""
        SELECT authority_id, bench_size, left(title, 55) AS title FROM authority_registry
        WHERE is_constitution_bench AND authority_id IN (SELECT authority_id FROM upd) ORDER BY authority_id""")
        .fetchdf().to_string(index=False))
    print("\nregistry totals:", db.execute("""
        SELECT count(*) AS rows, count(*) FILTER (WHERE bench_size_known) AS bench_known FROM authority_registry""").fetchone())


if __name__ == "__main__":
    main()