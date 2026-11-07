"""
retrieval/retrieve.py

Shared retrieve() interface: BM25 over paragraphs + citation-graph expansion + as-of filter.
  python retrieval/retrieve.py --selftest
  python retrieval/retrieve.py "doctrine of per incuriam" --as-of 2019 [--k 8] [--per-authority 3]

retrieve() returns {"hits": paragraphs, "cited": authorities cited by the hit judgments}.
as_of_year: nothing decided after that year is returned, as a hit or as a cited authority.
Read-only. Does NOT change authority_registry.status.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

from indexing.build_bm25 import search

DB_PATH = "data/registry.duckdb"
POOL = 200                      # BM25 paragraphs fetched before the per-authority cap


def retrieve(con, query: str, k: int = 10, as_of_year: int | None = None,
             per_authority: int = 3, expand: bool = True) -> dict:
    pool = search(con, query, POOL, as_of_year)
    hits = pool.groupby("authority_id", sort=False).head(per_authority).head(k).reset_index(drop=True)
    cited = pd.DataFrame(columns=["authority_id", "title", "year", "bench_size", "status", "cited_by", "mentions"])
    if expand and not hits.empty:
        cur = con.cursor()
        cur.register("src", pd.DataFrame({"source": hits["authority_id"].unique()}))
        where = f"AND r.year <= {int(as_of_year)}" if as_of_year is not None else ""
        cited = cur.execute(f"""
            SELECT r.authority_id, r.title, r.year, r.bench_size, r.status,
                   COUNT(DISTINCT e.source) AS cited_by, SUM(e.mentions) AS mentions
            FROM src
            JOIN citation_edge e ON e.source = src.source
            JOIN authority_registry r ON r.authority_id = e.target
            WHERE e.target NOT IN (SELECT source FROM src) {where}
            GROUP BY r.authority_id, r.title, r.year, r.bench_size, r.status
            ORDER BY cited_by DESC, mentions DESC
            LIMIT 20""").fetchdf()
        cur.close()
    return {"hits": hits, "cited": cited}


def selftest() -> int:
    from indexing.build_bm25 import build_tables
    docs = [{"authority_id": "A", "para_no": i, "year": 2018,
             "text": f"The decision was held per incuriam and referred to a larger bench, paragraph {i}."} for i in range(1, 6)]
    docs += [{"authority_id": "B", "para_no": 1, "year": 2019,
              "text": "Per incuriam decisions given in ignorance of binding precedent do not bind later benches."}]
    con = duckdb.connect(":memory:")
    build_tables(con, docs)
    con.execute("CREATE TABLE authority_registry (authority_id VARCHAR, title VARCHAR, year INTEGER, bench_size INTEGER, status VARCHAR)")
    con.execute("INSERT INTO authority_registry VALUES ('OLD','OLD CASE versus STATE',1975,5,'unknown'),"
                "('NEW','NEW CASE versus STATE',2020,NULL,'unknown')")
    con.execute("CREATE TABLE citation_edge (source VARCHAR, target VARCHAR, mentions INTEGER, target_in_tier2 BOOLEAN)")
    con.execute("INSERT INTO citation_edge VALUES ('A','OLD',2,false),('B','OLD',1,false),('A','NEW',1,false)")
    r = retrieve(con, "per incuriam larger bench")
    r2 = retrieve(con, "per incuriam larger bench", as_of_year=2018)
    r3 = retrieve(con, "per incuriam larger bench", expand=False)
    checks = [
        ("at most 3 paragraphs per judgment", (r["hits"].authority_id == "A").sum() == 3),
        ("a second judgment still appears", "B" in set(r["hits"].authority_id)),
        ("graph expansion returns the cited authority", list(r["cited"].authority_id)[:1] == ["OLD"]),
        ("cited by two hit judgments", int(r["cited"].iloc[0].cited_by) == 2),
        ("as-of drops later hits and later cited authorities",
         set(r2["hits"].authority_id) == {"A"} and "NEW" not in set(r2["cited"].authority_id)),
        ("expand=False returns no cited authorities", r3["cited"].empty),
        ("no match returns empty", retrieve(con, "zzzxyz")["hits"].empty),
    ]
    failed = 0
    for name, ok in checks:
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--as-of", type=int, default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--per-authority", type=int, default=3)
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    if not a.query:
        sys.exit("give a query, or --selftest")
    con = duckdb.connect(DB_PATH, read_only=True)
    out = retrieve(con, a.query, a.k, a.as_of, a.per_authority)
    print("HITS")
    for r in out["hits"].itertuples():
        print(f"  {r.score:6.2f}  {r.authority_id}  para {r.para_no}  ({r.year})  {' '.join(r.text.split())[:110]}")
    print("\nCITED BY THESE JUDGMENTS")
    for r in out["cited"].head(10).itertuples():
        print(f"  {r.authority_id}  ({r.year}) bench={r.bench_size}  cited_by={r.cited_by}  {(r.title or '')[:60]}")


if __name__ == "__main__":
    main()