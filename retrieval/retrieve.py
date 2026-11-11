"""
retrieval/retrieve.py

Shared retrieve() interface: BM25 + dense embeddings (reciprocal rank fusion) + citation-graph expansion + as-of filter,
plus the context the pruning layer needs (bench size, treatment evidence).
  python retrieval/retrieve.py --selftest
  python retrieval/retrieve.py "doctrine of per incuriam" --as-of 2019 [--k 8] [--per-authority 3] [--no-dense]

retrieve() returns a dict of tables:
  hits         paragraphs (authority_id, para_no, year, score, text)
  cited        authorities cited by the hit judgments (+ cited_by, mentions)
  authorities  hit judgments and cited authorities with bench_size / bench_size_known / status / role
  treatments   treatment candidates against those authorities: n_sources, n_high_sources, best_tier, sources
expand=False returns hits only (the other three tables are empty).
as_of_year: nothing decided after that year is returned, and a treatment is counted only if the judgment
that contains it was decided in or before that year.
Treatments are UNVERIFIED candidates (no human labels). Read-only. Does NOT change authority_registry.status.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import numpy as np
import pandas as pd

from indexing.build_bm25 import search
from indexing.build_embeddings import (EMB_PATH, META_PATH, QUERY_PREFIX, dense_search, fingerprint, get_encoder,
                                       load_years)

DB_PATH = "data/registry.duckdb"
POOL = 200                      # paragraphs fetched from each retriever before fusion and the per-authority cap
RRF_C = 60
COLS = ["authority_id", "para_no", "year", "score", "text"]
AUTH_COLS = ["authority_id", "title", "year", "bench_size", "bench_size_known", "status"]
CITED_COLS = AUTH_COLS + ["cited_by", "mentions"]
TREAT_COLS = ["authority_id", "treatment", "n_sources", "n_high_sources", "best_tier", "sources"]
TIER_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
RANK_TIER = {v: k for k, v in TIER_RANK.items()}


def load_dense(con):
    """{'emb','years','encoder','prefix'} or None (with a warning) if the embeddings are missing or stale."""
    if not EMB_PATH.exists() or not META_PATH.exists():
        print("warning: no embeddings found, using BM25 only", file=sys.stderr)
        return None
    meta = json.loads(META_PATH.read_text())
    if meta["fingerprint"] != fingerprint(con):
        print("warning: embeddings are stale (bm25_doc changed), using BM25 only", file=sys.stderr)
        return None
    return {"emb": np.load(EMB_PATH), "years": load_years(con), "encoder": get_encoder(meta["model"]),
            "prefix": QUERY_PREFIX}


def fuse(frames: list, c: int = RRF_C) -> pd.DataFrame:
    """Reciprocal rank fusion of ranked paragraph lists. A paragraph found by several lists ranks higher."""
    score, row = collections.defaultdict(float), {}
    for df in frames:
        for rank, r in enumerate(df.itertuples(index=False), 1):
            key = (r.authority_id, r.para_no)
            score[key] += 1.0 / (c + rank)
            row.setdefault(key, {"authority_id": r.authority_id, "para_no": r.para_no, "year": r.year, "text": r.text})
    out = pd.DataFrame([{**row[k], "score": s} for k, s in score.items()], columns=COLS)
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def authorities_of(con, ids: list) -> pd.DataFrame:
    """Registry facts (title, year, bench, status) for a list of authority ids."""
    if not ids:
        return pd.DataFrame(columns=AUTH_COLS)
    cur = con.cursor()
    cur.register("ids", pd.DataFrame({"authority_id": list(dict.fromkeys(ids))}))
    df = cur.execute("""SELECT r.authority_id, r.title, r.year, r.bench_size,
                               COALESCE(r.bench_size_known, FALSE) AS bench_size_known, r.status
                        FROM ids JOIN authority_registry r ON r.authority_id = ids.authority_id""").fetchdf()
    cur.close()
    return df[AUTH_COLS]


def treatments_for(con, ids: list, as_of_year: int | None) -> pd.DataFrame:
    """Treatment candidates against `ids` (RESOLVED only), counted per authority and treatment type.
    A candidate counts only if the judgment containing it was decided in or before as_of_year."""
    if not ids:
        return pd.DataFrame(columns=TREAT_COLS)
    where = f"AND s.year <= {int(as_of_year)}" if as_of_year is not None else ""
    cur = con.cursor()
    cur.register("ids", pd.DataFrame({"authority_id": list(dict.fromkeys(ids))}))
    rows = cur.execute(f"""
        SELECT c.target_authority AS authority_id, c.treatment, c.source, c.tier
        FROM treatment_candidate c JOIN authority_registry s ON s.authority_id = c.source
        WHERE c.resolution = 'RESOLVED' AND c.target_authority IN (SELECT authority_id FROM ids) {where}""").fetchdf()
    cur.close()
    if rows.empty:
        return pd.DataFrame(columns=TREAT_COLS)
    rows["rank"] = rows["tier"].map(TIER_RANK)
    keys = ["authority_id", "treatment"]
    out = rows.groupby(keys).agg(n_sources=("source", "nunique"), best_rank=("rank", "min"),
                                 sources=("source", lambda s: " ; ".join(sorted(set(s))))).reset_index()
    high = rows[rows["tier"] == "HIGH"].groupby(keys)["source"].nunique().rename("n_high_sources").reset_index()
    out = out.merge(high, on=keys, how="left")
    out["n_high_sources"] = out["n_high_sources"].fillna(0).astype(int)
    out["best_tier"] = out["best_rank"].map(RANK_TIER)
    return out.sort_values(["n_high_sources", "n_sources"], ascending=False).reset_index(drop=True)[TREAT_COLS]


def retrieve(con, query: str, k: int = 10, as_of_year: int | None = None,
             per_authority: int = 3, expand: bool = True, dense: dict | None = None) -> dict:
    pool = search(con, query, POOL, as_of_year)
    if dense is not None:
        d = dense_search(con, dense["emb"], dense["years"], dense["encoder"], query, POOL, as_of_year,
                         query_prefix=dense.get("prefix", QUERY_PREFIX))
        pool = fuse([pool, d])
    hits = pool.groupby("authority_id", sort=False).head(per_authority).head(k).reset_index(drop=True)
    cited = pd.DataFrame(columns=CITED_COLS)
    auth = pd.DataFrame(columns=AUTH_COLS + ["role"])
    treat = pd.DataFrame(columns=TREAT_COLS)
    if expand and not hits.empty:
        cur = con.cursor()
        cur.register("src", pd.DataFrame({"source": hits["authority_id"].unique()}))
        where = f"AND r.year <= {int(as_of_year)}" if as_of_year is not None else ""
        cited = cur.execute(f"""
            SELECT r.authority_id, r.title, r.year, r.bench_size, r.bench_size_known, r.status,
                   COUNT(DISTINCT e.source) AS cited_by, SUM(e.mentions) AS mentions
            FROM src
            JOIN citation_edge e ON e.source = src.source
            JOIN authority_registry r ON r.authority_id = e.target
            WHERE e.target NOT IN (SELECT source FROM src) {where}
            GROUP BY r.authority_id, r.title, r.year, r.bench_size, r.bench_size_known, r.status
            ORDER BY cited_by DESC, mentions DESC
            LIMIT 20""").fetchdf()
        cur.close()
        cited["bench_size_known"] = cited["bench_size_known"].fillna(False).astype(bool)
        hit_ids = list(dict.fromkeys(hits["authority_id"]))
        all_ids = hit_ids + list(cited["authority_id"])
        auth = authorities_of(con, all_ids)
        auth["role"] = np.where(auth["authority_id"].isin(hit_ids), "hit", "cited")
        treat = treatments_for(con, all_ids, as_of_year)
    return {"hits": hits, "cited": cited, "authorities": auth, "treatments": treat}


def selftest() -> int:
    from indexing.build_bm25 import build_tables
    from indexing.build_embeddings import FakeEncoder, embed_all
    docs = [{"authority_id": "A", "para_no": i, "year": 2018,
             "text": f"The decision was held per incuriam and referred to a larger bench, paragraph {i}."} for i in range(1, 6)]
    docs += [{"authority_id": "B", "para_no": 1, "year": 2019,
              "text": "Per incuriam decisions given in ignorance of binding precedent do not bind later benches."}]
    con = duckdb.connect(":memory:")
    build_tables(con, docs)
    con.execute("""CREATE TABLE authority_registry (authority_id VARCHAR, title VARCHAR, year INTEGER, bench_size INTEGER,
                   bench_size_known BOOLEAN, status VARCHAR)""")
    con.execute("INSERT INTO authority_registry VALUES ('OLD','OLD CASE versus STATE',1975,5,TRUE,'unknown'),"
                "('NEW','NEW CASE versus STATE',2020,NULL,NULL,'unknown'),"
                "('A','A CASE versus STATE',2018,3,TRUE,'unknown'),('B','B CASE versus STATE',2019,NULL,NULL,'unknown'),"
                "('LATE','LATE CASE versus STATE',2020,NULL,NULL,'unknown')")
    con.execute("CREATE TABLE citation_edge (source VARCHAR, target VARCHAR, mentions INTEGER, target_in_tier2 BOOLEAN)")
    con.execute("INSERT INTO citation_edge VALUES ('A','OLD',2,false),('B','OLD',1,false),('A','NEW',1,false)")
    con.execute("CREATE TABLE treatment_candidate (source VARCHAR, target_authority VARCHAR, treatment VARCHAR, tier VARCHAR, resolution VARCHAR)")
    con.execute("INSERT INTO treatment_candidate VALUES ('A','OLD','OVERRULED','HIGH','RESOLVED'),"
                "('LATE','OLD','OVERRULED','MEDIUM','RESOLVED'),('A','OLD','DOUBTED','LOW','UNKNOWN')")
    enc = FakeEncoder()
    dense = {"emb": embed_all(con, enc), "years": load_years(con), "encoder": enc, "prefix": ""}

    r = retrieve(con, "per incuriam larger bench")
    r2 = retrieve(con, "per incuriam larger bench", as_of_year=2018)
    r3 = retrieve(con, "per incuriam larger bench", expand=False)
    rd = retrieve(con, "per incuriam larger bench", dense=dense)
    rd2 = retrieve(con, "per incuriam larger bench", as_of_year=2018, dense=dense)

    mk = lambda rows: pd.DataFrame(rows, columns=["authority_id", "para_no", "year", "text"]).assign(score=0.0)[COLS]
    f = fuse([mk([("X", 1, 2018, "x"), ("Y", 1, 2018, "y")]), mk([("Z", 1, 2018, "z"), ("Y", 1, 2018, "y")])])
    old = r["authorities"].set_index("authority_id").loc["OLD"]
    t_all = r["treatments"][r["treatments"].treatment == "OVERRULED"].iloc[0]
    t_asof = r2["treatments"][r2["treatments"].treatment == "OVERRULED"].iloc[0]
    checks = [
        ("at most 3 paragraphs per judgment", (r["hits"].authority_id == "A").sum() == 3),
        ("a second judgment still appears", "B" in set(r["hits"].authority_id)),
        ("graph expansion returns the cited authority", list(r["cited"].authority_id)[:1] == ["OLD"]),
        ("cited by two hit judgments", int(r["cited"].iloc[0].cited_by) == 2),
        ("as-of drops later hits and later cited authorities",
         set(r2["hits"].authority_id) == {"A"} and "NEW" not in set(r2["cited"].authority_id)),
        ("expand=False returns hits only",
         r3["cited"].empty and r3["authorities"].empty and r3["treatments"].empty and not r3["hits"].empty),
        ("no match returns empty", retrieve(con, "zzzxyz")["hits"].empty),
        ("fusion: a paragraph found by both lists ranks first", list(f.authority_id)[:1] == ["Y"]),
        ("fusion: paragraphs found by one list are kept", set(f.authority_id) == {"X", "Y", "Z"}),
        ("hybrid keeps the per-authority cap", (rd["hits"].authority_id == "A").sum() == 3),
        ("hybrid still returns a second judgment", "B" in set(rd["hits"].authority_id)),
        ("hybrid respects as-of", set(rd2["hits"].authority_id) == {"A"}),
        ("authorities holds hit and cited roles", set(r["authorities"].role) == {"hit", "cited"}),
        ("bench size and known flag come through", int(old.bench_size) == 5 and bool(old.bench_size_known)),
        ("an unknown bench stays unknown, not False-as-known",
         not bool(r["authorities"].set_index("authority_id").loc["B"].bench_size_known)),
        ("treatments: both resolved sources counted without as-of", t_all.n_sources == 2 and t_all.n_high_sources == 1),
        ("treatments: a judgment decided after as-of is not counted", t_asof.n_sources == 1 and t_asof.best_tier == "HIGH"),
        ("treatments: an unresolved candidate is ignored", "DOUBTED" not in set(r["treatments"].treatment)),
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
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    if not a.query:
        sys.exit("give a query, or --selftest")
    con = duckdb.connect(DB_PATH, read_only=True)
    out = retrieve(con, a.query, a.k, a.as_of, a.per_authority, dense=None if a.no_dense else load_dense(con))
    print("HITS")
    for r in out["hits"].itertuples():
        print(f"  {r.score:7.3f}  {r.authority_id}  para {r.para_no}  ({r.year})  {' '.join(r.text.split())[:110]}")
    print("\nCITED BY THESE JUDGMENTS")
    for r in out["cited"].head(10).itertuples():
        print(f"  {r.authority_id}  ({r.year}) bench={r.bench_size}  cited_by={r.cited_by}  {(r.title or '')[:60]}")
    print("\nTREATMENT CANDIDATES (unverified) against hit and cited authorities")
    if out["treatments"].empty:
        print("  none")
    for r in out["treatments"].head(10).itertuples():
        print(f"  {r.authority_id}  {r.treatment}  sources={r.n_sources} high={r.n_high_sources} best={r.best_tier}")


if __name__ == "__main__":
    main()