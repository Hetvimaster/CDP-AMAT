"""
indexing/build_bm25.py

BM25 paragraph index over the parsed Tier 2 judgments, stored in data/registry.duckdb.
  python indexing/build_bm25.py --selftest
  python indexing/build_bm25.py                              builds bm25_doc, bm25_posting, bm25_term, bm25_stats
  python indexing/build_bm25.py --query "per incuriam" [--as-of 2018] [--k 10]     read-only search

One document = one paragraph of one judgment. No stemming (legal terms stay exact).
as_of_year keeps only paragraphs of judgments decided in or before that year (registry year).
Does NOT change authority_registry.status.
"""
import argparse
import collections
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

DB_PATH = "data/registry.duckdb"
K1, B = 1.5, 0.75
MIN_TERMS = 4                       # shorter paragraphs (headings, page numbers) are not indexed
TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "was", "were", "be", "been", "by", "for", "on",
        "at", "as", "with", "that", "this", "it", "its", "from", "which", "has", "have", "had", "not", "but", "we",
        "he", "she", "they", "their", "his", "her", "such", "any", "if", "so", "also", "there", "these", "those"}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall((text or "").lower()) if len(t) > 1 and t not in STOP]


def build_tables(con, docs: list[dict]) -> tuple[int, int]:
    """docs: [{authority_id, para_no, year, text}]. (Re)creates the four bm25_* tables on `con`."""
    rows, post = [], []
    for d in docs:
        toks = tokenize(d["text"])
        if len(toks) < MIN_TERMS:
            continue
        doc_id = len(rows)
        rows.append({"doc_id": doc_id, "authority_id": d["authority_id"], "para_no": d["para_no"],
                     "year": d["year"], "n_terms": len(toks), "text": d["text"]})
        for t, n in collections.Counter(toks).items():
            post.append((t, doc_id, n))
    doc_df = pd.DataFrame(rows, columns=["doc_id", "authority_id", "para_no", "year", "n_terms", "text"])
    post_df = pd.DataFrame(post, columns=["term", "doc_id", "tf"])
    for t in ("bm25_doc", "bm25_posting", "bm25_term", "bm25_stats"):
        con.execute(f"DROP TABLE IF EXISTS {t}")
    con.register("doc_df", doc_df)
    con.register("post_df", post_df)
    con.execute("CREATE TABLE bm25_doc AS SELECT * FROM doc_df")
    con.execute("CREATE TABLE bm25_posting AS SELECT * FROM post_df")
    con.execute("CREATE TABLE bm25_term AS SELECT term, COUNT(*) AS df FROM bm25_posting GROUP BY term")
    con.execute("CREATE TABLE bm25_stats AS SELECT COUNT(*) AS n_docs, AVG(n_terms) AS avg_len FROM bm25_doc")
    con.unregister("doc_df")
    con.unregister("post_df")
    return len(doc_df), len(post_df)


def search(con, query: str, k: int = 10, as_of_year: int | None = None) -> pd.DataFrame:
    """Top-k paragraphs by BM25. Returns authority_id, para_no, year, score, text."""
    terms = sorted(set(tokenize(query)))
    cols = ["authority_id", "para_no", "year", "score", "text"]
    if not terms:
        return pd.DataFrame(columns=cols)
    cur = con.cursor()
    cur.register("q", pd.DataFrame({"term": terms}))
    where = f"WHERE d.year <= {int(as_of_year)}" if as_of_year is not None else ""
    sql = f"""
        SELECT d.authority_id, d.para_no, d.year,
               SUM(LN(1 + (s.n_docs - t.df + 0.5) / (t.df + 0.5))
                   * p.tf * ({K1} + 1) / (p.tf + {K1} * (1 - {B} + {B} * d.n_terms / s.avg_len))) AS score,
               d.text
        FROM q
        JOIN bm25_term t ON t.term = q.term
        JOIN bm25_posting p ON p.term = t.term
        JOIN bm25_doc d ON d.doc_id = p.doc_id
        CROSS JOIN bm25_stats s
        {where}
        GROUP BY d.doc_id, d.authority_id, d.para_no, d.year, d.text
        ORDER BY score DESC
        LIMIT {int(k)}"""
    out = cur.execute(sql).fetchdf()
    cur.close()
    return out[cols]


def selftest() -> int:
    docs = [
        {"authority_id": "A", "para_no": 1, "year": 2018,
         "text": "The decision was held per incuriam and the matter was referred to a larger bench for reconsideration."},
        {"authority_id": "B", "para_no": 1, "year": 2019,
         "text": "The appeal concerning land acquisition compensation under the Land Acquisition Act is dismissed with costs."},
        {"authority_id": "C", "para_no": 4, "year": 2019,
         "text": "Per incuriam decisions given in ignorance of a binding precedent do not bind later benches."},
        {"authority_id": "D", "para_no": 2, "year": 2019, "text": "Heading only."},
    ]
    con = duckdb.connect(":memory:")
    n_docs, _ = build_tables(con, docs)
    r1 = search(con, "per incuriam larger bench")
    r2 = search(con, "per incuriam larger bench", as_of_year=2018)
    r3 = search(con, "land acquisition")
    checks = [
        ("short paragraph is not indexed", n_docs == 3),
        ("best paragraph ranks first", list(r1.authority_id)[:1] == ["A"]),
        ("as-of filter drops later judgments", list(r2.authority_id) == ["A"]),
        ("unrelated query finds the right paragraph", list(r3.authority_id)[:1] == ["B"]),
        ("stopword-only query returns nothing", search(con, "the of and").empty),
        ("no matching term returns nothing", search(con, "zzzxyz").empty),
    ]
    failed = 0
    for name, ok in checks:
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--query", help="read-only search of the built index")
    ap.add_argument("--as-of", type=int, default=None, help="only judgments decided in or before this year")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    if a.query:
        con = duckdb.connect(DB_PATH, read_only=True)
        res = search(con, a.query, a.k, a.as_of)
        for r in res.itertuples():
            print(f"{r.score:7.2f}  {r.authority_id}  para {r.para_no}  ({r.year})  {' '.join(r.text.split())[:140]}")
        return

    con = duckdb.connect(DB_PATH, read_only=True)
    year_of = {r[0]: r[1] for r in con.execute("SELECT authority_id, year FROM authority_registry WHERE in_tier2").fetchall()}
    con.close()

    docs, seen = [], set()
    for f in sorted(glob.glob("data/parsed/year=*/*.json")):
        aid = f.split("/")[-1][:-5]
        if aid in year_of and aid not in seen:
            seen.add(aid)
            for p in json.load(open(f))["paragraphs"]:
                docs.append({"authority_id": aid, "para_no": p["para_no"], "year": year_of[aid], "text": p["text"]})
    print(f"judgments read: {len(seen):,} | paragraphs read: {len(docs):,}")

    db = duckdb.connect(DB_PATH)
    n_docs, n_post = build_tables(db, docs)
    n_terms = db.execute("SELECT COUNT(*) FROM bm25_term").fetchall()[0][0]
    print(f"indexed paragraphs: {n_docs:,} | distinct terms: {n_terms:,} | postings: {n_post:,}")
    print("\nsmoke query: per incuriam larger bench")
    for r in search(db, "per incuriam larger bench", 3).itertuples():
        print(f"  {r.score:6.2f}  {r.authority_id}  para {r.para_no}  {' '.join(r.text.split())[:110]}")
    db.close()


if __name__ == "__main__":
    main()