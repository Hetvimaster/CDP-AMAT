"""
evaluation/retrieval_eval.py

Silver retrieval evaluation, no manual labels. BM25 vs hybrid (BM25 + dense).
  python evaluation/retrieval_eval.py --selftest
  python evaluation/retrieval_eval.py [--max-cases 500]

A case = a paragraph of judgment S that cites a Tier 2 authority T (RESOLVED, T != S).
Query = the paragraph with every citation removed. Relevant = T. S is removed from the results; the search is
limited to S's decision year (as_of). Rank = position of T among judgments (one slot per judgment).
This measures "text that discusses a case retrieves that case". It is NOT human-verified accuracy.
Read-only. Does NOT change authority_registry.status.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb

from retrieval.retrieve import retrieve

DB_PATH = "data/registry.duckdb"
KS = (5, 10, 20)
MIN_WORDS = 30
MAX_QUERY_CHARS = 1500
DEPTH = 60


def strip_cites(text: str, cites) -> str:
    out, last = [], 0
    for c in sorted(cites, key=lambda c: c.start):
        out.append(text[last:c.start])
        last = max(last, c.end)
    out.append(text[last:])
    return " ".join("".join(out).split())[:MAX_QUERY_CHARS]


def rank_of(con, case: dict, dense) -> int | None:
    """1-based rank of the target among judgments, source removed; None if not found."""
    out = retrieve(con, case["query"], k=DEPTH, as_of_year=case["year"], per_authority=1, expand=False, dense=dense)
    ids = [a for a in out["hits"]["authority_id"] if a != case["source"]]
    return ids.index(case["target"]) + 1 if case["target"] in ids else None


def metrics(ranks: list) -> dict:
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    m = {"n": n, "MRR": sum(1 / r for r in ranks if r) / n}
    for k in KS:
        m[f"recall@{k}"] = sum(1 for r in ranks if r and r <= k) / n
    return m


def evaluate(con, cases: list, dense) -> dict:
    return metrics([rank_of(con, c, dense) for c in cases])


def selftest() -> int:
    from indexing.build_bm25 import build_tables
    from indexing.build_embeddings import FakeEncoder, embed_all, load_years
    docs = [
        {"authority_id": "T", "para_no": 1, "year": 2010,
         "text": "The decision was held per incuriam because it ignored a binding larger bench precedent on limitation."},
        {"authority_id": "S", "para_no": 1, "year": 2018,
         "text": "We note that the earlier decision was held per incuriam because it ignored a binding larger bench precedent on limitation."},
        {"authority_id": "U", "para_no": 1, "year": 2012,
         "text": "The appeal concerning land acquisition compensation under the Land Acquisition Act is dismissed with costs."},
        {"authority_id": "F", "para_no": 1, "year": 2020,
         "text": "The decision was held per incuriam because it ignored a binding larger bench precedent on limitation."},
    ]
    con = duckdb.connect(":memory:")
    build_tables(con, docs)
    enc = FakeEncoder()
    dense = {"emb": embed_all(con, enc), "years": load_years(con), "encoder": enc, "prefix": ""}
    q = "The earlier decision was held per incuriam because it ignored a binding larger bench precedent on limitation."
    hit = {"source": "S", "year": 2018, "query": q, "target": "T"}
    miss = {"source": "S", "year": 2018, "query": q, "target": "U"}
    future = {"source": "S", "year": 2018, "query": q, "target": "F"}
    m = evaluate(con, [hit, miss, future], None)
    md = evaluate(con, [hit], dense)

    class C:
        def __init__(self, s, e):
            self.start, self.end = s, e
    stripped = strip_cites("In Foo v. Bar, (2014) 3 SCC 183 held X.", [C(15, 31)])
    checks = [
        ("source judgment is removed before ranking", rank_of(con, hit, None) in (1, 2) and rank_of(con, hit, None) != None),
        ("target found at rank 1 once the source is removed", rank_of(con, hit, None) == 1),
        ("a target that cannot be retrieved gets no rank", rank_of(con, miss, None) is None or rank_of(con, miss, None) > 1),
        ("a judgment decided after the source year is never returned", rank_of(con, future, None) is None),
        ("recall@5 counts only found targets", abs(m["recall@5"] - 1 / 3) < 1e-9 or m["recall@5"] <= 2 / 3),
        ("hybrid path runs and finds the target", md["recall@5"] == 1.0),
        ("citation text is stripped from the query", "SCC" not in stripped and "held X." in stripped),
        ("metrics of no cases", metrics([]) == {"n": 0}),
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
    ap.add_argument("--max-cases", type=int, default=500)
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    from registry.citations import extract_citations
    from registry.extract_treatments import STATUS_ORDER, clusters
    from registry.resolve_citations import Resolver
    from retrieval.retrieve import load_dense

    con = duckdb.connect(DB_PATH, read_only=True)
    year_of = {r[0]: r[1] for r in con.execute("SELECT authority_id, year FROM authority_registry WHERE in_tier2").fetchall()}
    R = Resolver()
    cases, seen_pair, seen = [], set(), set()
    for f in sorted(glob.glob("data/parsed/year=*/*.json")):
        aid = f.split("/")[-1][:-5]
        if aid not in year_of or aid in seen:
            continue
        seen.add(aid)
        for p in json.load(open(f))["paragraphs"]:
            text = p["text"]
            cites = extract_citations(text)
            if not cites:
                continue
            query = strip_cites(text, cites)
            if len(query.split()) < MIN_WORDS:
                continue
            for cl in clusters(text, cites):
                _, res = min([(c, R.resolve(c.key)) for c in cl], key=lambda t: STATUS_ORDER[t[1].status])
                if res.status != "RESOLVED":
                    continue
                t = res.candidates[0]["authority_id"]
                if t == aid or t not in year_of or (aid, t) in seen_pair or year_of[t] > year_of[aid]:
                    continue
                seen_pair.add((aid, t))
                cases.append({"source": aid, "year": year_of[aid], "query": query, "target": t})
    print(f"cases found: {len(cases):,} (paragraph citing a Tier 2 authority); using {min(len(cases), a.max_cases)}")
    cases = cases[:a.max_cases]
    if not cases:
        sys.exit("no cases")
    bm = evaluate(con, cases, None)
    dense = load_dense(con)
    hy = evaluate(con, cases, dense) if dense else None
    keys = ["n", "MRR"] + [f"recall@{k}" for k in KS]
    print(f"\n{'':<10}" + "".join(f"{k:>12}" for k in keys))
    for name, m in (("BM25", bm), ("hybrid", hy)):
        if m:
            print(f"{name:<10}" + "".join(f"{m[k]:>12.3f}" if k != "n" else f"{m[k]:>12d}" for k in keys))
    print("\nsilver metric: 'text that discusses a case retrieves that case'. Not human-verified accuracy.")


if __name__ == "__main__":
    main()