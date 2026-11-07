"""
registry/build_citation_graph.py

Citation graph between registry authorities, from the parsed judgments of the Tier 2 slice.
  python registry/build_citation_graph.py --selftest
  python registry/build_citation_graph.py            builds table citation_edge in data/registry.duckdb

An edge SOURCE -> TARGET means: judgment SOURCE cites authority TARGET (any treatment or none).
Only RESOLVED citations make edges; AMBIGUOUS and UNKNOWN are counted, never guessed.
Parallel cites of one case (SCC + AIR + SCR) are ONE mention. A judgment citing itself is skipped.
Does NOT change authority_registry.status.
"""
import argparse
import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

from registry.citations import extract_citations
from registry.extract_treatments import STATUS_ORDER, clusters

DB_PATH = "data/registry.duckdb"


def build_edges(judgments: dict, resolve):
    """judgments: {authority_id: [paragraph text]}. resolve(key) -> object with .status and .candidates.
    Returns ({(source, target): mentions}, Counter of outcomes)."""
    edges, stats = collections.Counter(), collections.Counter()
    for aid, paras in judgments.items():
        for text in paras:
            for cl in clusters(text, extract_citations(text)):
                results = [(c, resolve(c.key)) for c in cl]
                _, res = min(results, key=lambda t: STATUS_ORDER[t[1].status])
                if res.status != "RESOLVED":
                    stats[res.status] += 1
                    continue
                target = res.candidates[0]["authority_id"]
                if target == aid:
                    stats["SELF"] += 1
                    continue
                edges[(aid, target)] += 1
                stats["RESOLVED"] += 1
    return edges, stats


def selftest() -> int:
    class Res:
        def __init__(self, status, aid=None):
            self.status, self.candidates = status, ([{"authority_id": aid}] if aid else [])
    known = {"SCC|2014|3|183": Res("RESOLVED", "A1"), "SCC|2006|7|613": Res("RESOLVED", "J2"),
             "SCC|2003|6|56": Res("AMBIGUOUS")}
    judgments = {
        "J1": ["Pune Municipal Corporation v. Harakchand Misirimal Solanki, (2014) 3 SCC 183 : [2014] 5 S.C.R. 100 held X."],
        "J2": ["See Pune Municipal Corporation v. Harakchand Misirimal Solanki, (2014) 3 SCC 183.",
               "Kamal Kumar Dutta v. Ruby General Hospital Ltd., (2006) 7 SCC 613 held Y.",
               "N.S. Nayak & Sons v. State of Goa, (2003) 6 SCC 56 held Z."]}
    edges, stats = build_edges(judgments, lambda k: known.get(k, Res("UNKNOWN")))
    checks = [
        ("parallel SCC + SCR cites make ONE edge", edges[("J1", "A1")] == 1),
        ("a second judgment gets its own edge", edges[("J2", "A1")] == 1),
        ("self-citation is skipped", ("J2", "J2") not in edges and stats["SELF"] == 1),
        ("ambiguous citation makes no edge", stats["AMBIGUOUS"] == 1 and len(edges) == 2),
    ]
    failed = 0
    for name, ok in checks:
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name, "" if ok else f"-> {dict(edges)} {dict(stats)}")
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    from registry.resolve_citations import Resolver          # imported here so --selftest needs no database

    con = duckdb.connect(DB_PATH, read_only=True)
    tier2 = {r[0] for r in con.execute("SELECT authority_id FROM authority_registry WHERE in_tier2").fetchall()}
    con.close()

    judgments, seen = {}, set()
    for f in sorted(glob.glob("data/parsed/year=*/*.json")):
        aid = f.split("/")[-1][:-5]
        if aid in tier2 and aid not in seen:
            seen.add(aid)
            judgments[aid] = [p["text"] for p in json.load(open(f))["paragraphs"]]

    edges, stats = build_edges(judgments, Resolver().resolve)
    df = pd.DataFrame([{"source": s, "target": t, "mentions": n, "target_in_tier2": t in tier2}
                       for (s, t), n in edges.items()],
                      columns=["source", "target", "mentions", "target_in_tier2"])
    print(f"judgments read: {len(judgments):,} | citation clusters by outcome: {dict(stats)}")
    print(f"edges: {len(df):,} | distinct targets: {df['target'].nunique():,} | "
          f"edges into the Tier 2 slice: {int(df['target_in_tier2'].sum()):,}")
    print("\nmost cited authorities:")
    top = df.groupby("target")["source"].nunique().sort_values(ascending=False).head(10)
    print(top.to_string())

    db = duckdb.connect(DB_PATH)
    db.execute("DROP TABLE IF EXISTS citation_edge")
    db.register("df", df)
    db.execute("CREATE TABLE citation_edge AS SELECT * FROM df")
    db.close()
    print(f"\nwrote {len(df):,} rows to citation_edge")


if __name__ == "__main__":
    main()