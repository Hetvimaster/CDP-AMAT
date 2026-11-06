"""
registry/resolve_citations.py

Resolve a normalised citation key (from registry/citations.py) to registry candidates.
Never picks one silently. Status:
    RESOLVED   exactly one candidate
    AMBIGUOUS  several candidates (all returned, best support first)
    UNKNOWN    no candidate. NOT "no such case": the registry cannot confirm SCC/AIR cites
               that were never printed beside an SCR cite in a headnote.

    python registry/resolve_citations.py             demo keys
    python registry/resolve_citations.py --coverage  resolve every SCC/AIR/SCR/INSC mention in the 2018-2019 slice
"""
import argparse
import collections
import glob
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb

from registry.build_aliases import build_scr_index, resolve_scr
from registry.citations import Citation, extract_citations, keys_from_forms

DB_PATH = "data/registry.duckdb"


@dataclass
class Resolution:
    key: str
    status: str                                   # RESOLVED | AMBIGUOUS | UNKNOWN
    candidates: list = field(default_factory=list)


class Resolver:
    def __init__(self, db_path: str = DB_PATH):
        con = duckdb.connect(db_path, read_only=True)
        reg = con.execute(
            "SELECT authority_id, title, year, citation_forms, bench_size, bench_size_known, in_tier2 "
            "FROM authority_registry").fetchdf()
        self.info = {
            r.authority_id: {"title": r.title,
                             "year": None if pd.isna(r.year) else int(r.year),
                             "bench_size": None if pd.isna(r.bench_size) else int(r.bench_size),
                             "bench_size_known": False if pd.isna(r.bench_size_known) else bool(r.bench_size_known),
                             "in_tier2": False if pd.isna(r.in_tier2) else bool(r.in_tier2)}
            for r in reg.itertuples()
        }
        self.exact, self.ranges, self.by_year = build_scr_index(reg)
        self.insc = collections.defaultdict(list)
        for r in reg.itertuples():
            forms = [] if r.citation_forms is None else list(r.citation_forms)
            for k in keys_from_forms(forms):
                if k.startswith("INSC|"):
                    self.insc[k].append(r.authority_id)
        self.alias = collections.defaultdict(list)
        for k, a, sup in con.execute("SELECT alias_key, authority_id, support FROM citation_alias").fetchall():
            self.alias[k].append((a, sup))
        con.close()

    def _cand(self, aid: str, basis: str, support: int = 0) -> dict:
        i = self.info[aid]
        return {"authority_id": aid, "basis": basis, "support": support, "title": i["title"], "year": i["year"],
                "bench_size": i["bench_size"], "bench_size_known": i["bench_size_known"]}

    def resolve(self, key: str) -> Resolution:
        kind = key.split("|")[0]
        cands: list[dict] = []
        if kind == "SCR":
            ids = resolve_scr(key, self.exact, self.ranges, self.by_year)
            basis = "exact" if key in self.exact else "range"
            cands = [self._cand(a, basis) for a in ids]
        elif kind == "INSC":
            cands = [self._cand(a, "exact") for a in self.insc.get(key, [])]
        else:                                          # SCC / AIR / AIRSCW / SCCOL: only via headnote aliases
            cands = [self._cand(a, "alias", sup) for a, sup in sorted(self.alias.get(key, []), key=lambda x: -x[1])]
        status = "UNKNOWN" if not cands else ("RESOLVED" if len(cands) == 1 else "AMBIGUOUS")
        return Resolution(key, status, cands)

    def resolve_text(self, text: str) -> list[tuple[Citation, Resolution]]:
        return [(c, self.resolve(c.key)) for c in extract_citations(text)]


def demo(r: Resolver) -> None:
    for key in ["SCR|1959|SUPP1|133", "SCC|2010|12|1", "AIR|1958|SC|468", "AIR|1952|SC|196", "SCC|1900|1|1"]:
        res = r.resolve(key)
        print(f"{key:<22} {res.status}")
        for c in res.candidates[:4]:
            print(f"     {c['authority_id']:<20} basis={c['basis']:<5} support={c['support']} "
                  f"bench_known={c['bench_size_known']} | {(c['title'] or '')[:45]}")


def coverage(r: Resolver) -> None:
    con = duckdb.connect(DB_PATH, read_only=True)
    ids = {a for (a,) in con.execute("SELECT authority_id FROM authority_registry WHERE in_tier2").fetchall()}
    con.close()
    by, seen = collections.Counter(), set()
    bench = collections.Counter()
    for f in sorted(glob.glob("data/parsed/year=*/*.json")):
        aid = f.split("/")[-1][:-5]
        if aid not in ids or aid in seen:
            continue
        seen.add(aid)
        for p in json.load(open(f))["paragraphs"]:
            for c, res in r.resolve_text(p["text"]):
                grp = "SCC/AIR" if c.kind in ("SCC", "AIR", "AIR_SCW", "SCC_ONLINE") else c.kind
                by[(grp, res.status)] += 1
                if res.status == "RESOLVED":
                    bench[(grp, res.candidates[0]["bench_size_known"])] += 1
    print(f"judgments read: {len(seen):,}")
    for grp in ("SCC/AIR", "SCR", "INSC"):
        tot = sum(v for (g, _), v in by.items() if g == grp)
        if not tot:
            continue
        parts = {s: by[(grp, s)] for s in ("RESOLVED", "AMBIGUOUS", "UNKNOWN")}
        print(f"{grp:<8} mentions {tot:>6,} | " + " | ".join(f"{s} {n:,} ({n / tot:.0%})" for s, n in parts.items()))
        res_n = bench[(grp, True)] + bench[(grp, False)]
        if res_n:
            print(f"         of RESOLVED: cited case has a known bench {bench[(grp, True)]:,} ({bench[(grp, True)] / res_n:.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", action="store_true")
    a = ap.parse_args()
    rs = Resolver()
    coverage(rs) if a.coverage else demo(rs)