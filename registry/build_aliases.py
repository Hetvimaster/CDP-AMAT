"""
registry/build_aliases.py

Build the citation_alias table: SCC / AIR / AIR_SCW / SCC_ONLINE key -> registry authority_id(s),
using parallel citations printed side by side in headnotes ("(2014) 5 SCC 610 : [2014] 3 S.C.R. 100").

Needs data/interim/headnotes.json ({authority_id: headnote text}, built by the earlier citation diagnostic).
Never picks one candidate silently: every candidate is stored with its support count.

Usage:  python registry/build_aliases.py
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

from registry.citations import extract_citations

DB_PATH = "data/registry.duckdb"
HEADNOTES = Path("data/interim/headnotes.json")
GAP = re.compile(r"[\s:=;,\[\]()]{0,12}")      # only punctuation / spaces between two parallel cites
OTHER_KINDS = ("SCC", "AIR", "AIR_SCW", "SCC_ONLINE")


def build_scr_index(reg: pd.DataFrame):
    """exact: key -> authority_id ; ranges: (year, vol) -> [(start, end, authority_id)] ; by_year for no-volume keys."""
    exact, ranges, by_year = {}, collections.defaultdict(list), collections.defaultdict(list)
    for aid in reg["authority_id"]:
        supp = aid.startswith("S_")
        p = (aid[2:] if supp else aid).split("_")
        if len(p) != 4 or not all(x.isdigit() for x in p):
            continue                                   # odd ids (e.g. 2023_3_30_compressed): no SCR key
        y, v, s, e = map(int, p)
        vol = f"SUPP{v}"if supp else str(v)
        exact[f"SCR|{y}|{vol}|{s}"] = aid
        ranges[(y, vol)].append((s, e, aid))
        by_year[y].append((s, e, aid))
    return exact, ranges, by_year

def resolve_scr(key: str, exact, ranges, by_year) -> list[str]:
    _, y, vol, pg = key.split("|")
    y, pg = int(y), int(pg)
    if vol:                                            # plain or SUPP volume
        if key in exact:
            return [exact[key]]
        hits = [(s, e, a) for s, e, a in ranges.get((y, vol), []) if s <= pg <= e]
    else:                                              # no volume: any case of that year containing the page
        hits = [(s, e, a) for s, e, a in by_year.get(y, []) if s <= pg <= e]
    starts = [a for s, e, a in hits if s == pg]        # a parallel cite names the FIRST page: prefer the case starting there
    return starts or [a for s, e, a in hits]

def main() -> None:
    if not HEADNOTES.exists():
        sys.exit(f"{HEADNOTES} not found: rebuild the headnote cache first (the citation diagnostic builds it)")
    heads = json.loads(HEADNOTES.read_text())

    db = duckdb.connect(DB_PATH)
    reg = db.execute("SELECT authority_id, title, year FROM authority_registry").fetchdf()
    exact, ranges, by_year = build_scr_index(reg)

    pair_src = collections.defaultdict(lambda: collections.defaultdict(set))   # alias_key -> scr_key -> {source ids}
    for aid, h in heads.items():
        cs = extract_citations(h)
        for a, b in zip(cs, cs[1:]):
            if a.kind == b.kind or not GAP.fullmatch(h[a.end:b.start]):
                continue
            for x, y in ((a, b), (b, a)):
                if y.kind == "SCR" and x.kind in OTHER_KINDS:
                    pair_src[x.key][y.key].add(aid)

    rows = []
    for alias_key, scrs in pair_src.items():
        cand = collections.defaultdict(lambda: {"support": 0, "sources": set(), "via": set()})
        for scr_key, srcs in scrs.items():
            for target in resolve_scr(scr_key, exact, ranges, by_year):
                c = cand[target]
                c["support"] += len(srcs)
                c["sources"] |= srcs
                c["via"].add(scr_key)
        n = len(cand)
        for target, c in cand.items():
            rows.append({
                "alias_key": alias_key, "authority_id": target, "n_candidates": n,
                "support": c["support"], "source_judgments": sorted(c["sources"])[:10],
                "via_scr": sorted(c["via"]),
            })
    df = pd.DataFrame(rows)

    db.execute("DROP TABLE IF EXISTS citation_alias")
    db.execute("""CREATE TABLE citation_alias (
        alias_key VARCHAR, authority_id VARCHAR, n_candidates INTEGER, support INTEGER,
        source_judgments VARCHAR[], via_scr VARCHAR[])""")
    db.register("df", df)
    db.execute("INSERT INTO citation_alias SELECT * FROM df")

    keys = df["alias_key"].nunique()
    unambiguous = df[df["n_candidates"] == 1]["alias_key"].nunique()
    print(f"alias pairs read from headnotes: {len(pair_src):,} distinct SCC/AIR keys")
    print(f"keys resolving to >= 1 registry row: {keys:,} | exactly one candidate: {unambiguous:,} | "
          f"several candidates: {keys - unambiguous:,}")
    print(f"keys with NO registry row (SCR cite not in registry): {len(pair_src) - keys:,}")
    print("\nby SCR key shape (rows in citation_alias):")
    shape = df["via_scr"].map(lambda v: "no-volume" if v[0].split("|")[2] == "" else ("SUPP" if "SUPP" in v[0] else "plain"))
    print(shape.value_counts().to_string())
    print("\nkeys with several candidates (first 6):")
    amb = df[df["n_candidates"] > 1].sort_values(["alias_key", "support"], ascending=[True, False]).head(12)
    print(amb[["alias_key", "authority_id", "n_candidates", "support"]].to_string(index=False))


if __name__ == "__main__":
    main()