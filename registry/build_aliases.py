"""
registry/build_aliases.py

Build the citation_alias table: SCC / AIR / AIR_SCW / SCC_ONLINE key -> registry authority_id(s),
using parallel citations printed side by side in headnotes ("(2014) 5 SCC 610 : [2014] 3 S.C.R. 100").

The headnotes themselves sometimes print a WRONG SCR cite (the SCR of the neighbouring entry). Guards:
  1. year gap: alias year and SCR year more than MAX_GAP apart -> pair rejected
  2. one SCR cite paired with two alias keys in one headnote -> keep the closest year, drop all on a tie
  3. a parallel cite names the FIRST page: no "page lies inside a range" fallback
  4. one authority holding two different keys of the same kind -> keep a strict winner (support, then year gap), else drop all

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
MAX_GAP = 4                                    # real reporting lags seen: 0-3 years; the bad pairs were 11-25


def key_year(key: str):
    try:
        return int(key.split("|")[1])
    except (IndexError, ValueError):
        return None


def auth_year(aid: str):
    p = (aid[2:] if aid.startswith("S_") else aid).split("_")
    return int(p[0]) if p and p[0].isdigit() else None


def norm_key(key: str) -> str:
    return re.sub(r"\|SUPP\d*\|", "|SUPP|", key)           # SUPP and SUPP1 are the same citation written two ways


def build_scr_index(reg: pd.DataFrame):
    """exact: key -> authority_id ; ranges: (year, vol) -> [(start, end, authority_id)] ; by_year for no-volume keys."""
    exact, ranges, by_year = {}, collections.defaultdict(list), collections.defaultdict(list)
    for aid in reg["authority_id"]:
        supp = aid.startswith("S_")
        p = (aid[2:] if supp else aid).split("_")
        if len(p) != 4 or not all(x.isdigit() for x in p):
            continue                                   # odd ids (e.g. 2023_3_30_compressed): no SCR key
        y, v, s, e = map(int, p)
        vol = f"SUPP{v}" if supp else str(v)
        exact[f"SCR|{y}|{vol}|{s}"] = aid
        ranges[(y, vol)].append((s, e, aid))
        by_year[y].append((s, e, aid))
    return exact, ranges, by_year


def resolve_scr(key: str, exact, ranges, by_year) -> list[str]:
    """Only a case that STARTS on the cited page. A parallel cite names the first page."""
    _, y, vol, pg = key.split("|")
    y, pg = int(y), int(pg)
    if vol:
        return [exact[key]] if key in exact else []
    return [a for s, e, a in by_year.get(y, []) if s == pg]


def main() -> None:
    if not HEADNOTES.exists():
        sys.exit(f"{HEADNOTES} not found: rebuild the headnote cache first (the citation diagnostic builds it)")
    heads = json.loads(HEADNOTES.read_text())

    db = duckdb.connect(DB_PATH)
    reg = db.execute("SELECT authority_id, title, year FROM authority_registry").fetchdf()
    exact, ranges, by_year = build_scr_index(reg)

    st = collections.Counter()
    pair_src = collections.defaultdict(lambda: collections.defaultdict(set))   # alias_key -> scr_key -> {source ids}
    for aid, h in heads.items():
        local = collections.defaultdict(set)                                    # scr_key -> {alias keys} in THIS headnote
        cs = extract_citations(h)
        for a, b in zip(cs, cs[1:]):
            if a.kind == b.kind or not GAP.fullmatch(h[a.end:b.start]):
                continue
            for x, y in ((a, b), (b, a)):
                if y.kind == "SCR" and x.kind in OTHER_KINDS:
                    ya, ys = key_year(x.key), key_year(y.key)
                    if ya is None or ys is None or abs(ya - ys) > MAX_GAP:
                        st["pairs rejected: year gap"] += 1
                        continue
                    local[y.key].add(x.key)
        for scr_key, akeys in local.items():
            if len(akeys) > 1:                                                  # same SCR printed against two cases
                ys = key_year(scr_key)
                ranked = sorted(akeys, key=lambda k: abs(key_year(k) - ys))
                if abs(key_year(ranked[0]) - ys) == abs(key_year(ranked[1]) - ys):
                    st["pairs rejected: duplicate SCR, tie"] += len(akeys)
                    continue
                st["pairs rejected: duplicate SCR, not closest year"] += len(akeys) - 1
                akeys = {ranked[0]}
            for k in akeys:
                pair_src[k][scr_key].add(aid)

    rows = []
    for alias_key, scrs in pair_src.items():
        cand = collections.defaultdict(lambda: {"support": 0, "sources": set(), "via": set()})
        for scr_key, srcs in scrs.items():
            for target in resolve_scr(scr_key, exact, ranges, by_year):
                c = cand[target]
                c["support"] += len(srcs)
                c["sources"] |= srcs
                c["via"].add(scr_key)
        for target, c in cand.items():
            rows.append({"alias_key": alias_key, "authority_id": target, "support": c["support"],
                         "source_judgments": sorted(c["sources"])[:10], "via_scr": sorted(c["via"])})
    df = pd.DataFrame(rows)

    # one authority holding two different keys of the same kind: keep a strict winner, else drop all
    df["kind"] = df["alias_key"].str.split("|").str[0]
    df["norm"] = df["alias_key"].map(norm_key)
    df["gap"] = [abs(key_year(k) - (auth_year(a) or 0)) for k, a in zip(df["alias_key"], df["authority_id"])]
    drop = set()
    for (aid, kind), g in df.groupby(["authority_id", "kind"]):
        if g["norm"].nunique() < 2:
            continue
        best = g.groupby("norm").agg(support=("support", "sum"), gap=("gap", "min"))
        order = sorted(best.itertuples(), key=lambda t: (-t.support, t.gap))
        if len(order) > 1 and (order[0].support, order[0].gap) == (order[1].support, order[1].gap):
            drop |= set(g.index)
            st["alias rows dropped: authority with tied keys"] += len(g)
        else:
            loser = g[g["norm"] != order[0].Index]
            drop |= set(loser.index)
            st["alias rows dropped: authority with a weaker key"] += len(loser)
    df = df.drop(index=list(drop))
    df["n_candidates"] = df.groupby("alias_key")["authority_id"].transform("nunique")
    df = df[["alias_key", "authority_id", "n_candidates", "support", "source_judgments", "via_scr"]]

    db.execute("DROP TABLE IF EXISTS citation_alias")
    db.execute("""CREATE TABLE citation_alias (
        alias_key VARCHAR, authority_id VARCHAR, n_candidates INTEGER, support INTEGER,
        source_judgments VARCHAR[], via_scr VARCHAR[])""")
    db.register("df", df)
    db.execute("INSERT INTO citation_alias SELECT * FROM df")

    keys = df["alias_key"].nunique()
    unambiguous = df[df["n_candidates"] == 1]["alias_key"].nunique()
    print(f"alias pairs read from headnotes: {len(pair_src):,} distinct SCC/AIR keys")
    for k, v in sorted(st.items()):
        print(f"  {k}: {v:,}")
    print(f"keys resolving to >= 1 registry row: {keys:,} | exactly one candidate: {unambiguous:,} | "
          f"several candidates: {keys - unambiguous:,}")
    print(f"keys with NO registry row (SCR cite not in registry or pair rejected): {len(pair_src) - keys:,}")
    print("\nkeys with several candidates (first 6):")
    amb = df[df["n_candidates"] > 1].sort_values(["alias_key", "support"], ascending=[True, False]).head(12)
    print(amb[["alias_key", "authority_id", "n_candidates", "support"]].to_string(index=False))


if __name__ == "__main__":
    main()