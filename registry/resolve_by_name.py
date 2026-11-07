"""
registry/resolve_by_name.py

Link SCC / AIR citations that the headnote aliases could not resolve to a registry row, by CASE NAME + YEAR.
  python registry/resolve_by_name.py --selftest
  python registry/resolve_by_name.py            read-only report: precision on cites whose answer is known, yield on unknown cites
  python registry/resolve_by_name.py --write    also (re)create table citation_name_alias

How a link is made: the party names printed before a citation ("Kamal Kumar Dutta v. Ruby General Hospital Ltd., (2006) 7 SCC 613")
are matched to registry titles of the same year or the year before. BOTH parties must agree on a distinctive word.
Only a UNIQUE match is kept. Several matches, no match, no name: no link.
Does NOT change citation_alias, the Resolver, or any authority status. Rows carry basis = 'name+year'.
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

from registry.citations import extract_citations
from registry.extract_treatments import clusters

DB_PATH = "data/registry.duckdb"

# p1 may contain lowercase connectors ("State OF Uttar Pradesh"), else the name is cut at "of"
PARTY = re.compile(
    r"(?P<p1>(?:(?:[A-Z][\w.&’'\-()]*|of|and|for|the|&)\s+){1,8}?)(?:v\.|vs\.?|versus)\s+"
    r"(?P<p2>(?:(?!\bv\.|\bvs\.?)[^;\[\]]){2,90}?)[\s,:\[(]*$")
LEAD = re.compile(r"^(?:(?:The|In|See|Also|Thus|However|Following|Like|And)\s+)+")
STOP = {"of", "the", "and", "ors", "others", "other", "anr", "another", "vs", "versus", "dead", "lrs", "lr", "rs", "by",
        "through", "ms", "shri", "smt", "sri", "dr", "mr", "mrs", "rep", "its", "in", "re", "etc", "ltd", "limited", "co", "pvt"}
# words too common to identify a case on their own
GENERIC = {"union", "india", "state", "government", "govt", "commissioner", "collector", "corporation", "board", "bank",
           "company", "municipal", "authority", "director", "secretary", "officer", "tax", "income", "central", "excise",
           "customs", "public", "service", "commission", "department", "national", "indian", "court", "high", "police"}
TSPLIT = re.compile(r"\s+(?:vs\.?|v\.?|versus)\s+", re.I)
SC_KINDS = {"SCC", "SCR", "INSC", "AIR_SCW"}


def toks(x: str) -> set:
    x = re.sub(r"\([^)]*\)", " ", x or "")
    return {t for t in re.findall(r"[a-z]+", x.lower()) if t not in STOP and len(t) > 1}


def build_index(rows) -> dict:
    """year -> [(authority_id, first-party tokens, second-party tokens)] from registry titles."""
    idx = collections.defaultdict(list)
    for a, t, y in rows:
        if y is None or t is None:
            continue
        p = TSPLIT.split(t, maxsplit=1)
        idx[int(y)].append((a, toks(p[0]), toks(p[1]) if len(p) > 1 else set()))
    return idx


def match(idx: dict, p1: str, p2: str, year: int):
    """(status, [authority_ids]); status NO_NAME | NONE | UNIQUE | MANY."""
    n1, n2 = toks(LEAD.sub("", p1.strip())), toks(p2)
    d1, d2 = n1 - GENERIC, n2 - GENERIC
    if not d1:
        return "NO_NAME", []
    out = []
    for y in (year, year - 1):
        for a, t1, t2 in idx.get(y, []):
            if not n1 <= t1:
                continue
            if d2:
                if len(d2 & t2) / len(d2) >= 0.6:   # both parties agree on most of their distinctive words
                    out.append(a)
            elif len(d1) >= 2:                    # second party is only "Union of India" / "State of X": need a strong first party
                out.append(a)
    return ("NONE" if not out else "UNIQUE" if len(out) == 1 else "MANY"), out


def is_sc(cl) -> bool:
    for c in cl:
        if c.kind in SC_KINDS or (c.kind in ("AIR", "SCC_ONLINE") and c.key.split("|")[2] == "SC"):
            continue
        return False
    return True


def evaluate(judgments: dict, idx: dict, resolve):
    """judgments: {authority_id: [paragraph text]}. resolve(key) -> object with .status and .candidates.
    Returns counts, disagreements with the existing resolution, and votes {key: {authority_id: {source judgments}}}."""
    cnt, differ = collections.Counter(), []
    votes = collections.defaultdict(lambda: collections.defaultdict(set))
    example = {}
    for aid, paras in judgments.items():
        for text in paras:
            cls, prev_end = clusters(text, extract_citations(text)), 0
            for cl in cls:
                lo, prev_end = max(prev_end, cl[0].start - 150, 0), cl[-1].end     # never read a name from behind the PREVIOUS citation
                if not is_sc(cl):
                    continue
                res = [(c, resolve(c.key)) for c in cl]
                truth = next((r.candidates[0]["authority_id"] for c, r in res if r.status == "RESOLVED"), None)
                if truth is None and any(r.status == "AMBIGUOUS" for c, r in res):
                    continue
                group = "RESOLVED" if truth else "UNKNOWN"
                cnt[(group, "clusters")] += 1
                m = PARTY.search(text[lo:cl[0].start])
                status, ids = ("NO_NAME", []) if not m else match(idx, m.group("p1"), m.group("p2"), int(cl[0].key.split("|")[1]))
                cnt[(group, status)] += 1
                if status != "UNIQUE":
                    continue
                if truth:
                    same = ids[0] == truth
                    cnt[("RESOLVED", "UNIQUE agrees" if same else "UNIQUE differs")] += 1
                    if not same:
                        differ.append((cl[0].key, " ".join(m.group("p1").split()), " ".join(m.group("p2").split())[:40], ids[0], truth))
                else:
                    name = " ".join(m.group("p1").split()) + " v. " + " ".join(m.group("p2").split())[:40]
                    for c in cl:
                        votes[c.key][ids[0]].add(aid)
                        example.setdefault((c.key, ids[0]), name)
    return cnt, differ, votes, example


# ---- self-test ---------------------------------------------------------------------------------------------------------
def selftest() -> int:
    rows = [("A1", "PUNE MUNICIPAL CORPORATION versus HARAKCHAND MISIRIMAL SOLANKI", 2014),
            ("A2", "STATE OF UTTAR PRADESH versus PT. CHANDRA BHUSHAN", 1980),
            ("A3", "STATE OF U.P. versus RAM BABU MISRA", 1980),
            ("A4", "INDERCHAND JAIN (D) THROUGH L.RS. versus MOTILAL (D) THROUGH L.RS.", 2010),
            ("A5", "KAMAL KUMAR DUTTA AND ANR. versus RUBY GENERAL HOSPITAL LTD.", 2006),
            ("A6", "RAJASTHAN STATE ELECTRICITY BOARD versus UNION OF INDIA", 2008),
            ("A7", "ASHOKA KUMAR THAKUR versus UNION OF INDIA & ORS", 2008),
            ("D1", "WORKMEN versus MANAGEMENT OF DUNLOP RUBBER CO. LTD.", 1973),
            ("E1", "STATE OF ANDHRA PRADESH versus VEDDULA VEERA REDDY", 1998),
            ("B1", "M/S. N.S. NAYAK AND SONS versus STATE OF GOA", 2003),
            ("C1", "MILK FOOD LTD. versus M/S. GMC ICE CREAM (P) LTD.", 2004)]
    idx = build_index(rows)
    cases = [
        ("both parties agree -> unique", "Kamal Kumar Dutta v. Ruby General Hospital Ltd., (2006) 7 SCC 613 held", "UNIQUE", ["A5"]),
        ("'State of Uttar Pradesh' is not cut to 'Uttar Pradesh', second party must agree",
         "In State of Uttar Pradesh v. Ram Babu Misra, (1980) 2 SCC 343 it was held", "NONE", []),
        ("junk fragment 'L.Rs.' is not a name", "L.Rs. v. Mam Chand (Dead) by L.Rs. and Ors., (2010) 13 SCC 128 held", "NO_NAME", []),
        ("parallel cites share one name", "Pune Municipal Corporation v. Harakchand Misirimal Solanki, (2014) 3 SCC 183 : [2014] 5 S.C.R. 100",
         "UNIQUE", ["A1"]),
        ("generic second party needs a strong first party: 'Rajasthan' alone is not enough",
         "Rajasthan v. Union of India, (2008) 6 SCC 1 held", "NONE", []),
        ("one shared word is not agreement: Firestone Tyre & Rubber must not match Dunlop Rubber",
         "Workmen v. Firestone Tyre & Rubber Company of India, (1973) 1 SCC 813 held", "NONE", []),
        ("one shared word is not agreement: 'Thakkidiram Reddy' must not match 'Veddula Veera Reddy'",
         "State of Andhra Pradesh v. Thakkidiram Reddy, (1998) 6 SCC 554 held", "NONE", []),
    ]
    failed = 0
    for name, text, want_status, want_ids in cases:
        cl = clusters(text, extract_citations(text))[0]
        m = PARTY.search(text[max(0, cl[0].start - 150):cl[0].start])
        got = ("NO_NAME", []) if not m else match(idx, m.group("p1"), m.group("p2"), int(cl[0].key.split("|")[1]))
        ok = got == (want_status, want_ids)
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name, "" if ok else f"-> {got} wanted {(want_status, want_ids)}")

    # end to end on a fake resolver: one unknown cite linked by name, one known cite agreeing with the name match
    class Res:
        def __init__(self, status, aid=None):
            self.status, self.candidates = status, ([{"authority_id": aid}] if aid else [])
    known = {"SCC|2006|7|613": Res("RESOLVED", "A5")}
    judgments = {"J1": ["Kamal Kumar Dutta v. Ruby General Hospital Ltd., (2006) 7 SCC 613 held X.",
                        "Pune Municipal Corporation v. Harakchand Misirimal Solanki, (2014) 3 SCC 183 held Y."],
                 "J2": ["See Pune Municipal Corporation v. Harakchand Misirimal Solanki, (2014) 3 SCC 183."],
                 "J3": ["N.S. Nayak & Sons v. State of Goa, (2003) 6 SCC 56, and Milkfood Ltd., (2004) 7 SCC 288 held."]}
    cnt, differ, votes, _ = evaluate(judgments, idx, lambda k: known.get(k, Res("UNKNOWN")))
    ok = (cnt[("RESOLVED", "UNIQUE agrees")] == 1 and not differ
          and {a: len(s) for a, s in votes["SCC|2014|3|183"].items()} == {"A1": 2}
          and {a: len(s) for a, s in votes["SCC|2003|6|56"].items()} == {"B1": 1}
          and "SCC|2004|7|288" not in votes)         # a name is never read from behind the PREVIOUS cite
    failed += not ok
    print(("PASS " if ok else "FAIL ") + "end to end: known cite agrees; unknown cite gets 2 supporting judgments", "" if ok else f"-> {dict(cnt)} {dict(votes)}")
    n = len(cases) + 1
    print(f"\n{n - failed}/{n} checks passed")
    return 1 if failed else 0


# ---- main --------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--write", action="store_true", help="(re)create table citation_name_alias")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    from registry.resolve_citations import Resolver          # imported here so --selftest needs no database

    con = duckdb.connect(DB_PATH, read_only=True)
    reg = con.execute("SELECT authority_id, title, year FROM authority_registry").fetchall()
    tier2 = {r[0] for r in con.execute("SELECT authority_id FROM authority_registry WHERE in_tier2").fetchall()}
    con.close()
    title_of = {x[0]: x[1] for x in reg}
    judgments, seen = {}, set()
    for f in sorted(glob.glob("data/parsed/year=*/*.json")):
        aid = f.split("/")[-1][:-5]
        if aid in tier2 and aid not in seen:
            seen.add(aid)
            judgments[aid] = [p["text"] for p in json.load(open(f))["paragraphs"]]

    cnt, differ, votes, example = evaluate(judgments, build_index(reg), Resolver().resolve)
    print(f"judgments read: {len(judgments):,}")
    for g in ("RESOLVED", "UNKNOWN"):
        print(g, {k[1]: v for k, v in sorted(cnt.items()) if k[0] == g})
    u, c = cnt[("RESOLVED", "UNIQUE")], cnt[("RESOLVED", "UNIQUE agrees")]
    print(f"\nprecision on cites whose answer is known: {c}/{u} = {c / u:.1%}" if u else "\nno unique matches on known cites")
    print("(a disagreement may be a wrong headnote alias, not a wrong name match: read the pairs below)")
    for w in differ[:12]:
        print("  ", w[:4], "| name match:", (title_of.get(w[3]) or "")[:45], "| existing alias:", (title_of.get(w[4]) or "")[:45])
    out = Path("data/interim")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"key": w[0], "name": w[1], "second_party": w[2], "name_match_id": w[3], "name_match_title": title_of.get(w[3]),
                   "alias_id": w[4], "alias_title": title_of.get(w[4]), "which_is_right": ""} for w in differ]
                 ).to_csv(out / "name_vs_alias_disagreements_run.csv", index=False)
    print(f"\nall {len(differ)} disagreements -> data/interim/name_vs_alias_disagreements_run.csv (labelled file is never overwritten)")

    rows = []
    for key, cands in votes.items():
        for aid, srcs in cands.items():
            rows.append({"alias_key": key, "authority_id": aid, "n_candidates": len(cands), "support": len(srcs),
                         "basis": "name+year", "example_name": example[(key, aid)]})
    df = pd.DataFrame(rows, columns=["alias_key", "authority_id", "n_candidates", "support", "basis", "example_name"])
    print(f"\nunknown SC keys that would get a name+year link: {df['alias_key'].nunique():,} "
          f"| with exactly one candidate: {df[df['n_candidates'] == 1]['alias_key'].nunique():,}")
    print(df.sort_values("support", ascending=False).head(10).to_string(index=False))
    if a.write:
        db = duckdb.connect(DB_PATH)
        db.execute("DROP TABLE IF EXISTS citation_name_alias")
        db.execute("""CREATE TABLE citation_name_alias (alias_key VARCHAR, authority_id VARCHAR, n_candidates INTEGER,
                      support INTEGER, basis VARCHAR, example_name VARCHAR)""")
        db.register("df", df)
        db.execute("INSERT INTO citation_name_alias SELECT * FROM df")
        db.close()
        print(f"\nwrote {len(df):,} rows to citation_name_alias")
    else:
        print("\n(read-only: nothing written; add --write to create citation_name_alias)")


if __name__ == "__main__":
    main()