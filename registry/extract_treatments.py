"""
registry/extract_treatments.py

Automatic treatment-candidate extraction (no manual labelling).
  python registry/extract_treatments.py --selftest
  python registry/extract_treatments.py [--review 40] [--sample 30]

Writes tables treatment_candidate (deduplicated) and treatment_summary to data/registry.duckdb.
Does NOT change authority_registry.status. Patterns are deliberately narrow (built from ~30 real sentences
read in this project), so precision should be decent and RECALL IS LOW. Precision is not measured yet.
"""
import argparse
import collections
import glob
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

from registry.citations import extract_citations
from registry.resolve_citations import Resolver

DB_PATH = "data/registry.duckdb"
SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z“\"(])")

TREAT = {
    "OVERRULED": re.compile(r"\boverrul(?:ed|es|ing)\b", re.I),
    "PER_INCURIAM": re.compile(r"\bper\s+incuriam\b", re.I),
    "DOUBTED": re.compile(
        r"\bdoubted\s+(?:the\s+)?(?:correctness|view|decision|ratio|judgment|law)\b"
        r"|\b(?:cast|casts|expressed|raised|raising)\s+(?:a\s+)?doubts?\s+(?:on|about|over|as\s+to)\b", re.I),
    "REFERRED_LARGER_BENCH": re.compile(
        r"\brefer(?:red|ring|ence)?\b[^.;]{0,60}\blarger\s+bench\b"
        r"|\blarger\s+bench\b[^.;]{0,40}\bfor\s+(?:reconsideration|consideration|decision)", re.I),
    "DISTINGUISHED": re.compile(
        r"\b(?:is|are|was|were|be|clearly|stands)\s+(?:(?:also|clearly|thus)\s+){0,2}distinguish(?:ed|able)\b", re.I),
    "FOLLOWED": re.compile(
        r"\bfollow(?:ed|s|ing)\s+(?:the\s+)?(?:decision|view|ratio|judgment|law\s+laid\s+down|dictum)\b"
        r"|\b(?:was|were)\s+followed\b", re.I),
}
WEIGHT = {"OVERRULED": 5, "PER_INCURIAM": 5, "DOUBTED": 4, "REFERRED_LARGER_BENCH": 4, "DISTINGUISHED": 1, "FOLLOWED": 1}
IMPORTANT = {"OVERRULED", "PER_INCURIAM", "DOUBTED", "REFERRED_LARGER_BENCH"}

PROSPECTIVE = re.compile(r"prospective\s+overrul", re.I)
AS_DISTINGUISHED = re.compile(r"\bas\s+distinguished\s+from\b", re.I)
NEG = re.compile(r"\b(?:not|never|nor|neither|no)\b[^.;]{0,25}$", re.I)
COND = re.compile(r"\b(?:if|whether|unless|would|could|may|might|prayer|prays?|seeks?|sought|contention)\b[^.;]{0,60}$", re.I)
COND_NEED = re.compile(r"\b(?:needs?|has|have|ought)\s+to\s+be\b[^.;]{0,30}$|\bshould\s+be\b[^.;]{0,30}$", re.I)
COUNSEL = re.compile(r"\b(?:contend(?:ed|s)?|submit(?:ted|s)?|argu(?:ed|es)|urged?|plead(?:ed|s)|counsel)\b", re.I)
DEFINITION = re.compile(r"[‘“'\"]\s*per\s+incuriam|\bare\s+those\s+decisions|\bconcept\b", re.I)
HISTORY = re.compile(r"\b(?:was|were)\s+referred\s+on\b|\bmade\s+a\s+reference\b|\bhad\s+(?:been\s+)?(?:referred|doubted|overruled)\b", re.I)
QUOTED_SRC = re.compile(r"\((?:SCC|AIR)\s+p", re.I)
ACT = re.compile(r"\b(?:we|this\s+court|it\s+is\s+held|hereby|to\s+the\s+extent)\b", re.I)
HARD = {"NEG", "COND", "DEFINITION", "COUNSEL"}
SOFT = {"QUOTE", "HISTORY"}
TIER_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def analyse(s: str) -> list[dict]:
    """Treatment phrases in one sentence, each with its flags."""
    out = []
    for name, rx in TREAT.items():
        if name == "OVERRULED" and PROSPECTIVE.search(s):
            continue
        if name == "DISTINGUISHED" and AS_DISTINGUISHED.search(s):
            continue
        m = rx.search(s)
        if not m:
            continue
        before = s[:m.start()]
        flags = set()
        if NEG.search(before):
            flags.add("NEG")
        if COND.search(before) or (name != "REFERRED_LARGER_BENCH" and COND_NEED.search(before)):
            flags.add("COND")
        if COUNSEL.search(s):
            flags.add("COUNSEL")
        if DEFINITION.search(s):
            flags.add("DEFINITION")
        if HISTORY.search(s):
            flags.add("HISTORY")
        if before.count("“") > before.count("”") or QUOTED_SRC.search(s):
            flags.add("QUOTE")
        if ACT.search(s):
            flags.add("ACT")
        out.append({"treatment": name, "flags": flags})
    return out


def tier_of(flags: set, n_cites: int, basis: str) -> str:
    if flags & HARD:
        return "LOW"
    if flags & SOFT:
        return "MEDIUM" if "ACT" in flags else "LOW"
    t = "HIGH" if "ACT" in flags else "MEDIUM"
    if t == "HIGH" and (n_cites > 2 or basis == "prev_sentence"):
        t = "MEDIUM"
    return t


def selftest() -> int:
    cases = [
        ("Baburav Vishnu Javalkar and Ors., (2015) 7 SCC 321, taking contrary view, is per incuriam in view of the larger Bench decision in Pandurang v.",
         [("PER_INCURIAM", set())]),
        ("Severn Trent Water Purification Inc. and others (2013) 1 SCC 641, observed that Sukanya Holdings was not overruled.",
         [("OVERRULED", {"NEG"})]),
        ("Basheer, (2014) 10 SCC 473 has to be retrospective unless the judicial tool of “prospective overruling” is applied.", []),
        ("If S P Gupta has to be overruled, this could be only done by a Bench comprising of more than seven judges; 17 (1993) 4 SCC 441",
         [("OVERRULED", {"COND"})]),
        ("For the aforesaid reasons, we are of the view that the matter needs to be referred to a larger Bench for reconsideration of the issue",
         [("REFERRED_LARGER_BENCH", set())]),
        ("Bharat Sanchar Nigam Limited (2014) 3 SCC 304, where two Judge Bench has made a reference to a larger Bench.",
         [("REFERRED_LARGER_BENCH", {"HISTORY"})]),
        ("The above case is also clearly distinguishable and not applicable in the facts of the present case.",
         [("DISTINGUISHED", set())]),
        ("a presumption of law, as distinguished from presumption of facts.", []),
        ("disagreeing with the High Court which had doubted the credibility of a child witness, it was observed", []),
        ("State of Madhya Pradesh (2016) 6 SCC 387, a two-Judge Bench, doubted the decision of Sree Balaji Nagar Residential Assn. v.",
         [("DOUBTED", set())]),
        ("‘Per incuriam’ are those decisions given in ignorance or forgetfulness of some inconsistent statutory provision",
         [("PER_INCURIAM", {"DEFINITION"})]),
    ]
    failed = 0
    for text, want in cases:
        got = [(h["treatment"], h["flags"] - {"ACT"}) for h in analyse(text)]
        ok = got == want
        failed += not ok
        print(("PASS " if ok else "FAIL ") + text[:70], "" if ok else f"-> {got} wanted {want}")
    print(f"\n{len(cases) - failed}/{len(cases)} checks passed")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--review", type=int, default=40, help="rows in the optional top-priority review CSV")
    ap.add_argument("--sample", type=int, default=0, help="also write N random HIGH rows to estimate precision")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    con = duckdb.connect(DB_PATH, read_only=True)
    reg = con.execute("SELECT authority_id, bench_size FROM authority_registry WHERE in_tier2").fetchdf()
    con.close()
    src_bench = {r.authority_id: (None if pd.isna(r.bench_size) else int(r.bench_size)) for r in reg.itertuples()}

    R = Resolver()
    raw, cite_count, stats, seen = [], collections.Counter(), collections.Counter(), set()
    for f in sorted(glob.glob("data/parsed/year=*/*.json")):
        aid = f.split("/")[-1][:-5]
        if aid not in src_bench or aid in seen:
            continue
        seen.add(aid)
        for p in json.load(open(f))["paragraphs"]:
            text = p["text"]
            for c in extract_citations(text):
                cite_count[c.key] += 1
            sents = SPLIT.split(text)
            for i, s in enumerate(sents):
                hits = analyse(s)
                if not hits:
                    continue
                stats["sentences_with_treatment"] += 1
                pairs, basis = R.resolve_text(s), "same_sentence"
                if not pairs and i > 0:
                    pairs, basis = R.resolve_text(sents[i - 1]), "prev_sentence"
                pairs = [(c, r) for c, r in pairs
                         if not (r.status == "RESOLVED" and r.candidates[0]["authority_id"] == aid)]
                if not pairs:
                    stats["no_target"] += 1
                    continue
                for h in hits:
                    for c, res in pairs:
                        top = res.candidates[0] if res.candidates else None
                        raw.append({
                            "source": aid, "para_no": p["para_no"], "treatment": h["treatment"],
                            "tier": tier_of(h["flags"], len(pairs), basis),
                            "flags": ",".join(sorted(h["flags"] - {"ACT"})), "target_key": c.key,
                            "resolution": res.status, "target_authority": top["authority_id"] if top else None,
                            "n_target_candidates": len(res.candidates),
                            "target_bench": top["bench_size"] if top else None,
                            "source_bench": src_bench[aid], "basis": basis, "n_cites": len(pairs),
                            "sentence": " ".join(s.split())[:400],
                        })
    print(f"judgments {len(seen):,} | sentences with a treatment phrase {stats['sentences_with_treatment']:,} | "
          f"no citation to attach {stats['no_target']:,} | candidate rows before dedupe {len(raw):,}")

    # ---- dedupe: one row per (source judgment, cited key, treatment) ----
    groups = collections.defaultdict(list)
    for r in raw:
        groups[(r["source"], r["target_key"], r["treatment"])].append(r)
    rows = []
    for rs in groups.values():
        rs.sort(key=lambda r: TIER_RANK[r["tier"]])
        best = dict(rs[0])
        best["mentions"] = len(rs)
        best["evidence"] = json.dumps(list(dict.fromkeys(r["sentence"] for r in rs))[:2], ensure_ascii=False)
        del best["sentence"]
        res_f = {"RESOLVED": 1.0, "AMBIGUOUS": 0.5, "UNKNOWN": 0.3}[best["resolution"]]
        tier_f = {"HIGH": 1.0, "MEDIUM": 0.5, "LOW": 0.1}[best["tier"]]
        bonus = 1.0 if best["target_bench"] is not None else 0.0
        best["priority"] = round(WEIGHT[best["treatment"]] * res_f * tier_f * (1 + math.log1p(cite_count[best["target_key"]])) + bonus, 3)
        sb, tb = best["source_bench"], best["target_bench"]
        best["bench_check"] = "UNKNOWN" if sb is None or tb is None else ("SOURCE_SMALLER" if sb < tb else "OK")
        rows.append(best)
    df = pd.DataFrame(rows)
    print(f"after dedupe: {len(df):,} rows")

    # ---- cross-judgment corroboration ----
    summ = []
    for (tk, tr), g in df.groupby(["target_key", "treatment"]):
        hi = g[g["tier"] == "HIGH"]["source"].nunique()
        ids = g["target_authority"].dropna()
        summ.append({
            "target_key": tk, "treatment": tr, "target_authority": ids.iloc[0] if len(ids) else None,
            "resolution": g["resolution"].iloc[0], "n_sources": g["source"].nunique(), "n_high_sources": hi,
            "evidence_level": "CORROBORATED" if hi >= 2 else ("SINGLE_HIGH" if hi == 1 else "WEAK"),
            "max_priority": float(g["priority"].max()),
        })
    sm = pd.DataFrame(summ)

    db = duckdb.connect(DB_PATH)
    for name, frame in (("treatment_candidate", df), ("treatment_summary", sm)):
        db.execute(f"DROP TABLE IF EXISTS {name}")
        db.register("frame", frame)
        db.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
        db.unregister("frame")
    db.close()

    print("\nrows by treatment x tier:")
    print(pd.crosstab(df["treatment"], df["tier"]).to_string())
    imp = sm[sm["treatment"].isin(IMPORTANT)]
    print("\nimportant treatments, evidence level (distinct cited targets):")
    print(pd.crosstab(imp["treatment"], imp["evidence_level"]).to_string())
    print("\nbench_check on important rows:", df[df["treatment"].isin(IMPORTANT)]["bench_check"].value_counts().to_dict())

    top = df[df["treatment"].isin(IMPORTANT) & df["tier"].isin(["HIGH", "MEDIUM"])].sort_values("priority", ascending=False)
    out = Path("data/interim"); out.mkdir(parents=True, exist_ok=True)
    top.head(a.review).to_csv(out / "treatment_review_top.csv", index=False)
    print(f"\ntop {min(a.review, len(top))} priority rows -> data/interim/treatment_review_top.csv (optional spot check)")
    if a.sample:
        hi = df[df["tier"] == "HIGH"]
        hi.sample(min(a.sample, len(hi)), random_state=11).to_csv(out / "treatment_precision_sample.csv", index=False)
        print(f"{min(a.sample, len(hi))} random HIGH rows -> data/interim/treatment_precision_sample.csv")
    print("\ntop 8 by priority:")
    for r in top.head(8).itertuples():
        print(f"  {r.priority:>6}  {r.treatment:<22} {r.tier:<6} {r.source} -> {r.target_key} ({r.resolution})  flags=[{r.flags}]")


if __name__ == "__main__":
    main()