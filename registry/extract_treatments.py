"""
registry/extract_treatments.py

Automatic treatment-candidate extraction (no manual labelling).
  python registry/extract_treatments.py --selftest
  python registry/extract_treatments.py [--review 40] [--sample 30]

Writes tables treatment_candidate (deduplicated) and treatment_summary to data/registry.duckdb.
Does NOT change authority_registry.status.

What a row means: "judgment SOURCE contains a sentence saying TARGET was followed / distinguished /
overruled / doubted / held per incuriam / referred to a larger bench". It does NOT say SOURCE did it:
the sentence may narrate or quote another judgment. A human sets status_set_by.

Which citation is the OBJECT? Only one side of the phrase:
  active voice   "overruling the decision in X [cite]"        -> cite AFTER the phrase
  passive voice  "X [cite] ... stand overruled"               -> cite BEFORE the phrase
  "held an earlier judgment to be per incuriam"               -> the object sits between "held" and "to be"
A citation on the other side is the ACTOR ("X [cite] has overruled Y") and is never attached.
Parallel citations of one case (SCC + AIR + SCR) are ONE target.
Recall is low on purpose: an object that is only NAMED (no citation) is not attached here.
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

DB_PATH = "data/registry.duckdb"
SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z“\"(])")
QUICK = re.compile(r"overrul|incuriam|doubt|larger\s+bench|distinguish|follow", re.I)

TREAT = {
    "OVERRULED": re.compile(r"\boverrul(?:e|ed|es|ing)\b", re.I),          # "overrule" (base form) added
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
        r"|\b(?:was|were)\s+followed\b(?!\s+by\s+(?:some|other|certain|any|these|those|the\s+(?:words?|expressions?|phrases?))\b)", re.I),
}
WEIGHT = {"OVERRULED": 5, "PER_INCURIAM": 5, "DOUBTED": 4, "REFERRED_LARGER_BENCH": 4, "DISTINGUISHED": 1, "FOLLOWED": 1}
IMPORTANT = {"OVERRULED", "PER_INCURIAM", "DOUBTED", "REFERRED_LARGER_BENCH"}

# ---- flags -------------------------------------------------------------------------------------------
PROSPECTIVE = re.compile(r"prospective\s+overrul", re.I)
AS_DISTINGUISHED = re.compile(r"\bas\s+distinguished\s+from\b", re.I)
NEG = re.compile(r"\b(?:not|never|nor|neither|no)\b[^.;]{0,25}$|\b(?:cannot|can't|nothing|unable)\b[^.;]{0,70}$", re.I)
COND = re.compile(r"\b(?:if|whether|unless|would|could|may|might|prayer|prays?|seeks?|sought|contention)\b[^.;]{0,60}$", re.I)
COND_NEED = re.compile(r"\b(?:needs?|has|have|ought)\s+to\s+be\b[^.;]{0,30}$|\bshould\s+be\b[^.;]{0,30}$", re.I)
COUNSEL = re.compile(
    r"\b(?:contend(?:ed|s)?|contentions?|submit(?:ted|s)?|submissions?|argu(?:ed|es)|urged?|plead(?:ed|s)|counsel|given\s+up|gave\s+up"
    r"|fail\s+to\s+see|according\s+to\s+(?:the\s+)?(?:appellants?|respondents?|petitioners?)|relian(?:ce|t)|relied|relies|relying)\b"
    r"|\bhow\s+can\b[^.;]{0,80}\bbe\s+said\b", re.I)
DEFINITION = re.compile(
    r"[‘“'\"]\s*per\s+incuriam|\bare\s+those\s+decisions|\bconcept\b|\bincuria\b|\bas\s+to\s+per\s+incuriam", re.I)
HISTORY = re.compile(r"\b(?:was|were)\s+referred\s+on\b|\bmade\s+a\s+reference\b|\bhad\s+(?:been\s+)?(?:referred|doubted|overruled)\b", re.I)
QUOTED_SRC = re.compile(r"\((?:SCC|AIR)\s+p", re.I)
REJECTED = re.compile(
    r"\b(?:reject(?:ed|s|ing)?|declin(?:ed|es|ing)|refus(?:ed|es|ing)|dismiss(?:ed|es|ing))\b[^.;]{0,40}\breference\b"
    r"|\breference\b[^.;]{0,40}\b(?:was|were|stood)\s+(?:rejected|declined|refused|dismissed)\b", re.I)
ACT = re.compile(r"\b(?:we|this\s+court|it\s+is\s+held|hereby|to\s+the\s+extent)\b", re.I)
DISAGREE = re.compile(r"\b(?:not\s+subscribe|disagree\w*|do(?:es)?\s+not\s+agree|not\s+(?:able\s+to\s+)?agree)\b", re.I)
HARD = {"NEG", "COND", "DEFINITION", "COUNSEL"}
SOFT = {"QUOTE", "HISTORY"}
TIER_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}

# ---- who is the object? --------------------------------------------------------------------------------
BE_BEFORE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|stand|stands|stood|get|gets)\s+"
    r"(?:(?:also|clearly|thus|hereby|now|already|further|accordingly|later|subsequently|since|finally|ultimately|"
    r"eventually|expressly|impliedly|specifically|not|never)\s+){0,2}$", re.I)
HELD_OBJ = re.compile(
    r"\b(?:held|holding|holds|hold|declared|declaring|found|treated|considered|termed|regarded|said)\b"
    r"(?P<obj>[^.;]{0,100}?)\s+(?:to\s+be|as)\s*$", re.I)
ADJ_BEFORE = re.compile(r"\b(?:the|this|that|a|its|their)\s+$", re.I)
OBJ_NOUN = re.compile(
    r"\s*(?:(?:the|an?|this|that|its|their|said|earlier|previous|aforesaid|above)\s+)*"
    r"(?:judg(?:e)?ments?|decisions?|views?|ratio|dictum|cases?|rulings?|holdings?|precedents?|"
    r"authorit(?:y|ies)|law|observations?)\b", re.I)
DEMO_START = re.compile(r"\s*(?:This|That|These|Those|Such|It|Both|The\s+(?:said|above|aforesaid|earlier|former|latter))\b")
WIN_BEFORE, WIN_AFTER = 260, 200
# a named object ("the judgment of Ramesh ...") between a cite and a passive phrase => that cite is the ACTOR
INTERVENING = re.compile(r"\b(?:judg(?:e)?ments?|decisions?|cases?|views?|rulings?)\s+(?:of|in)\s+(?:the\s+)?[A-Z‘“'\"]")

# ---- short case names ("Pune Municipal Corporation (supra)"): the full cite is printed earlier in the SAME judgment ----
PARTY = re.compile(
    r"(?P<p1>(?:[A-Z][\w.&’'\-()]*\s+){1,6}?)(?:v\.|vs\.?|versus)\s+"
    r"(?:(?!\bv\.|\bvs\.?)[^;\[\]]){2,90}?[\s,:\[(]*$")
NAME_LEAD = re.compile(r"^(?:(?:The|In|See|Also|Thus|However|Following|Like|And)\s+)+")
NAME_GENERIC = re.compile(r"^(?:the\s+)?(?:state|union|commissioner|collector|chief)\b", re.I)
RESPONDENT = re.compile(r"(?:\bv\.|\bvs\.?|\bversus)\s*$", re.I)        # "Koushal v.Naz Foundation": a respondent, not the object
# ---- sentences and citation clusters ----------------------------------------------------------------------
_INITIALS_END = re.compile(r"(?:^|[\s(\[“\"‘'])(?:[A-Z]\.){1,3}$")
_TITLE_END = re.compile(r"(?:^|[\s(\[“\"‘'])(?:Mr|Mrs|Ms|Dr|Smt|Shri|Sri|No|Nos|vs|v|Messrs|Hon|St)\.$")
GAP = re.compile(r"[\s:=;,\[\]()]*")
# parallel series cites that sit between two parallel citations and are not captured themselves
SERIES = re.compile(
    r"(?:\(\d{4}\)\s*\d{0,3}\s*|\d{4}\s*)?(?:SCC\s*\([A-Za-z&. ]{1,8}\)|Cri\.?\s*L\.?J\.?|JT|SCALE)"
    r"\s*(?:\(\d{4}\)\s*)?\d{0,4}\s*(?:SC\s*)?\d{0,5}")


def split_sentences(text: str) -> list[tuple[str, int]]:
    """(sentence, start offset). Does not split after initials ('G.C. Roy') or titles ('Mr.', 'v.')."""
    spans, last = [], 0
    for m in SPLIT.finditer(text):
        spans.append((last, m.start()))
        last = m.end()
    spans.append((last, len(text)))
    out: list[tuple[int, int]] = []
    for a, b in spans:
        if out:
            prev = text[out[-1][0]:out[-1][1]]
            if _INITIALS_END.search(prev) or _TITLE_END.search(prev):
                out[-1] = (out[-1][0], b)
                continue
        out.append((a, b))
    return [(text[a:b], a) for a, b in out]


def clusters(s: str, cites: list) -> list[list]:
    """Group parallel citations of ONE case: neighbours of DIFFERENT kinds (SCC + AIR + SCR) with only
    punctuation or a series cite between them. Two SCC cites are two cases."""
    out: list[list] = []
    for c in cites:
        if out:
            prev = out[-1][-1]
            gap = SERIES.sub(" ", s[prev.end:c.start])
            if prev.kind != c.kind and GAP.fullmatch(gap):
                out[-1].append(c)
                continue
        out.append([c])
    return out


def _side(name: str, m, before: str) -> str:
    g = m.group(0).lower()
    if name == "OVERRULED":
        return "before" if BE_BEFORE.search(before) else "after"
    if name == "FOLLOWED":
        return "before" if re.match(r"(?:was|were)\b", g) else "after"
    if name == "DISTINGUISHED":
        return "before"
    if name == "PER_INCURIAM":
        return "held" if HELD_OBJ.search(before) else "before"
    return "after"                       # DOUBTED, REFERRED_LARGER_BENCH


def analyse(s: str, in_quote: bool = False) -> list[dict]:
    """Treatment phrases in one sentence, each with flags, the side its object is on, and the regex match."""
    out = []
    for name, rx in TREAT.items():
        if name == "OVERRULED" and PROSPECTIVE.search(s):
            continue
        if name == "DISTINGUISHED" and AS_DISTINGUISHED.search(s):
            continue
        for m in rx.finditer(s):
            before = s[:m.start()]
            if name == "FOLLOWED" and m.group(0).lower().startswith("following") and ADJ_BEFORE.search(before):
                continue                         # "the following view": an adjective
            side = _side(name, m, before)
            if name == "OVERRULED" and side == "after" and not OBJ_NOUN.match(s, m.end()):
                continue                         # "overruled the appellants' objections / the order": not case law
            flags = set()
            if NEG.search(before) or DISAGREE.search(s) or (name == "REFERRED_LARGER_BENCH" and REJECTED.search(s)):
                flags.add("NEG")
            if COND.search(before) or (name != "REFERRED_LARGER_BENCH" and COND_NEED.search(before)):
                flags.add("COND")
            if COUNSEL.search(s):
                flags.add("COUNSEL")
            if DEFINITION.search(s):
                flags.add("DEFINITION")
            if HISTORY.search(s):
                flags.add("HISTORY")
            if in_quote or before.count("“") > before.count("”") or QUOTED_SRC.search(s):
                flags.add("QUOTE")
            if ACT.search(s):
                flags.add("ACT")
            out.append({"treatment": name, "flags": flags, "side": side, "m": m})
            break
    return out


def object_clusters(name: str, m, s: str, cls: list[list]) -> list[list]:
    before = s[:m.start()]
    side = _side(name, m, before)
    if side == "held":
        h = HELD_OBJ.search(before)
        lo, hi = h.start("obj"), h.end("obj")
        return [cl for cl in cls if cl[0].start >= lo and cl[-1].end <= hi]
    if side == "before":
        return [cl for cl in cls
                if cl[-1].end <= m.start() and m.start() - cl[-1].end <= WIN_BEFORE
                and not INTERVENING.search(s[cl[-1].end:m.start()])]
    return [cl for cl in cls if cl[0].start >= m.end() and cl[0].start - m.end() <= WIN_AFTER]


def norm_name(p1: str) -> str:
    k = re.sub(r"\([^)]*\)|\bby\s+lrs?\.?|\bthrough\b.*", " ", NAME_LEAD.sub("", p1.strip()), flags=re.I)
    return " ".join(k.split()).strip(" .,").lower()


def doc_names(paras: list[str]) -> dict:
    """short first-party name -> the citation cluster printed right after it in THIS judgment.
    Names that point at two different clusters, one-word names and generic names ('State of ...') are dropped."""
    seen: dict = {}
    bad: set = set()
    for text in paras:
        for cl in clusters(text, extract_citations(text)):
            m = PARTY.search(text[max(0, cl[0].start - 150):cl[0].start])
            if not m:
                continue
            k = norm_name(m.group("p1"))
            if len(k.split()) < 2 or len(k) < 6 or NAME_GENERIC.match(k):
                continue
            if k in seen and [c.key for c in seen[k]] != [c.key for c in cl]:
                bad.add(k)
            seen.setdefault(k, cl)
    return {k: v for k, v in seen.items() if k not in bad}


def name_object(s: str, h: dict, names: dict):
    """The cluster of the nearest known short name on the OBJECT side of the treatment phrase, or None."""
    low, m, found = s.lower(), h["m"], []
    for k in names:
        for x in re.finditer(r"\b" + re.escape(k) + r"\b", low):
            if RESPONDENT.search(low[max(0, x.start() - 12):x.start()]):
                continue
            if h["side"] == "after":
                if x.start() >= m.end() and x.start() - m.end() <= WIN_AFTER:
                    found.append((x.start() - m.end(), k))
            elif x.end() <= m.start() and m.start() - x.end() <= WIN_BEFORE:
                found.append((m.start() - x.end(), k))
    return names[min(found)[1]] if found else None


def hits_with_targets(s: str, prev_text: str = "", in_quote: bool = False, names: dict | None = None) -> list[dict]:
    """Treatment hits of one sentence, each with the citation clusters that are its OBJECT."""
    cls = clusters(s, extract_citations(s))
    hits = analyse(s, in_quote)
    if any(h["treatment"] in IMPORTANT for h in hits):       # "we overrule X ... following the judgment in X"
        hits = [h for h in hits if h["treatment"] in IMPORTANT]
    out = []
    for h in hits:
        objs, basis = object_clusters(h["treatment"], h["m"], s, cls), "same_sentence"
        if not objs and h["side"] == "before" and prev_text and DEMO_START.match(s):
            pc = clusters(prev_text, extract_citations(prev_text))      # "This decision was later overruled"
            if pc:
                objs, basis = [pc[-1]], "prev_sentence"
        if not objs and names:                                   # "Pune Municipal Corporation (supra)": no citation in this sentence
            t = name_object(s, h, names)
            if t:
                objs, basis = [t], "name"
        out.append({**h, "objs": objs, "basis": basis})
    return out


def tier_of(flags: set, n_objects: int, basis: str) -> str:
    if flags & HARD:
        return "LOW"
    if flags & SOFT:
        return "MEDIUM" if "ACT" in flags else "LOW"
    t = "HIGH" if "ACT" in flags else "MEDIUM"
    if t == "HIGH" and (n_objects > 1 or basis != "same_sentence"):       # a name or previous-sentence link is never HIGH
        t = "MEDIUM"
    return t


# ---- self-test ----------------------------------------------------------------------------------------------
def selftest() -> int:
    phrase_cases = [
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
        # ---- real sentences from the HIGH tier / dropped sentences ----
        ("Synthetics and Chemicals Ltd., (1991) 4 SCC 139, as to per incuriam this court has observed: “40. ‘Incuria literally means ‘carelessness’.",
         [("PER_INCURIAM", {"DEFINITION"})]),
        ("We may at the outset record that the petitioners have given up and not raised the contention that the decision authored by one of us (Uday Umesh Lalit, J.) in Orissa Lift Irrigation Corporation Limited- I is per incuriam for the ratio is contrary to the decisi",
         [("PER_INCURIAM", {"COUNSEL"})]),
        ("However, I may not subscribe to the views of my learned brothers that the judgment in Pune Municipal Corporation (supra) is rendered per incuriam.",
         [("PER_INCURIAM", {"NEG"})]),
        ("The appropriate authority overruled the appellants’ objections and directed compulsory purchase of the suit land by the Central Government.", []),
        ("Bagai, learned Advocate that the High Court had overruled the order dated 24.02.2004 passed by this Court, is totally incorrect.", []),
        ("State of U.P. [(2013) 11 SCC 476 : AIR 2013 SC 52], in which, after analysing various decisions on the point, this Court endorsed the following view taken in Onkar Nath Mishra v.", []),
        ("We overrule the judgment of this Court in Air India case [(1997) 9 SCC 377] prospectively.", [("OVERRULED", set())]),
        ("Similar questions for reference to a larger bench had arisen in the case of Abdul Rahim Ismail C. Rahimtoola v. State of Bombay, AIR 1959 SC 1315,wherein this Court rejected the reference as the questions sought to be referred were already settled by an earlier five judge bench.",
         [("REFERRED_LARGER_BENCH", {"NEG"})]),
        ("(1989) 1 SCC 164, this Court set out definition sections where the expression “means” was followed by some words, after which came the expression “and includes” followed by other words.", []),
        ("Question No.2 41 We having rejected the submission of learned counsel for the appellant that the judgment of Satyawati Sharma is per incuriam.",
         [("PER_INCURIAM", {"COUNSEL"})]),
        ("We fail to see that how can Satyawati Sharmajudgment be said as per incuriam.", [("PER_INCURIAM", {"COUNSEL"})]),
        ("The judgment of Satyawati Sharma cannot be held to be per incuriam either Gian Devi Anand case or Gauri Shanker case.",
         [("PER_INCURIAM", {"NEG"})]),
        ("There is nothing in the Satyawati Sharma judgment which can be said to be per incuriam.", [("PER_INCURIAM", {"NEG"})]),
        ("To refer the case to larger Bench, reliance was placed by the landowners on Sant Lal Gupta v. Modern Coop.",
         [("REFERRED_LARGER_BENCH", {"COUNSEL"})]),
    ]
    # (name, sentence, previous sentence, expected [(treatment, [cluster key tuples], basis)])
    SS = "same_sentence"
    target_cases = [
        ("shape: 'we followed the view laid down by' -> the cites before are the ACTOR",
         "Union of India, (2016) 14 SCC 536: (2016) 14 SCC 578 (2)] we respectfully followed the view laid down by a Constitution Bench of this Court in Naga People’s Movement of Human Rights v.",
         "", [("FOLLOWED", [], SS)]),
        ("'held an earlier judgment to be per incuriam': the cite is the actor",
         "Desai (2015) 6 SCC 412, referred to the expression “jurisdiction” occurring in Section 9A and held an earlier judgment of this Court to be per incuriam.",
         "", [("PER_INCURIAM", [], SS)]),
        ("'the following view' is not a treatment",
         "State of U.P. [(2013) 11 SCC 476 : (2012) 4 SCC (Cri) 21 : AIR 2013 SC 52] , in which, after analysing various decisions on the point, this Court endorsed the following view taken in Onkar Nath Mishra v.",
         "", []),
        ("passive overruled; AIR + series + SCR = ONE target",
         "State of U.P., AIR 1963 SC 1295 : (1963) 2 Cri LJ 329 : (1964) 1 SCR 332] , to the extent that they indicate to the contrary, stand overruled.",
         "", [("OVERRULED", [("AIR|1963|SC|1295", "SCR|1964|1|332")], SS)]),
        ("shape: doubted -> cite before is the referring case",
         "When Commissioner of Central Excise, Raipur v. Hindustan Safety Glass Works, (2015) 16 SCC 107 came up before this Court, a Bench of two learned judges doubted the correctness of the decision in SKF case and also International Auto.",
         "", [("DOUBTED", [], SS)]),
        ("shape: 'We overrule ... [cite] ... following the judgment' -> only OVERRULED, object after",
         "(4) We overrule the judgment of this Court in Air India case [(1997) 9 SCC 377] prospectively and declare that any direction for absorption of contract labour following the judgment in Air India case shall not be enforced.",
         "", [("OVERRULED", [("SCC|1997|9|377",)], SS)]),
        ("referred to a larger bench by an EARLIER case: no object",
         "Union of India and Others, (1989) 2 SCC 504, the Court noticed that on the issue, there are no decided cases of this Court, hence the Court observed that in the above view, the matter should be referred to a larger Bench.",
         "", [("REFERRED_LARGER_BENCH", [], SS)]),
        ("'X [cite] which has overruled Y': the cite is the overruler",
         "Chaudhary Engineers and Contractors, (2012) 3 SCC 495 which has overruled the judgment of this Court in Va Tech Escher Wyass Flovel Ltd. v.",
         "", [("OVERRULED", [], SS)]),
        ("distinguishable: parallel SCC + SCR = one target",
         "Assistant Collector of Central Excise, Allahabad [(1970) 2 SCC 820 : (1971) 2 SCR 92] are distinguishable on the facts and legislation which this Court was considering.",
         "", [("DISTINGUISHED", [("SCC|1970|2|820", "SCR|1971|2|92")], SS)]),
        ("active followed: object after",
         "Following the decision in Kunhayammed [(2000) 6 SCC 359] we are of the view that the dismissal of the special leave petition against the main judgment of the High Court would not constitute res judicata when a special leave petition is filed against the order.",
         "", [("FOLLOWED", [("SCC|2000|6|359",)], SS)]),
        ("passive followed: object before",
         "(2004) 6 SCC 714, was followed by another three-Judge Bench of this Court in Board of Secondary Education v.",
         "", [("FOLLOWED", [("SCC|2004|6|714",)], SS)]),
        ("passive overruled after 'This decision': object from the previous sentence",
         "This decision was later overruled by a larger Bench.",
         "The view was taken in Smith v. Jones, (2004) 6 SCC 714.",
         [("OVERRULED", [("SCC|2004|6|714",)], "prev_sentence")]),
        ("named objects, no citation: a hit with no target",
         "The three judge Bench decision in Mohd Saeed Siddiqui and the two judge Bench decision in Yogendra Kumar are overruled.",
         "", [("OVERRULED", [], SS)]),
        ("passive distinguished: a named object sits between the cite and the phrase -> the cite is the ACTOR",
         "Shri Salman Khurshid relies on the judgment of this Court in Board of Wakf, West Bengal & another vs. Anis Fatma Begum & another, (2010) 14 SCC 588, where suit filed before the Tribunal was held to be maintainable and the judgment of Ramesh Gobindram was distinguished.",
         "", [("DISTINGUISHED", [], SS)]),
    ]
    split_cases = [
        ("no split after initials and 'v.'",
         "In State of J&K this Court has followed the decision in G.C. Roy v. State of Orissa, (1992) 1 SCC 508. It also held the same.", 2),
        ("a normal split", "The appeal is allowed. The order is set aside.", 2),
    ]
    PUNE = ["In Pune Municipal Corporation v. Harakchand Misirimal Solanki, (2014) 3 SCC 183 the Court held X."]
    name_cases = [
        ("a short name with (supra) -> the full cite printed earlier in the same judgment", PUNE,
         "However, as Pune Municipal Corporation (supra) was a judgment by a bench of coordinate strength, we opined that decision is per incuriam.",
         [("PER_INCURIAM", [("SCC|2014|3|183",)], "name")]),
        ("a name that is the ACTOR (after a passive phrase) is not the object", PUNE,
         "The aforesaid judgment was subsequently overruled by the Constitution Bench in Pune Municipal Corporation (supra).",
         [("OVERRULED", [], SS)]),
        ("a name that is only the RESPONDENT of the sentence's case is not the object (Naz Foundation)",
         ["Naz Foundation v. Govt. of NCT of Delhi, 2009 SCC OnLine Del 1762 held Y."],
         "The judgment in Suresh Kumar Koushal & Anr. v.Naz Foundation & Ors. is hereby overruled for the reasons stated.",
         [("OVERRULED", [], SS)]),
    ]
    failed = 0
    for text, want in phrase_cases:
        got = [(h["treatment"], h["flags"] - {"ACT"}) for h in analyse(text)]
        ok = got == want
        failed += not ok
        print(("PASS " if ok else "FAIL ") + text[:70], "" if ok else f"-> {got} wanted {want}")
    for name, text, prev, want in target_cases:
        got = [(h["treatment"], [tuple(c.key for c in cl) for cl in h["objs"]], h["basis"])
               for h in hits_with_targets(text, prev)]
        ok = got == want
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name, "" if ok else f"\n     got    {got}\n     wanted {want}")
    for name, paras, text, want in name_cases:
        got = [(h["treatment"], [tuple(c.key for c in cl) for cl in h["objs"]], h["basis"])
               for h in hits_with_targets(text, "", False, doc_names(paras))]
        ok = got == want
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name, "" if ok else f"\n     got    {got}\n     wanted {want}")
    for name, text, n in split_cases:
        got = len(split_sentences(text))
        ok = got == n
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name, "" if ok else f"-> {got} sentences, wanted {n}")
    total = len(phrase_cases) + len(target_cases) + len(name_cases) + len(split_cases)
    print(f"\n{total - failed}/{total} checks passed")
    return 1 if failed else 0


# ---- main ----------------------------------------------------------------------------------------------------
STATUS_ORDER = {"RESOLVED": 0, "AMBIGUOUS": 1, "UNKNOWN": 2}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--review", type=int, default=40, help="rows in the optional top-priority review CSV")
    ap.add_argument("--sample", type=int, default=0, help="also write N random HIGH rows to estimate precision")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    from registry.resolve_citations import Resolver       # imported here so --selftest needs no database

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
        paras = json.load(open(f))["paragraphs"]
        names = doc_names([p["text"] for p in paras])
        for p in paras:
            text = p["text"]
            for c in extract_citations(text):
                cite_count[c.key] += 1
            sents = split_sentences(text)
            for i, (s, start) in enumerate(sents):
                if not QUICK.search(s):
                    continue
                in_quote = text[:start].count("“") > text[:start].count("”")
                hits = hits_with_targets(s, sents[i - 1][0] if i else "", in_quote, names)
                if not hits:
                    continue
                stats["sentences_with_treatment"] += 1
                wrote = False
                for h in hits:
                    for cl in h["objs"]:
                        results = [(c, R.resolve(c.key)) for c in cl]
                        c, res = min(results, key=lambda t: STATUS_ORDER[t[1].status])
                        top = res.candidates[0] if res.candidates else None
                        if res.status == "RESOLVED" and top["authority_id"] == aid:
                            continue                                  # a judgment citing itself
                        wrote = True
                        raw.append({
                            "source": aid, "para_no": p["para_no"], "treatment": h["treatment"],
                            "tier": tier_of(h["flags"], len(h["objs"]), h["basis"]),
                            "flags": ",".join(sorted(h["flags"] - {"ACT"})), "side": h["side"],
                            "target_key": c.key, "cluster_keys": " ; ".join(x.key for x in cl),
                            "resolution": res.status, "target_authority": top["authority_id"] if top else None,
                            "n_target_candidates": len(res.candidates),
                            "target_bench": top["bench_size"] if top else None,
                            "source_bench": src_bench[aid], "basis": h["basis"], "n_objects": len(h["objs"]),
                            "sentence": " ".join(s.split())[:400],
                        })
                if not wrote:
                    stats["no_target"] += 1
    print(f"judgments {len(seen):,} | sentences with a treatment phrase {stats['sentences_with_treatment']:,} | "
          f"no citation as OBJECT {stats['no_target']:,} | candidate rows before dedupe {len(raw):,}")
    if not raw:
        sys.exit("no candidate rows")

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