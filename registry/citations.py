"""
registry/citations.py - find reporter citations in judgment text and turn each into a normalised key.

Kinds (patterns taken from real snippets, see the self-test):
    SCC         (2006) 4 SCC 1                       -> SCC|2006|4|1
    AIR         AIR 1960 SC 675 / AIR 1954 Bombay 50 -> AIR|1960|SC|675 / AIR|1954|BOMBAY|50
    SCC_ONLINE  2012 SCC OnLine Del 4000             -> SCCOL|2012|DEL|4000
    SCR         [2018] 10 S.C.R. 1005                -> SCR|2018|10|1005
                [1993] 1 Suppl. SCR 607              -> SCR|1993|SUPP1|607   (registry: "[1959] SUPP. 1 S.C.R. 133")
                [1966] SCR 145 (no volume)           -> SCR|1966||145        (resolver matches by year + page range)
    INSC        2024 INSC 744 / 2018INSC696          -> INSC|2024|744

This module reads no files. Matching a key to an authority_id is a separate step.
Only formats that were actually seen are matched. Anything else is MISSED ON PURPOSE;
run the coverage report to see what is being missed before adding a pattern.

    python registry/citations.py                          self-test
    python registry/citations.py --coverage --year 2018   which "SCC" / "AIR" mentions are not captured
"""
import argparse
import glob
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass

YEAR = r"(?:19|20)\d{2}"
SCC_TAIL = r"SCC\s*,?\s+(\d{1,4})\b"            # "SCC 1" and "SCC, 1"
GLUE = r"(?<!\d)(?:\d{1,2})?"                   # a footnote number glued in front: "41980 Supp SCC 183"

# (2006) 4 SCC 1   (2006) 8SCC 254   (2014) 12 SCC, 133   also inside brackets: [(1980) 2 SCC 341]
SCC_RE = re.compile(rf"[\(\[]\s*({YEAR})\s*[\)\]]\s*(\d{{1,3}})\s*{SCC_TAIL}")
# 1974) 2 SCC 777   (opening bracket lost in the PDF text)
SCC_LOST_RE = re.compile(rf"(?<!\d)({YEAR})\)\s*(\d{{1,3}})\s*{SCC_TAIL}")
# 2018 (7) SCC 225   1970(1) SCC 509   22001 (2) SCC 570 (year first, volume in brackets, maybe a glued footnote number)
SCC_YV_RE = re.compile(rf"{GLUE}({YEAR})\s*\(\s*(\d{{1,3}})\s*\)\s*{SCC_TAIL}")
# 2012 3 SCC 1   (year and volume with no brackets at all)
SCC_BARE_RE = re.compile(rf"(?<!\d)({YEAR})\s+(\d{{1,3}})\s+{SCC_TAIL}")
# (1993) Supp. 1 SCC 96   1992 Supp (3) SCC 217   1981 Supp SCC 87   (1985) Suppl. SCC 205   1992 (Supp) 3 SCC 217
SCC_SUPP_RE = re.compile(
    rf"{GLUE}\(?\s*({YEAR})\s*\)?\s*\(?\s*Suppl?\.?\s*\)?\s*(?:\(\s*(\d{{1,3}})\s*\)|(\d{{1,3}}))?\s*{SCC_TAIL}")
# 2011 AIR SCW 2383   (AIR Supreme Court Weekly)
AIRSCW_RE = re.compile(rf"(?<!\d)({YEAR})\s+AIR\s+SCW\s+(\d{{1,5}})\b")
# 2012 SCC OnLine Del 4000.  A footnote number is often glued in front ("31976 SCC OnLine Cal 222"),
# so up to two digits before the year are allowed and then dropped from the match.
SCCOL_RE = re.compile(
    rf"(?:\d{{1,2}})?\(?({YEAR})\)?\s+SCC\s+On\s?Line\s+(?:([A-Za-z][A-Za-z&. ]{{0,10}}?)\s+)?(\d{{1,5}})\b", re.I)
# AIR 1960 SC 675   AIR 1954 Bombay 50   AIR 1954 S.C. 282   AIR 1976SC 222   AIR 1990 Mad.12   AIR (1989) KER.177
_WORD = r"[A-Za-z&]+(?:\.[A-Za-z&]*)*\.?"
AIR_RE = re.compile(rf"\bAIR\s+(?:\(\d{{1,3}}\)\s*)?\(?({YEAR})\)?\s*({_WORD}(?:\s+{_WORD})?)\s*(\d{{1,5}})\b")
# [2018] 10 S.C.R. 1005   (1961) 1 SCR 779   (needs a page number, so the running head "[2018] 14 S.C.R." never matches)
_SCR = r"S\.?\s?C\.?\s?R\.?"
SCR_RE = re.compile(rf"[\[\(]\s*({YEAR})\s*[\]\)]\s*(\d{{1,2}})\s+{_SCR}\s+(\d{{1,4}})\b")
# [1993] 1 Suppl. SCR 607   [1963] Suppl. SCR 885   [1959] SUPP. 1 S.C.R. 133 (registry form)
SCR_SUPP_RE = re.compile(
    rf"[\[\(]\s*({YEAR})\s*[\]\)]\s*(?:(\d{{1,2}})\s+)?Suppl?\.?\s*(?:(\d{{1,2}})\s+)?{_SCR}\s+(\d{{1,4}})\b", re.I)
# [1966] SCR 145   (no volume; old style)
SCR_NOVOL_RE = re.compile(rf"[\[\(]\s*({YEAR})\s*[\]\)]\s*{_SCR}\s+(\d{{1,4}})\b")
# 2024 INSC 744 (text) and 2018INSC696 (registry)
INSC_RE = re.compile(rf"\b({YEAR})\s?INSC\s?(\d{{1,5}})\b")


@dataclass(frozen=True)
class Citation:
    kind: str      # SCC | AIR | AIR_SCW | SCC_ONLINE | SCR | INSC
    key: str       # normalised, e.g. "SCC|2006|4|1"
    raw: str       # the matched text
    start: int
    end: int


def _letters(s: str) -> str:
    """'P& H' -> 'PH', 'Bombay' -> 'BOMBAY', 'S.C.' -> 'SC'."""
    return re.sub(r"[^A-Z]", "", s.upper())


def _add(found: list, kind: str, key: str, text: str, m, group: int = 0) -> None:
    s = m.start(group)          # group=1 drops a glued footnote number in front of the year
    found.append(Citation(kind, key, text[s:m.end()], s, m.end()))


def _is_running_head(text: str, m) -> bool:
    return "REPORTS" in text[max(0, m.start() - 30):m.start()].upper()


def extract_citations(text: str) -> list[Citation]:
    found: list[Citation] = []
    for m in SCC_RE.finditer(text):
        _add(found, "SCC", f"SCC|{m[1]}|{int(m[2])}|{int(m[3])}", text, m)
    for m in SCC_LOST_RE.finditer(text):
        _add(found, "SCC", f"SCC|{m[1]}|{int(m[2])}|{int(m[3])}", text, m)
    for m in SCC_YV_RE.finditer(text):
        _add(found, "SCC", f"SCC|{m[1]}|{int(m[2])}|{int(m[3])}", text, m, 1)
    for m in SCC_BARE_RE.finditer(text):
        _add(found, "SCC", f"SCC|{m[1]}|{int(m[2])}|{int(m[3])}", text, m)
    for m in SCC_SUPP_RE.finditer(text):
        vol = m[2] or m[3] or ""
        _add(found, "SCC", f"SCC|{m[1]}|SUPP{int(vol) if vol else ''}|{int(m[4])}", text, m, 1)
    for m in AIRSCW_RE.finditer(text):
        _add(found, "AIR_SCW", f"AIRSCW|{m[1]}|{int(m[2])}", text, m)
    for m in SCCOL_RE.finditer(text):
        _add(found, "SCC_ONLINE", f"SCCOL|{m[1]}|{_letters(m[2] or '')}|{int(m[3])}", text, m, 1)
    for m in AIR_RE.finditer(text):
        _add(found, "AIR", f"AIR|{m[1]}|{_letters(m[2])}|{int(m[3])}", text, m)
    for m in SCR_RE.finditer(text):
        if not _is_running_head(text, m):
            _add(found, "SCR", f"SCR|{m[1]}|{int(m[2])}|{int(m[3])}", text, m)
    for m in SCR_SUPP_RE.finditer(text):
        if not _is_running_head(text, m):
            vol = m[2] or m[3] or ""
            _add(found, "SCR", f"SCR|{m[1]}|SUPP{int(vol) if vol else ''}|{int(m[4])}", text, m)
    for m in SCR_NOVOL_RE.finditer(text):
        if not _is_running_head(text, m):
            _add(found, "SCR", f"SCR|{m[1]}||{int(m[2])}", text, m)
    for m in INSC_RE.finditer(text):
        _add(found, "INSC", f"INSC|{m[1]}|{int(m[2])}", text, m)

    found.sort(key=lambda c: (c.start, -(c.end - c.start)))
    out, last_end = [], -1
    for c in found:                       # drop a match that overlaps an earlier, longer one
        if c.start >= last_end:
            out.append(c)
            last_end = c.end
    return out


def keys_from_forms(forms: list[str]) -> list[str]:
    """Normalised keys for a registry citation_forms list, e.g. ['[2018] 10 S.C.R. 1005', '2018INSC696']."""
    return [c.key for f in forms for c in extract_citations(f)]


def self_test() -> int:
    cases = [
        ("SCC", "Secretary, State of Karnataka & Ors. vs. Umadevi(3) & Ors., (2006) 4 SCC 1 to deny the relief",
         ["SCC|2006|4|1"]),
        ("AIR + two SCC in one bracket",
         "(Ref. Corporation of the City of Nagpur v. Employees AIR 1960 SC 675, Nelson Motis v. Union of India "
         "(1992) 4 SCC 711, Nathi Devi v. Radha Devi Gupta (2005) 2 SCC 271).",
         ["AIR|1960|SC|675", "SCC|1992|4|711", "SCC|2005|2|271"]),
        ("SCC in square brackets", "State of U.P. v. Tipper Chand [(1980) 2 SCC 341]. The clause",
         ["SCC|1980|2|341"]),
        ("AIR High Court", "Firm Kaluram Sitaram vs. The Dominion of India (AIR 1954 Bombay 50). The learned",
         ["AIR|1954|BOMBAY|50"]),
        ("AIR SC with full stop", "Deep Chand Vs. State of U.P and others, AIR 1959 SC 648. K. Subba Rao, J.",
         ["AIR|1959|SC|648"]),
        ("SCC OnLine with glued footnote number", "provisions of the Indian Contract 31976 SCC OnLine Cal 222 Act",
         ["SCCOL|1976|CAL|222"]),
        ("SCC OnLine with footnote number and space", "lease, if the 40 2012 SCC OnLine Del 4000 environmental clearance",
         ["SCCOL|2012|DEL|4000"]),
        ("footnote list, court 'P& H'",
         "4 (2012) 9 SCC 284 5 AIR 2017 SC 5157 6 (2014) 1 SCC 244 7 2015 SCC OnLine P& H 9926 8 2011 SCC OnLine Ker 1881",
         ["SCC|2012|9|284", "AIR|2017|SC|5157", "SCC|2014|1|244", "SCCOL|2015|PH|9926", "SCCOL|2011|KER|1881"]),
        ("running head is not a citation",
         "all shares and other assets of the 1114 SUPREME COURT REPORTS [2018] 14 S.C.R. respondent No.1, with",
         []),
        ("SCR citation with a page", "[2018] 10 S.C.R. 1005", ["SCR|2018|10|1005"]),
        ("INSC with a space (text)", "2024 INSC 744", ["INSC|2024|744"]),
        ("INSC without a space (registry)", "2018INSC696", ["INSC|2018|696"]),
        ("year first, volume in brackets", "Excellence Pvt. Ltd. & Ors. 2018 (7) SCC 225 though referred", ["SCC|2018|7|225"]),
        ("year first, no space before bracket", "Central Provinces Syndicate Ltd. and Anr. 1970(1) SCC 509, a Constitution Bench",
         ["SCC|1970|1|509"]),
        ("year and volume with no brackets", "Union of India, 2012 3 SCC 1 (popularly known as the “2G case”), i",
         ["SCC|2012|3|1"]),
        ("supplementary volume", "of Karnataka (1993) Supp. 1 SCC 96, and State of Tamil Nadu", ["SCC|1993|SUPP1|96"]),
        ("AIR SCW next to a parallel SCC cite", "Union of India & Ors., 2011 AIR SCW 2383= 2011 (4) SCC 623. At the time",
         ["AIRSCW|2011|2383", "SCC|2011|4|623"]),
        ("AIR with abbreviated court", "Kashmir Singh v. State of U.P. AIR 1987 All. 113 which was upheld", ["AIR|1987|ALL|113"]),
        ("AIR with abbreviated court, after a footnote number", "5 AIR 2003 Bom. 238, 239 withdrawal would be", ["AIR|2003|BOM|238"]),
        ("AIR page pin cite is not a citation", "The Bench held(AIR p.155, para 10): 10. The provisions", []),
        ("SCC with the volume missing is left alone", "T.P. Roshna (1979) SCC 580: “The Indian", []),
        ("SCC with square-bracket year", "Budharaj [2001]2 SCC 721]. 140. In Padma", ["SCC|2001|2|721"]),
        ("Supp with volume in brackets", "Indra Sawhney v. Union of India, 1992 Supp (3) SCC 217, (", ["SCC|1992|SUPP3|217"]),
        ("Supp without a volume", "Gupta vs. Union of India and another, 1981 Supp SCC 87. (2)", ["SCC|1981|SUPP|87"]),
        ("Suppl. abbreviation", "7 (1985) Suppl. SCC 205 ax Rate", ["SCC|1985|SUPP|205"]),
        ("Supp.(1) with a trailing (II)", "7 1993 Supp.(1) SCC 96(II) 8 (1995) 6 SCC 16 be made", ["SCC|1993|SUPP1|96", "SCC|1995|6|16"]),
        ("SCC Online with year in brackets", "5 (2018) SCC Online SC 233 6 (2016) 15 SCC 525 issue", ["SCCOL|2018|SC|233", "SCC|2016|15|525"]),
        ("SCC Online with no court", "Ltd., 2017 SCC Online 1239 and Bharat Aluminum", ["SCCOL|2017||1239"]),
        ("AIR with court P&H", "Gujrals Co. v. M.A. Morris, AIR 1962 P&H 167. According", ["AIR|1962|PH|167"]),
        ("AIR old style, volume in brackets", "Ali Beg and others, AIR (30) 1943 Privy Council 115, in which", ["AIR|1943|PRIVYCOUNCIL|115"]),
        ("page references are not citations", "(SCC p. 8, para 10) and (SCC pp. 39-40 & 42, paras 14 & 16)", []),
        ("parallel SCC series cite is not captured", "[(1995) 2 SCC 99 : 1995 SCC (Cri) 329 : JT (1995) 1 SC 496]", ["SCC|1995|2|99"]),
        ("plain prose has none", "The appeal is allowed. No costs.", []),
        # ---- new in this version ----
        ("SCR supplementary, volume before Suppl.", "referred to Para 18 [1993] 1 Suppl. SCR 607 referred to Para 3", ["SCR|1993|SUPP1|607"]),
        ("SCR supplementary, no volume", "referred to Para 21 (a) [1963] Suppl. SCR 885 referred to", ["SCR|1963|SUPP|885"]),
        ("SCR supplementary, registry form", "[1959] SUPP. 1 S.C.R. 133", ["SCR|1959|SUPP1|133"]),
        ("SCR with no volume", "Case Law Reference [1966] SCR 145 referred to Para 3", ["SCR|1966||145"]),
        ("SCR in round brackets", "personal property 2 (1961) 1 SCR 779", ["SCR|1961|1|779"]),
        ("parallel SCC and SUPP SCR", "(1994) Supp. 1 SCC 734 : [1993] 1 Suppl. SCR 607; Madhav", ["SCC|1994|SUPP1|734", "SCR|1993|SUPP1|607"]),
        ("running head with no page is still ignored", "COURT REPORTS [2019] 2 S.C.R. BIR SINGH v. M", []),
        ("AIR with dotted court", "followed in AIR 1954 S.C. 282 and", ["AIR|1954|SC|282"]),
        ("AIR with dotted two-letter court", "see AIR 1996 A.P. 102 where", ["AIR|1996|AP|102"]),
        ("AIR glued year and court", "reported in AIR 1976SC 222 in which", ["AIR|1976|SC|222"]),
        ("AIR with court glued to page", "AIR 1990 Mad.12 held", ["AIR|1990|MAD|12"]),
        ("AIR with year in brackets", "Anr., AIR (1989) KER.177 and", ["AIR|1989|KER|177"]),
        ("SCC with the SCC glued to the volume", "Ltd. (2006) 8SCC 254 held", ["SCC|2006|8|254"]),
        ("SCC with a comma after SCC", "State, (2014) 12 SCC, 133 and", ["SCC|2014|12|133"]),
        ("SCC Supp with a glued footnote number", "Union of India 41980 Supp SCC 183 and", ["SCC|1980|SUPP|183"]),
        ("SCC year-first with a glued footnote number", "Ors. 22001 (2) SCC 570 and", ["SCC|2001|2|570"]),
        ("SCC with the opening bracket lost", "Ors. 1974) 2 SCC 777 and", ["SCC|1974|2|777"]),
        ("(Supp) in brackets (assumed shape)", "Indra Sawhney 1992 (Supp) 3 SCC 217 and", ["SCC|1992|SUPP3|217"]),
    ]
    failed = 0
    for name, text, want in cases:
        got = [c.key for c in extract_citations(text)]
        ok = got == want
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name, "->", got if not ok else len(got))
        if not ok:
            print("     wanted", want)
    reg = [
        (["[2018] 10 S.C.R. 1005", "2018INSC696"], ["SCR|2018|10|1005", "INSC|2018|696"]),
        (["[1959] SUPP. 1 S.C.R. 133"], ["SCR|1959|SUPP1|133"]),
        (["[1996] SUPP. 10 S.C.R. 105"], ["SCR|1996|SUPP10|105"]),
        (["[1955] 2 S.C.R. 955", "1955INSC63"], ["SCR|1955|2|955", "INSC|1955|63"]),
    ]
    for forms, want in reg:
        got = keys_from_forms(forms)
        ok = got == want
        failed += not ok
        print(("PASS " if ok else "FAIL ") + "registry citation_forms", forms, "->", got if not ok else "ok")
        if not ok:
            print("     wanted", want)
    n = len(cases) + len(reg)
    print(f"\n{n - failed}/{n} checks passed")
    return 1 if failed else 0


def _why(tok: str, t: str, m) -> str:
    """Why an uncovered SCC / AIR token is not a citation we want, or 'other' if it might be one we miss."""
    after, before = t[m.end():m.end() + 12], t[max(0, m.start() - 12):m.start()]
    if re.match(r"\s*pp?\.", after) or re.search(r"\bof\s*$", before):
        return "page reference"          # "SCC p. 8", "SCC pp. 39-40", "p.891 of AIR"
    if tok == "SCC" and re.match(r"\s*\(", after):
        return "series cite"             # "SCC (Cri) 329", "SCC (L&S) Supp 1": parallel cite of a case already cited
    return "other"


def coverage(year: int) -> None:
    """Every uppercase 'SCC' / 'AIR' token in the parsed text, and whether an extracted citation covers it."""
    total, missed, samples, kinds, why_count = Counter(), Counter(), [], Counter(), Counter()
    files = sorted(glob.glob(f"data/parsed/year={year}/*.json"))
    if not files:
        sys.exit(f"no parsed files for {year}")
    for f in files:
        for p in json.load(open(f))["paragraphs"]:
            t = p["text"]
            cites = extract_citations(t)
            kinds.update(c.kind for c in cites)
            spans = [(c.start, c.end) for c in cites]
            for tok in ("SCC", "AIR"):
                for m in re.finditer(rf"\b{tok}\b", t):
                    total[tok] += 1
                    if not any(s <= m.start() < e for s, e in spans):
                        missed[tok] += 1
                        why = _why(tok, t, m)
                        why_count[(tok, why)] += 1
                        if why != "other":
                            continue
                        aid = f.split("/")[-1][:-5]
                        if len(samples) < 40 and sum(s[1] == aid for s in samples) < 2:   # at most 2 per judgment
                            samples.append((tok, aid, t[max(0, m.start() - 50):m.end() + 40].replace("\n", " ")))
    print(f"{year}: {len(files)} judgments. citations extracted by kind: {dict(kinds)}")
    for tok in ("SCC", "AIR"):
        t, m = total[tok], missed[tok]
        print(f"  '{tok}' tokens: {t} | covered by an extracted citation: {t - m} | NOT covered: {m}")
    print("  not covered, by reason:", {f"{k[0]}/{k[1]}": v for k, v in sorted(why_count.items())})
    print("\nexamples of tokens NOT covered and NOT a page reference or series cite ('other'):")
    for tok, aid, s in samples:
        print(f"  [{tok}] {aid} | {s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--year", type=int)
    a = ap.parse_args()
    if a.coverage:
        if not a.year:
            ap.error("--coverage needs --year")
        coverage(a.year)
    else:
        raise SystemExit(self_test())