"""
ingest/04_parse_pdfs.py   (L1: parsing)

For every PDF of a year: strip SCR page furniture, find the start of the judgment
body, split it into numbered paragraphs, parse the bench from page 1.

Some PDFs hold TWO cases (the second case's front matter is glued to the end of the first
case's last paragraph). Those are cut: the first case stays in "paragraphs", the second goes
to "extra_case" (not to be indexed under this judgment's ID) and "multi_case" is set.

Output: data/parsed/year=YYYY/<authority_id>.json
        data/interim/parse_report_YYYY.csv

Usage:  python ingest/04_parse_pdfs.py --year 2018
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd
import pymupdf

from registry.bench_parser import parse_bench
from shared.textnorm import normalize_text

MARGIN_LETTER = re.compile(r"^[A-H]$")
BARE_NUMBER = re.compile(r"^\d{1,4}$")
RUNNING_HEAD = re.compile(r"^SUPREME COURT REPORTS\s*$")
# "[2018] 1 S.C.R." or "[2018] 10 S.C.R. 771" (group 1 = SCR page number if present)
SCR_LINE = re.compile(r"^\[\d{4}\]\s+(?:\d+\s+)?(?:Suppl\.\s+)?S\.C\.R\.(?:\s+(\d{1,4}))?\s*$")
# a line that is ONLY a bracketed judge name, e.g. "[N. V. RAMANA, J.]" or "[DIPAK MISRA, CJI ]"
JUDGE_BRACKET = re.compile(r"^\[[A-Za-z .,&'\-]*?\b(?:JJ?|CJI|CJ)\.?\s*\]$")
# the marker must say WHAT was delivered ("Judgment of the Court was delivered by"),
# otherwise headnote prose like "possession was delivered by the appellant" matches.
BODY_MARKER = re.compile(
    r"(?:(?:Judgments?|Orders?|Opinions?|Court|Bench)\s+(?:of\s+the\s+(?:Court|Bench)\s+)?(?:was|were)\s+delivered\s+by\b"
    r"|of\s+the\s+(?:Court|Bench)\s+(?:was|were)\s+(?:delivered|passed|pronounced)\b(?:\s+by\b)?"
    r"|Judgment\s*/\s*Order\s+of\s+the\s+Supreme\s+Court\b)",
    re.I,
)
# NEW: after a REAL marker comes the judge's name ("N. V. RAMANA, J. 1."). Headnote prose such as
# "the Judgment was delivered by this Court, the structure..." is followed by ordinary words instead.
JUDGE_AFTER_MARKER = re.compile(r"^\s*(?:\(?Per\s+)?[A-Z][A-Za-z .'\-]{2,70}?,?\s*(?:JJ?|CJI|CJ)\b")
HEADING_MARKER = re.compile(r"Judgment\s*/\s*Order\s+of\s+the\s+Supreme\s+Court\b", re.I)
# "R. K. AGRAWAL, J 1." / "DIPAK MISRA, CJI. 1." / "R. F. NARIMAN, J. (Concurring)  1."
GLUED_NUM = re.compile(r"(,\s*(?:JJ|J|CJI|CJ)\.?(?:\s*\([^)]*\))?)[ \t]+(\d{1,3})\.(?!\d)")
# a line that is only a judge name: "R. F. NARIMAN, J." / "(Per ... J.)" / "X, J. (Concurring)" / "X, CJI (For himself and Y, J.)"
JUDGE_LINE = re.compile(r"^\(?(?:Per\s+)?[A-Za-z][A-Za-z .,'&\-]{2,60}?,?\s*(?:JJ?|CJI|CJ)\.?\s*(?:[\])]|\s*\([^)]*\))?$")
# a case heading: "Civil Appeal No. 5924 of 2013:"
CASE_HEAD = re.compile(r"^.{0,100}\bNo\(?s?\)?\.?.{0,60}\bof\s+(?:19|20)\d{2}\s*:?$")
# also accepts "41(a). text" / "51(a) text": sub-paragraphs (b), (c)... stay inside paragraph 41
NUM_LINE = re.compile(r"^(\d{1,3})(?:\(a\)\.?|\.)(?!\d)\s*(.*)$")
# FALLBACK ONLY: also accepts "1) text" and "3 Text" (no period). Used when strict numbering found almost nothing.
NUM_LINE_LOOSE = re.compile(r"^(\d{1,3})(?:\(a\)\.?|\.|\)|(?=\s+[A-Z“\"‘]))(?!\d)\s*(.*)$")
JUDGE_TAIL = re.compile(r"(?:\bJJ?|\bCJI|\bCJ)\.?\s*[\])]?\s*$")
MAX_SKIP = 3  # tolerate up to 3 missing paragraph numbers

# a line that ENDS with a bracketed judge name, optionally after the tail of a wrapped case name:
#   "[DIPAK MISRA, CJI]"  |  "PROJECTS INC [DR. D. Y. CHANDRACHUD, J. ]"  |  "& ANOTHER [DIPAK MISRA, CJI]"
HEAD_LINE = re.compile(r"^(.*?)\s*\[[A-Za-z .,&'\-]*?\b(?:JJ?|CJI|CJ)\.?\s*\]$")
# safety net on joined text: "CASE v. CASE [JUDGE, J.]" left anywhere inside a paragraph
HEAD_ANYWHERE = re.compile(
    r"[A-Z][A-Z0-9 .,'&()/\-]*?\sv\.\s[A-Z0-9][A-Z0-9 .,'&()/\-]*?\s*\[[A-Za-z .,&'\-]*?\b(?:JJ?|CJI|CJ)\.?\s*\]")
# fallback when there is no "delivered by" marker: a line like "ABHAY MANOHAR SAPRE, J. 1. Leave granted."
FALLBACK_START = re.compile(r"^[A-Z][A-Za-z .'\-]{2,50},\s*(?:JJ?|CJI|CJ)\.?\s+1\.(?!\d)", re.M)
# fallback 2: a line holding ONLY "N. V. RAMANA, J." (no bracket). The bench line "[A, B AND C, JJ.]" ends in "]" so it is not matched.
FALLBACK_LINE = re.compile(r"^[A-Z][A-Z .'\-]{3,50},\s*(?:JJ?|CJI|CJ)\.?$", re.M)

def find_body_marker(cleaned: str):
    """First body marker NOT followed by lower-case prose. A real marker is followed by a judge's name
    ('UDAY UMESH LALIT, J.'), a heading ('J U D G M E N T', 'O R D E R') or a case title;
    headnote prose is followed by ordinary words ('this Court, the structure as ...').
    If every match is prose, fall back to the first match."""
    first = None
    for m in BODY_MARKER.finditer(cleaned):
        if first is None:
            first = m
        nxt = cleaned[m.end(): m.end() + 40].lstrip(" \t\n:.-–—")
        if HEADING_MARKER.match(m.group(0)) or (nxt and not nxt[0].islower()):
            return m
    return first
def _mostly_upper(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) >= 0.85

def clean_page(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not MARGIN_LETTER.match(ln)]
    n = len(lines)
    # SCR page numbers printed in "[2018] 10 S.C.R. 771" lines
    scr_nums = {int(m.group(1)) for ln in lines if (m := SCR_LINE.match(ln)) and m.group(1)}
    keep = []
    for i, ln in enumerate(lines):
        if RUNNING_HEAD.match(ln) or SCR_LINE.match(ln):
            continue
        if BARE_NUMBER.match(ln) and (i < 6 or (i >= n - 4 and int(ln) in scr_nums)):
            continue
        keep.append(ln)
    # running head: "CASE NAME v. CASE NAME" (1-3 upper-case lines), the last of which may end with "[JUDGE, J.]"
    drop = set()
    for i, ln in enumerate(keep):
        hm = HEAD_LINE.match(ln)
        if not hm:
            continue
        pre = hm.group(1).strip()
        if pre and not _mostly_upper(pre.replace(" v. ", " V. ")):
            continue          # ordinary prose that happens to end in "[... J.]"
        drop.add(i)
        if " v. " in pre:
            continue          # the whole head sits on this one line
        chain, j = [], i - 1
        while j >= 0 and len(chain) < 3 and keep[j].replace(" v. ", " V. ").isupper():
            chain.append(j)
            if " v. " in keep[j]:
                drop.update(chain)
                break
            j -= 1
    return "\n".join(ln for i, ln in enumerate(keep) if i not in drop)


def join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        if not out:
            out = ln
        elif out.endswith("-") and ln[:1].islower():
            out += ln          # line-break hyphen: keep the hyphen, no space
        else:
            out += " " + ln
    out = HEAD_ANYWHERE.sub(" ", out)      # safety net for running heads that line-level cleaning missed
    return normalize_text(out)


RESET_COST = 80   # a "1." with no judge/heading line right before it must earn ~8 paragraphs to open a new opinion


def _is_opinion_start(prev: str) -> bool:
    return bool(prev) and bool(JUDGE_LINE.match(prev) or CASE_HEAD.match(prev))


def _best_path(cands: list, forced: list) -> list:
    """cands = [(line_idx, n)] in text order. Returns indices into cands of the best path.
    A path continues with the next number (gap <= MAX_SKIP) or resets to 1 (new opinion).
    Quoted numbers that fit neither are left out."""
    m = len(cands)
    if not m:
        return []
    NEG = -10**9
    score, prev = [NEG] * m, [-1] * m
    for a in range(m):
        na = cands[a][1]
        if na <= MAX_SKIP + 1:
            score[a] = 10                      # a path may begin here
        for b in range(a):
            if score[b] == NEG:
                continue
            gap = na - cands[b][1] - 1
            if 0 <= gap <= MAX_SKIP:
                sc = score[b] + 10 - gap
            elif na == 1:
                sc = score[b] + 10 - (0 if forced[a] else RESET_COST)
            else:
                continue
            if sc > score[a]:
                score[a], prev[a] = sc, b
    end = max(range(m), key=lambda a: (score[a], a))
    if score[end] == NEG:
        return []
    path = []
    while end != -1:
        path.append(end)
        end = prev[end]
    return path[::-1]


def split_paragraphs(body: str, num_re=NUM_LINE) -> dict:
    body = GLUED_NUM.sub(r"\1\n\2.", body)
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]

    cands = []  # (line_idx, number)
    for i, s in enumerate(lines):
        m = num_re.match(s)
        if m:
            cands.append((i, int(m.group(1))))
    forced = [n == 1 and _is_opinion_start(lines[i - 1] if i else "") for i, n in cands]

    accepted = {}  # line_idx -> (opinion, n, first_in_opinion)
    skipped, op, prev_n = 0, 0, None
    for k in _best_path(cands, forced):
        i, n = cands[k]
        if prev_n is None or n <= prev_n:      # first paragraph, or numbering reset -> new opinion
            op += 1
            first = True
        else:
            skipped += n - prev_n - 1
            first = False
        accepted[i] = (op, n, first)
        prev_n = n

    preamble, paras, labels = [], [], {}
    cur = None
    for i, s in enumerate(lines):
        if i in accepted:
            op, n, first = accepted[i]
            if first:
                tgt = cur["lines"] if cur else preamble
                if tgt and (JUDGE_LINE.match(tgt[-1]) or CASE_HEAD.match(tgt[-1])):
                    labels[op] = tgt.pop()
            m = num_re.match(s)
            cur = {"opinion": op, "para_no": n, "lines": [m.group(2)] if m.group(2) else []}
            paras.append(cur)
        else:
            (cur["lines"] if cur else preamble).append(s)

    return {
        "preamble": join_lines(preamble),
        "paragraphs": [
            {"opinion": p["opinion"], "para_no": p["para_no"], "text": join_lines(p["lines"])} for p in paras
        ],
        "opinions": max((p["opinion"] for p in paras), default=0),
        "opinion_labels": labels,
        "rejected_numbered_lines": len(cands) - len(accepted),
        "skipped_numbers": skipped,
    }


# "ASHOK BHUSHAN, J. " / "DIPAK MISRA, CJI (for himself and A.M. Khanwilkar, J.) " at the start of an opinion
OPENING_JUDGE = re.compile(r"^(?:by\s+)?[A-Z][A-Za-z .'\-]{2,50},\s*(?:JJ|J|CJI|CJ)\.?(?:\s*[\(\[][^\)\]]*[\)\]])?\s*")
INDEX_MARK = re.compile(r"I\s?N\s?D\s?E\s?X")


def promote_opening(parsed: dict) -> None:
    """SCR often prints the first paragraph of an opinion WITHOUT its number. When numbering
    starts at 2, the text before it is paragraph 1: keep it as a paragraph, unless it is an index."""
    paras = parsed["paragraphs"]
    if not paras or paras[0]["opinion"] != 1 or paras[0]["para_no"] != 2:
        return
    pre = parsed["preamble"]
    m = OPENING_JUDGE.match(pre)
    if m:
        parsed["opinion_labels"].setdefault(1, re.sub(r"^by\s+", "", m.group(0).strip()))
        pre = pre[m.end():]
    pre = re.sub(r"^1\s+(?=[A-Z“\"])", "", pre.strip())   # paragraph number printed without its period
    if len(pre) < 40 or INDEX_MARK.search(pre[:400]):
        return          # an opinion's table of contents is not a paragraph
    paras.insert(0, {"opinion": 1, "para_no": 1, "text": pre})
    parsed["opening_promoted_chars"] = len(pre)


# ---- NEW: two cases printed in one PDF --------------------------------------------------------------
# The first case's last paragraph then reads:
#   "...Appeal allowed. A v. B (Civil Appeal No. 1 of 2018) MARCH 28, 2018 <headnote> ... delivered by"
# and the text after it is the SECOND case.
END_MARKER = re.compile(
    r"(?:Judgments?|Orders?|Opinions?)\s+of\s+the\s+(?:Court|Bench)\s+(?:was|were)\s+delivered\s+by\W*$", re.I)
CASE_NO_DATE = re.compile(
    r"\(\s*[^()]{0,120}?\bNo[^()]{0,60}?\bof\s+\d{4}\s*\)\s*[A-Za-z]{3,9}\s*\d{1,2}\s*,\s*\d{4}")
MAX_TITLE_TOKENS = 60


def _title_start(text: str, hit_start: int) -> int:
    """Offset where the second case's title ('A v. B') begins: walk back over upper-case tokens.
    Needs a 'v.' among them, otherwise cut right before the case-number bracket."""
    start, seen_v, n = hit_start, False, 0
    for t in reversed(list(re.finditer(r"\S+", text[:hit_start]))):
        w = t.group(0)
        is_v = w in ("v", "v.") or w.startswith("v.")
        core = w[2:] if w.startswith("v.") else w
        if n >= MAX_TITLE_TOKENS or not (is_v or core == core.upper()):
            break
        seen_v = seen_v or is_v
        start, n = t.start(), n + 1
    return start if seen_v else hit_start


def _count_skipped(paras: list) -> int:
    return sum(b["para_no"] - a["para_no"] - 1 for a, b in zip(paras, paras[1:])
               if a["opinion"] == b["opinion"] and b["para_no"] > a["para_no"] + 1)


def cut_second_case(parsed: dict) -> None:
    paras = parsed["paragraphs"]
    for i, p in enumerate(paras):
        if not END_MARKER.search(p["text"]):
            continue
        if i + 1 < len(paras) and paras[i + 1]["opinion"] == p["opinion"]:
            continue                       # marker in the middle of an opinion: not a second case
        hit = CASE_NO_DATE.search(p["text"])
        if not hit:
            continue
        cut = _title_start(p["text"], hit.start())
        keep_text, front = p["text"][:cut].rstrip(), p["text"][cut:].strip()
        m2 = CASE_NO_DATE.search(front)
        labels = parsed.get("opinion_labels", {})
        parsed["extra_case"] = {
            "title_hint": front[: m2.start()].strip() if m2 else front[:120],
            "front_matter": front,
            "opinion_labels": {k: v for k, v in labels.items() if k > p["opinion"]},
            "paragraphs": paras[i + 1:],
        }
        parsed["opinion_labels"] = {k: v for k, v in labels.items() if k <= p["opinion"]}
        p["text"] = keep_text
        parsed["paragraphs"] = paras[: i + 1] if keep_text else paras[:i]
        parsed["opinions"] = max((q["opinion"] for q in parsed["paragraphs"]), default=0)
        parsed["skipped_numbers"] = _count_skipped(parsed["paragraphs"])
        parsed["multi_case"] = True
        return


# trailing material that is not part of the opinion's last paragraph
TAIL_HEAD = re.compile(
    r"\s*(?:[A-Z][A-Z0-9 .,'&()/\-]{3,}\sv\.\s[A-Z][A-Z0-9 .,'&()/\-]{3,})?\s*\[[^\]]{3,60}?(?:JJ|J|CJI|CJ)\.?\s*\]\s*$")
TAIL_JUDGE_INDEX = re.compile(
    r"\s+(?:by\s+)?[A-Z][A-Z .'\-]{2,50},\s*(?:JJ|J|CJI|CJ)\.?\s+(?:I\s?N\s?D\s?E\s?X)\b.*$", re.S)


def strip_tails(parsed: dict) -> None:
    """Remove (a) the running head 'A v. B [JUDGE, J.]' and (b) the next opinion's
    'JUDGE, J. INDEX ...' front matter from the end of a paragraph."""
    paras = parsed["paragraphs"]
    for i, p in enumerate(paras):
        t = p["text"]
        nxt = paras[i + 1]["opinion"] if i + 1 < len(paras) else None
        last_of_opinion = nxt != p["opinion"]
        if not last_of_opinion:
            continue
        t = TAIL_HEAD.sub("", t)
        k = TAIL_JUDGE_INDEX.search(t)
        if k:
            t = t[:k.start()]
            if nxt is not None:
                lab = re.sub(r"^by\s+", "", k.group(0).strip().split(" INDEX")[0].split(" I N D E X")[0].strip())
                parsed["opinion_labels"].setdefault(nxt, lab)
        p["text"] = t.strip()


def parse_pdf(pdf: Path) -> dict:
    with pymupdf.open(pdf) as doc:
        raw_pages = [pg.get_text() for pg in doc]
    n_pages = len(raw_pages)
    chars = sum(len(t) for t in raw_pages)
    if n_pages == 0 or chars / n_pages < 100:
        return {"status": "needs_ocr", "n_pages": n_pages, "paragraphs": [], "bench": parse_bench(raw_pages[0] if raw_pages else "").__dict__}

    bench = parse_bench(raw_pages[0])
    cleaned = "\n".join(clean_page(t) for t in raw_pages)
    mk = find_body_marker(cleaned)                        # CHANGED: skips headnote prose that mentions "delivered by"
    fb = None if mk else (FALLBACK_START.search(cleaned) or FALLBACK_LINE.search(cleaned))
    if mk:
        body, body_start = cleaned[mk.end():], "marker"
        body = body.lstrip(" \t\n:")                                              # "delivered :" leaves a colon behind
        body = re.sub(r"^\s*(?:Judgment|Order)[ \t]*\n", "", body, flags=re.I)   # newer layout: a bare "Judgment"/"Order" label line
    elif fb:
        body, body_start = cleaned[fb.start():], "judge_line"
    else:
        body, body_start = cleaned, "none"
    parsed = split_paragraphs(body)
    loose = False
    if n_pages > 3 and len(parsed["paragraphs"]) < 3:
        alt = split_paragraphs(body, NUM_LINE_LOOSE)       # fallback: "1)" / period-less numbering
        if len(alt["paragraphs"]) > max(3, 2 * len(parsed["paragraphs"])):
            parsed, loose = alt, True
    parsed["body_start"] = body_start
    parsed["loose_numbering"] = loose
    if mk:
        promote_opening(parsed)
    cut_second_case(parsed)                               # NEW: two cases in one PDF
    strip_tails(parsed)
    if not parsed["paragraphs"]:
        # genuinely unnumbered order/judgment: keep the whole body as ONE paragraph (para_no 0)
        # so it stays retrievable, instead of calling it a failure
        text = normalize_text(body)
        if text:
            parsed["paragraphs"] = [{"opinion": 1, "para_no": 0, "text": text}]
            parsed["opinions"] = 1
        status = "unnumbered" if (mk or fb) else "no_body_marker"
    elif not (mk or fb):
        status = "no_body_marker"      # headnote may be mixed into the paragraphs
    else:
        status = "ok"
    return {"status": status, "n_pages": n_pages, "bench": bench.__dict__, **parsed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/parsed")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.raw_dir) / f"year={args.year}" / "english"
    out = Path(args.out_dir) / f"year={args.year}"
    out.mkdir(parents=True, exist_ok=True)
    Path("data/interim").mkdir(parents=True, exist_ok=True)

    paths = [p for (p,) in duckdb.connect().execute(
        f"SELECT path FROM read_parquet('data/metadata/parquet/year={args.year}/metadata.parquet')").fetchall()]
    paths = sorted(set(paths))[: args.limit]

    rows = []
    for i, path in enumerate(paths, 1):
        pdf = root / f"{path}_EN.pdf"
        if not pdf.exists():
            rows.append({"authority_id": path, "status": "missing_pdf"})
            continue
        res = parse_pdf(pdf)
        res["authority_id"] = path
        (out / f"{path}.json").write_text(json.dumps(res, ensure_ascii=False))
        paras = res.get("paragraphs", [])
        rows.append({
            "authority_id": path, "status": res["status"], "n_pages": res["n_pages"],
            "n_paras": len(paras), "opinions": res.get("opinions"),
            "max_para_no": max((p["para_no"] for p in paras), default=0),
            "skipped": res.get("skipped_numbers"), "rejected": res.get("rejected_numbered_lines"),
            "bench_status": res["bench"]["status"], "bench_size": res["bench"]["bench_size"],
            "avg_para_chars": round(sum(len(p["text"]) for p in paras) / len(paras)) if paras else 0,
            "body_start": res.get("body_start"), "multi_case": bool(res.get("multi_case")),
        })
        if i % 100 == 0:
            print(f"  {i}/{len(paths)}")

    df = pd.DataFrame(rows)
    df.to_csv(f"data/interim/parse_report_{args.year}.csv", index=False)

    print(f"\n=== {args.year}: {len(df)} judgments ===")
    print(df["status"].value_counts().to_string())
    print("\nbody_start:", df["body_start"].value_counts().to_dict())
    mc = df[df["multi_case"] == True]
    print(f"multi-case PDFs cut: {len(mc)} -> {mc['authority_id'].tolist()}")
    ok = df[df["status"] == "ok"]
    print("\nparagraph count (ok):", ok["n_paras"].describe().round(1).to_dict())
    print("judgments with >1 opinion:", int((ok["opinions"] > 1).sum()))
    print("numbered lines rejected (total):", int(ok["rejected"].sum()),
          "| skipped paragraph numbers (total):", int(ok["skipped"].sum()))
    print("judgments with any skipped number:", int((ok["skipped"] > 0).sum()))

    sus = ok[(ok["n_pages"] > 3) & (ok["n_paras"] < 3)]
    print(f"\nsuspects (>3 pages but <3 paragraphs): {len(sus)}")
    print(sus[["authority_id", "n_pages", "n_paras", "rejected"]].head(8).to_string(index=False))
    odd = ok[ok["skipped"] >= 3].sort_values("skipped", ascending=False)
    print(f"\nmost skipped numbers: ")
    print(odd[["authority_id", "n_paras", "max_para_no", "skipped", "rejected"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()