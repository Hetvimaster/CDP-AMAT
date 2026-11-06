"""
registry/bench_parser.py

Parse the bench (list of judges) from the FIRST PAGE text of an SCR-format
judgment PDF.

Patterns seen:
    SEPTEMBER 06, 2018                      (older SCR, month first)
    [DIPAK MISRA, CJI, R. F. NARIMAN, A. M. KHANWILKAR,
    DR. D.Y. CHANDRACHUD AND INDU MALHOTRA, JJ.]

    03 January 2025                         (newer SCR, day first)
    [Pamidighantam Sri Narasimha* and Sandeep Mehta, JJ.]    (* marks the author)

    FEBRUARY 23, 2012                       (scanned/OCR text)
    [A.K PATNAIK AND SWATANTER KUMAR, JJ.)  (closing bracket misread as ")")

    OCTOBER 25, 2019                        (some 2019 files: no "JJ." ending)
    [L. NAGESWARA RAO AND HEMANT GUPTA]

Normal rule: the first bracket AFTER the date line whose content ends in
J / JJ / CJI / CJ is the bench.
Fallback rule: if none is found, a bracket that starts RIGHT after the date line
and holds at least 2 valid names is accepted, with flags=["no_tail"].

If any name looks like OCR garbage (odd characters, too many words, a glued
"AND", or more than 13 names) the status is "suspect_names" and bench_size stays
None: an unknown bench is better than a wrong one.

Judge names here are cleaned strings, not canonical IDs (name canonicalisation
is a separate registry step).
"""
import re
from dataclasses import dataclass, field

MONTHS = "JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER"
DATE_RE = re.compile(
    # month first; tolerates "NOVEMBER, 14, 2019" and OCR "NOVEMBER23,2017"
    rf"\b(?:{MONTHS})\s*,?\s*\d{{1,2}}\s*,?\s*\d{{4}}\b"
    # day first: "03 January 2025"
    rf"|\b\d{{1,2}}\s+(?:{MONTHS})\s*,?\s*\d{{4}}\b",
    re.I,
)
LOOSE_DATE_RE = re.compile(r"\b[A-Z]{3,10}\s+\d{1,2}\s*,?\s*\d{4}\b")  # tolerates typos like JANAURY / missing comma
BRACKET_RE = re.compile(r"\[([^\[\]]{3,400}?)\]", re.S)
BRACKET_PAREN_RE = re.compile(r"\[([^\[\]]{3,400}?)\)", re.S)          # OCR: "[A, B, JJ.)"
ROUND_RE = re.compile(r"\(([^()]{3,400}?)\)", re.S)                    # 2024: "(A and B, JJ.)"
TAIL_RE = re.compile(r"[,\s]*\b(JJ|J|CJI|CJ)\b\.?\s*$", re.I)
TITLE_TOKENS = {"CJI", "CJL", "CJ", "C.J.", "C.J", "ACJ"}
SEP_RE = re.compile(r"\s+(?:AND|ANO)\s+|\s*&\s*", re.I)                 # "AND", OCR "ANO", and "&"
# a period typed instead of a comma: "A. K. SIKRI. S. ABDUL" (3+ letters, period, space, an initial)
PERIOD_SEP_RE = re.compile(r"(?<=[A-Za-z]{3})\.\s+(?=[A-Z]\.)")
# OCR-glued separators left inside a name: "KURIAN JOSEPH AND.A.M. ..." / "CHELAMESWAR ANDS. ABDUL"
GLUED_AND_RE = re.compile(r"\bAND\b|\bANO\b|\bAND(?=[A-Z]\.)", re.I)
NAME_OK = re.compile(r"^[A-Za-z][A-Za-z .'\-]*$")
MAX_NAME_WORDS = 5
MAX_BENCH = 13   # largest Supreme Court bench ever; more names than this = parse error


@dataclass
class BenchResult:
    status: str                      # ok | no_date | no_bracket | empty | suspect_names
    judges: list[str] = field(default_factory=list)
    bench_size: int | None = None
    raw: str | None = None           # the bracket text we parsed
    source: str = "pdf_header_scr"
    flags: list[str] = field(default_factory=list)   # e.g. ["no_tail"]


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# a piece that is ONLY initials ("B.R", "A. K."): a comma was typed where a period belongs
INITIALS_ONLY = re.compile(r"^(?:[A-Z]\.\s*){1,3}[A-Z]\.?$")


def _names_from(body: str) -> list[str]:
    """Split the text inside the bracket (judge-tail already removed) into names."""
    body = PERIOD_SEP_RE.sub(",", body)
    body = SEP_RE.sub(",", body)
    toks = []
    for tok in body.split(","):
        tok = _clean(tok.replace("*", ""))                   # "*" marks the author judge
        tok = re.sub(r"\s+(?:CJI|CJL|CJ|ACJ)\.?$", "", tok, flags=re.I)
        if not tok or tok.upper().rstrip(".") in TITLE_TOKENS:
            continue
        toks.append(tok)
    # "B.R, Gavai" is one judge, not two: glue initials-only pieces to the next piece
    merged, i = [], 0
    while i < len(toks):
        if INITIALS_ONLY.match(toks[i]) and i + 1 < len(toks):
            merged.append(toks[i] + " " + toks[i + 1])
            i += 2
        else:
            merged.append(toks[i])
            i += 1
    names, seen = [], set()
    for tok in merged:
        key = re.sub(r"[^A-Z]", "", tok.upper())
        if key and key not in seen:
            seen.add(key)
            names.append(tok)
    return names


def _names_look_valid(names: list[str]) -> bool:
    if len(names) > MAX_BENCH:
        return False
    return all(
        NAME_OK.match(n) and len(n.split()) <= MAX_NAME_WORDS and not GLUED_AND_RE.search(n)
        for n in names
    )


def parse_bench(first_page_text: str) -> BenchResult:
    text = first_page_text or ""
    m = DATE_RE.search(text) or LOOSE_DATE_RE.search(text)
    if not m:
        return BenchResult(status="no_date")

    after = text[m.end():]

    # 1) normal rule: first bracket (strict "]" first, then OCR ")" closers) ending in J/JJ/CJI/CJ
    for rx in (BRACKET_RE, BRACKET_PAREN_RE, ROUND_RE):
        for b in rx.finditer(after):
            content = _clean(b.group(1))
            if not TAIL_RE.search(content):
                continue  # not a bench line (e.g. a citation bracket)
            names = _names_from(TAIL_RE.sub("", content))     # drop trailing J./JJ./CJI
            if not names:
                return BenchResult(status="empty", raw=content)
            if not _names_look_valid(names):
                return BenchResult(status="suspect_names", judges=names, raw=content)
            return BenchResult(status="ok", judges=names, bench_size=len(names), raw=content)

    # 2) fallback: bracket directly after the date with no "JJ." ending.
    #    Needs >= 2 valid names, so a lone name is never guessed to be a 1-judge bench.
    b = BRACKET_RE.search(after)
    if b and not after[:b.start()].strip():
        content = _clean(b.group(1))
        names = _names_from(content)
        if len(names) >= 2 and _names_look_valid(names):
            return BenchResult(status="ok", judges=names, bench_size=len(names),
                               raw=content, flags=["no_tail"])

    return BenchResult(status="no_bracket")


if __name__ == "__main__":
    # Self-test. Texts are built from real page-1 snippets in my probe output.
    cases = [
        ("Navtej 2018 (5 judges)",
         "SEPTEMBER 06, 2018\n[DIPAK MISRA, CJI, R. F. NARIMAN, A. M. KHANWILKAR,\nDR. D.Y. CHANDRACHUD AND INDU MALHOTRA, JJ.]\nPenal Code", "ok", 5),
        ("CJI. with trailing period",
         "MARCH 05, 2018\n[DIPAK MISRA, CJI., A.M. KHANWILKAR AND DR. D. Y. CHANDRACHUD, JJ.]\nx", "ok", 3),
        ("2025 layout",
         "03 January 2025\n[Pamidighantam Sri Narasimha* and Sandeep Mehta, JJ.]\nx", "ok", 2),
        ("2012 OCR ')' closer",
         "FEBRUARY 23, 2012\n[A.K PATNAIK AND SWATANTER KUMAR, JJ.)\nx", "ok", 2),
        ("2019 no JJ. (3 judges)",
         "OCTOBER 25, 2019\n[UDAY UMESH LALIT,  INDU MALHOTRA AND\nR. SUBHASH REDDY]\nx", "ok", 3),
        ("2019 no JJ. (2 judges)",
         "OCTOBER 22, 2019\n[L. NAGESWARA RAO AND HEMANT GUPTA]\nx", "ok", 2),
        ("2019 comma after month",
         "NOVEMBER, 14, 2019\n[RANJAN GOGOI, CJI, SANJAY KISHAN KAUL\nAND K. M. JOSEPH, JJ.]\nx", "ok", 3),
        ("2019 period instead of comma",
         "FEBRUARY 20, 2019\n[A. K. SIKRI. S. ABDUL NAZEER AND M.R. SHAH, JJ.]\nx", "ok", 3),
        ("2017 OCR month glued to day",
         "NOVEMBER23,2017\n[R. K. AGRAWAL AND ABHAY MANOHAR SAPRE, JJ.]\nx", "ok", 2),
        ("2017 AND glued with period",
         "NOVEMBER 22, 2017\n[KURIAN JOSEPH AND.A.M. KIIANWILKAR, JJ.]\nx", "suspect_names", None),
        ("2017 AND glued to initial",
         "NOVEMBER 22, 2017\n[J. CHELAMESWAR ANDS. ABDUL NAZEER, JJ.]\nx", "suspect_names", None),
        ("citation bracket after date",
         "OCTOBER 25, 2019\n[2019] 13 S.C.R.\nx", "no_bracket", None),
        ("single name, no ending",
         "MAY 01, 2019\n[A. K. SIKRI]\nx", "no_bracket", None),
        ("no date at all", "no date here", "no_date", None),
                ("2024 day-first with comma after month",
         "27 September, 2024\n[Pamidighantam Sri Narasimha and Sandeep Mehta,* JJ.]\nIssue", "ok", 2),
        ("2024 round brackets",
         "03 October 2024\n(Vikram Nath and Prasanna B. Varale, JJ.)\nIssue", "ok", 2),
        ("2024 comma typed instead of period in initials",
         "15 March 2024\n[Dr Dhananjaya Y Chandrachud, CJI, Sanjiv Khanna, B.R, Gavai, J.B. Pardiwala and Manoj Misra, JJ.]\nx", "ok", 5),
        ("2024 OCR 'CJl' and '8 R Gavai' (stays unknown on purpose)",
         "15 February 2024\n[Dr Dnhananjaya Y Chandrachud,* CJl, 8 R Gavai, J B Pardiwala, Manoj Misra and Sanjiv Khanna,* JJ.]\nx", "suspect_names", None),
    ]
    failed = 0
    for name, text, want_status, want_size in cases:
        r = parse_bench(text)
        ok = r.status == want_status and r.bench_size == want_size
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name, "->", r.status, r.bench_size, r.judges, r.flags)
    print(f"\n{len(cases) - failed}/{len(cases)} checks passed")
    raise SystemExit(1 if failed else 0)