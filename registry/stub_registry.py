"""
registry/stub_registry.py

SYNTHETIC stub registry for C to build/test the pruning engine against.
Not real case law. Every authority_id starts with STUB-.

Writes:
    mock/stub_registry.json
    data/registry_stub.duckdb  (table authority_registry, same DDL as the real one)

Usage:  python registry/stub_registry.py
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

from shared.schemas import COURT_RANK, REGISTRY_DDL, Authority, AuthorityStatus, CourtLevel


def make(aid, title, court, d, bench, *, status=AuthorityStatus.UNKNOWN, set_by=None,
         stub=False, tier2=False, statutes=None, court_name=None):
    return Authority(
        authority_id=aid, title=title, citation_forms=[aid],
        court=court, court_name=court_name or court.value, court_rank=COURT_RANK[court],
        decision_date=d,
        bench_size=bench, bench_size_known=bench is not None,
        bench_size_source="manual" if bench is not None else "none",
        status=status, status_set_by=set_by,
        statutes=statutes or [], in_tier2=tier2, is_stub=stub,
    )


SC, HC, TR, OT = (CourtLevel.SUPREME_COURT, CourtLevel.HIGH_COURT,
                  CourtLevel.TRIBUNAL, CourtLevel.OTHER)
S482 = ["CrPC s.482"]

AUTHORITIES = [
    # ---- the six scenarios from brief section 3.2 (as_of = 2020-01-01) ----
    make("STUB-A", "Case A (thesis authority)",              SC, date(2012, 5, 10), 3, statutes=S482, tier2=True),
    make("STUB-B", "Case B (later, smaller bench)",          SC, date(2015, 3, 2),  2, statutes=S482, tier2=True),
    make("STUB-C", "Case C (earlier, larger bench)",         SC, date(1998, 8, 21), 5, statutes=S482, tier2=True),
    make("STUB-D", "Case D (High Court)",                    HC, date(2016, 7, 14), 2, statutes=S482, court_name="High Court"),
    make("STUB-E", "Case E (after the as-of date)",          SC, date(2022, 2, 9),  3, statutes=S482, tier2=True),
    make("STUB-F", "Case F (later, equal bench)",            SC, date(2017, 11, 6), 3, statutes=S482, tier2=True),
    # ---- date edge cases ----
    make("STUB-ASOF-DAY",    "Decided ON the as-of date",    SC, date(2020, 1, 1),  3, statutes=S482),
    make("STUB-ASOF-BEFORE", "Decided the day before as-of", SC, date(2019, 12, 31), 3, statutes=S482),
    make("STUB-SAMEDAY",     "Same day as Case A, same bench", SC, date(2012, 5, 10), 3, statutes=S482),
    # ---- bench-size edge cases ----
    make("STUB-LARGE-LATER", "Larger bench, later than A",   SC, date(2018, 9, 27), 5, statutes=S482, tier2=True),
    make("STUB-NINE",        "Nine-judge bench",             SC, date(2017, 8, 24), 9),
    make("STUB-SINGLE",      "Single-judge SC bench",        SC, date(2011, 4, 4),  1),
    make("STUB-EARLY-SMALL", "Earlier and smaller than A",   SC, date(1990, 2, 2),  2),
    # ---- UNKNOWN bench (outside Tier 2): rule behaviour still to be agreed ----
    make("STUB-UNK-BENCH",   "SC case, bench unknown",       SC, date(2014, 6, 6),  None),
    make("STUB-HC-UNK",      "HC stub from a citation: no date, no bench", HC, None, None, stub=True, court_name="High Court"),
    # ---- non-active status ----
    make("STUB-OVERRULED",   "Overruled by STUB-LARGE-LATER", SC, date(2008, 1, 15), 3,
         status=AuthorityStatus.OVERRULED, set_by="STUB-LARGE-LATER", statutes=S482),
    make("STUB-DOUBTED",     "Doubted by STUB-F",            SC, date(2009, 9, 9),  2,
         status=AuthorityStatus.DOUBTED, set_by="STUB-F"),
    make("STUB-PER-INCURIAM","Held per incuriam",            SC, date(2006, 3, 3),  2,
         status=AuthorityStatus.PER_INCURIAM, set_by="STUB-LARGE-LATER"),
    make("STUB-REFERRED",    "Referred to a larger bench",   SC, date(2016, 12, 1), 3,
         status=AuthorityStatus.REFERRED_TO_LARGER_BENCH, set_by="STUB-NINE"),
    # ---- other courts / eras ----
    make("STUB-TRIBUNAL",    "Tribunal decision",            TR, date(2001, 10, 10), 1, stub=True),
    make("STUB-PRE1950",     "Pre-1950 authority (Federal Court era)", OT, date(1944, 5, 5), 3,
         stub=True, court_name="Federal Court"),
]

# Expected outcomes the brief states (section 3.2), parent = STUB-A, as_of = 2020-01-01.
# Only covers rules the brief names. Rules 3, 4, 5, 9 and 11 are NOT covered yet.
EXPECTED = [
    {"parent": "STUB-A", "counter": "STUB-B", "as_of": "2020-01-01", "outcome": "pruned",  "reason": "SMALLER_BENCH"},
    {"parent": "STUB-A", "counter": "STUB-D", "as_of": "2020-01-01", "outcome": "pruned",  "reason": "LOWER_COURT"},
    {"parent": "STUB-A", "counter": "STUB-E", "as_of": "2020-01-01", "outcome": "pruned",  "reason": "FUTURE_LAW"},
    {"parent": "STUB-A", "counter": "STUB-C", "as_of": "2020-01-01", "outcome": "valid",   "reason": "LARGER_BENCH_PREVAILS"},
    {"parent": "STUB-A", "counter": "STUB-F", "as_of": "2020-01-01", "outcome": "live_vulnerability", "reason": "COORDINATE_LATER"},
    {"parent": "STUB-A", "counter": "AIR-19xx-MISSING", "as_of": "2020-01-01", "outcome": "pruned", "reason": "UNRESOLVED_CITATION"},
    # to be confirmed with C / Prof. Mehta (not stated in the brief):
    {"parent": "STUB-A", "counter": "STUB-ASOF-DAY", "as_of": "2020-01-01", "outcome": "TBD",
     "note": "brief says 'before this date' -> a case ON the date should be FUTURE_LAW (strict <)"},
    {"parent": "STUB-A", "counter": "STUB-UNK-BENCH", "as_of": "2020-01-01", "outcome": "TBD",
     "note": "bench unknown: policy not decided (bench rules fire? skip? flag?)"},
    {"parent": "STUB-A", "counter": "STUB-HC-UNK", "as_of": "2020-01-01", "outcome": "TBD",
     "note": "no date and no bench: policy not decided"},
]


def main() -> None:
    ids = [a.authority_id for a in AUTHORITIES]
    assert len(ids) == len(set(ids)), "duplicate authority_id in stub"
    assert "AIR-19xx-MISSING" not in ids  # deliberately absent -> rule 1 test

    Path("mock").mkdir(exist_ok=True)
    payload = {
        "synthetic": True,
        "note": "Test fixtures, not real case law.",
        "authorities": [a.model_dump(mode="json") for a in AUTHORITIES],
        "expected": EXPECTED,
    }
    Path("mock/stub_registry.json").write_text(json.dumps(payload, indent=2))

    reg = pd.DataFrame(payload["authorities"])
    db = duckdb.connect("data/registry_stub.duckdb")
    db.execute("DROP TABLE IF EXISTS authority_registry")
    db.execute(REGISTRY_DDL)
    db.execute("INSERT INTO authority_registry BY NAME SELECT * FROM reg")

    print(f"{len(AUTHORITIES)} synthetic authorities written")
    print(db.execute("""SELECT authority_id, court, decision_date, bench_size, status
                        FROM authority_registry ORDER BY decision_date NULLS LAST""").fetchdf().to_string(index=False))


if __name__ == "__main__":
    main()