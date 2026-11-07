"""
evaluation/treatment_eval.py

Precision of treatment_candidate, measured from YOUR labels.
  python evaluation/treatment_eval.py --selftest
  python evaluation/treatment_eval.py --export     add rows to data/eval/treatment_labels.csv (existing labels are kept)
  python evaluation/treatment_eval.py --score      precision by tier and treatment from the labelled rows

Columns you fill in:
  label      ok | wrong_target | not_treatment | unsure
  by_source  y | n   (only for ok rows: does the SOURCE judgment itself apply the treatment, or only report another court's?)
  note       free text
Read-only on the database. Does NOT change authority_registry.status.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

DB_PATH = "data/registry.duckdb"
CSV = Path("data/eval/treatment_labels.csv")
LABELS = {"ok", "wrong_target", "not_treatment", "unsure"}
TIER_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
HUMAN = ["label", "by_source", "note"]
COLS = ["row_id", "source", "para_no", "treatment", "tier", "flags", "target_key", "target_authority", "target_title",
        "sentence", "label", "by_source", "note"]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def merge_labels(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """New rows are added; rows already in `old` keep their human columns; old rows no longer produced are kept too."""
    old = old.fillna("").astype(str)
    keep = old.set_index("row_id")[HUMAN].to_dict("index")
    new = new.copy()
    for c in HUMAN:
        new[c] = [keep.get(r, {}).get(c, "") for r in new["row_id"]]
    gone = old[~old["row_id"].isin(new["row_id"])]
    return pd.concat([new, gone[COLS]], ignore_index=True)[COLS]


def score(df: pd.DataFrame) -> list[str]:
    df = df.fillna("").astype(str)
    bad = sorted(set(df.loc[(df["label"] != "") & ~df["label"].isin(LABELS), "label"]))
    lab = df[df["label"].isin(LABELS - {"unsure"})]
    out = [f"rows: {len(df)} | labelled: {int((df['label'] != '').sum())} | counted (not unsure): {len(lab)}"
           + (f" | UNKNOWN LABEL VALUES: {bad}" if bad else "")]
    for col in ("tier", "treatment"):
        out.append(f"\nprecision by {col} (ok / counted, 95% Wilson):")
        for v, g in lab.groupby(col):
            k, n = int((g["label"] == "ok").sum()), len(g)
            lo, hi = wilson(k, n)
            out.append(f"  {v:<24} {k:>3}/{n:<3} = {k / n:5.1%}   [{lo:5.1%} - {hi:5.1%}]")
    ok = lab[lab["label"] == "ok"]
    done = ok[ok["by_source"].isin(["y", "n"])]
    if len(done):
        out.append(f"\nof {len(done)} ok rows with by_source filled: source applies it itself in "
                   f"{int((done['by_source'] == 'y').sum())}, only reports another court in {int((done['by_source'] == 'n').sum())}")
    return out


def selftest() -> int:
    def frame(ids):
        return pd.DataFrame([{**{c: "" for c in COLS}, "row_id": i, "tier": "HIGH", "treatment": "OVERRULED"} for i in ids])
    old = frame(["a", "b"])
    old.loc[0, ["label", "by_source", "note"]] = ["ok", "y", "checked"]
    merged = merge_labels(frame(["a", "c"]), old)
    s = pd.DataFrame({"row_id": list("abcd"), "tier": ["HIGH"] * 3 + ["LOW"], "treatment": ["OVERRULED"] * 4,
                      "label": ["ok", "ok", "wrong_target", "unsure"], "by_source": ["y", "n", "", ""]})
    text = "\n".join(score(s))
    lo, hi = wilson(8, 10)
    checks = [
        ("existing label survives a re-export", merged.loc[merged.row_id == "a", "label"].iloc[0] == "ok"
         and merged.loc[merged.row_id == "a", "note"].iloc[0] == "checked"),
        ("new row is added unlabelled", merged.loc[merged.row_id == "c", "label"].iloc[0] == ""),
        ("a labelled row that is no longer produced is kept", "b" in set(merged.row_id)),
        ("unsure rows are not counted", "counted (not unsure): 3" in text),
        ("precision 2/3 for HIGH", "2/3" in text),
        ("by_source summary", "source applies it itself in 1, only reports another court in 1" in text),
        ("wilson interval 8/10", abs(lo - 0.490) < 0.005 and abs(hi - 0.943) < 0.005),
    ]
    failed = 0
    for name, ok in checks:
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


def export() -> None:
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("""SELECT c.source, c.para_no, c.treatment, c.tier, c.flags, c.target_key, c.target_authority,
                               r.title AS target_title, c.evidence, c.priority
                        FROM treatment_candidate c LEFT JOIN authority_registry r ON r.authority_id = c.target_authority""").fetchdf()
    con.close()
    df["tier_rank"] = df["tier"].map(TIER_RANK)
    df = df.sort_values(["tier_rank", "priority"], ascending=[True, False]).reset_index(drop=True)
    df["row_id"] = df["source"] + "|" + df["target_key"] + "|" + df["treatment"]
    df["sentence"] = df["evidence"].map(lambda e: " ".join((json.loads(e)[0] if e else "").split())[:300])
    for c in HUMAN:
        df[c] = ""
    new = df[COLS]
    CSV.parent.mkdir(parents=True, exist_ok=True)
    out = merge_labels(new, pd.read_csv(CSV, dtype=str)) if CSV.exists() else new
    out.to_csv(CSV, index=False)
    print(f"{len(out)} rows -> {CSV} ({int((out['label'].fillna('') != '').sum())} already labelled)")
    print("fill in `label` (ok | wrong_target | not_treatment | unsure) and `by_source` (y | n), then run --score")
    print("tip: label the HIGH and MEDIUM rows of OVERRULED / PER_INCURIAM / DOUBTED / REFERRED_LARGER_BENCH first")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    if a.export:
        export()
    elif a.score:
        if not CSV.exists():
            sys.exit(f"{CSV} not found: run --export first")
        print("\n".join(score(pd.read_csv(CSV, dtype=str))))
    else:
        sys.exit("use --selftest, --export or --score")


if __name__ == "__main__":
    main()