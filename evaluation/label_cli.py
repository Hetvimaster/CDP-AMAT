"""
evaluation/label_cli.py

Label treatment_candidate rows one at a time in the terminal. Saves after EVERY row, so quitting loses nothing.
  python evaluation/label_cli.py --selftest
  python evaluation/label_cli.py            label the next unlabelled rows (important treatments first)

Keys:  o = ok   w = wrong_target   n = not_treatment   u = unsure   s = skip for now   q = quit
After `o` it asks:  y = the source judgment itself applies the treatment ("we overrule ...")
                    n = it only reports/quotes another court
Needs data/eval/treatment_labels.csv (python evaluation/treatment_eval.py --export). Does not touch the database.
"""
import argparse
import os
import sys
import textwrap
from pathlib import Path

import pandas as pd

CSV = Path("data/eval/treatment_labels.csv")
IMPORTANT = {"OVERRULED", "PER_INCURIAM", "DOUBTED", "REFERRED_LARGER_BENCH"}
TIER_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
CHOICE = {"o": "ok", "w": "wrong_target", "n": "not_treatment", "u": "unsure"}


def todo(df: pd.DataFrame) -> list:
    """Row positions still unlabelled: important treatments first, then HIGH -> MEDIUM -> LOW, file order kept."""
    pos = [i for i in range(len(df)) if df.at[i, "label"] == ""]
    return sorted(pos, key=lambda i: (0 if df.at[i, "treatment"] in IMPORTANT else 1,
                                      TIER_RANK.get(df.at[i, "tier"], 3)))


def apply(df: pd.DataFrame, i: int, label: str, by_source: str = "") -> None:
    df.at[i, "label"] = label
    df.at[i, "by_source"] = by_source if label == "ok" else ""


def save(df: pd.DataFrame) -> None:
    tmp = CSV.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, CSV)                       # the real file is replaced in one step, never half-written


def ask(prompt: str, allowed: set) -> str:
    while True:
        x = input(prompt).strip().lower()
        if x in allowed:
            return x


def selftest() -> int:
    df = pd.DataFrame({"treatment": ["FOLLOWED", "OVERRULED", "OVERRULED", "DOUBTED"],
                       "tier": ["HIGH", "LOW", "MEDIUM", "HIGH"],
                       "label": ["", "", "", "ok"], "by_source": ["", "", "", "y"]})
    order = todo(df)
    apply(df, 1, "ok", "y")
    apply(df, 2, "unsure", "y")
    checks = [
        ("labelled rows are skipped", 3 not in order),
        ("important treatments come first, best tier first", order == [2, 1, 0]),
        ("ok keeps by_source", df.at[1, "label"] == "ok" and df.at[1, "by_source"] == "y"),
        ("by_source is cleared for non-ok labels", df.at[2, "by_source"] == ""),
    ]
    failed = 0
    for name, ok in checks:
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    if not CSV.exists():
        sys.exit(f"{CSV} not found: run  python evaluation/treatment_eval.py --export  first")
    df = pd.read_csv(CSV, dtype=str).fillna("")
    queue = todo(df)
    total = len(df)
    print(f"{total - len(queue)}/{total} rows labelled, {len(queue)} to go.  Keys: o ok | w wrong_target | n not_treatment | u unsure | s skip | q quit\n")
    for i in queue:
        r = df.loc[i]
        print("=" * 100)
        print(f"{total - len(todo(df)) + 1}/{total}   {r['treatment']}   tier={r['tier']}   flags=[{r['flags']}]   source={r['source']}")
        print(f"TARGET CITED : {r['target_key']}")
        print(f"TARGET TITLE : {r['target_title'] or '(not resolved to a registry row)'}")
        print("SENTENCE     :\n" + textwrap.indent(textwrap.fill(r["sentence"], 96), "   "))
        k = ask("label [o/w/n/u/s/q] > ", {"o", "w", "n", "u", "s", "q"})
        if k == "q":
            break
        if k == "s":
            continue
        by = ask("does the SOURCE judgment itself apply it? [y/n] > ", {"y", "n"}) if k == "o" else ""
        apply(df, i, CHOICE[k], by)
        save(df)
    print(f"\nsaved. {int((df['label'] != '').sum())}/{total} rows labelled. Run:  python evaluation/treatment_eval.py --score")


if __name__ == "__main__":
    main()