"""
registry/bench_sampler.py - hand-verification of bench sizes (brief: ~100, against the PDF headers).

Step 1:  python registry/bench_sampler.py --make --years 2019
         -> data/interim/bench_verification_2019.csv   (refuses to overwrite an existing file)
Step 2:  python registry/bench_sampler.py --review --file data/interim/bench_verification_2019.csv
         Shows ONLY the page-1 header (not the parsed answer). Count the judges, type the number.
         (Don't open the CSV in a spreadsheet first: it contains the parsed answer.)
Step 3:  python registry/bench_sampler.py --score
         Scores EVERY data/interim/bench_verification*.csv together.

The sample is stratified: benches of 5+ judges and rows accepted without a 'JJ.' ending are always
included, 2- and 3-judge benches are sampled at random. Judge accuracy PER SIZE; the overall figure
is not a population estimate.
"""
import argparse
import glob
import json
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd
import pymupdf

from registry.bench_parser import DATE_RE, LOOSE_DATE_RE

DB = "data/registry.duckdb"
PATTERN = "data/interim/bench_verification*.csv"
PER_SIZE = {1: 10, 2: 25, 3: 20, 4: 10}   # sampled at random
MAX_LARGE = 40                             # benches of 5+ judges: take all, up to this many


def header_text(aid: str) -> str | None:
    hits = glob.glob(f"data/raw/year=*/english/{aid}_EN.pdf")
    if not hits:
        return None
    with pymupdf.open(hits[0]) as doc:
        t = doc[0].get_text()
    t = re.sub(r"\n(?:[A-H]\n)+", "\n", t)                 # margin letters
    m = DATE_RE.search(t) or LOOSE_DATE_RE.search(t)
    start = m.start() if m else 0
    return re.sub(r"\s+", " ", t[start:start + 420]).strip()


def parsed_flags(aid: str) -> str:
    hits = glob.glob(f"data/parsed/year=*/{aid}.json")
    if not hits:
        return ""
    bench = json.loads(Path(hits[0]).read_text()).get("bench") or {}
    return ",".join(bench.get("flags") or [])


def make(years: list[int], out: Path) -> None:
    if out.exists():
        sys.exit(f"{out} already exists and may hold hand-checked answers. "
                 f"Use another --file name, or delete it yourself if you really want to start over.")
    year_list = ",".join(str(int(y)) for y in years)
    con = duckdb.connect(DB, read_only=True)
    df = con.execute(f"""SELECT authority_id, year, left(title, 60) AS title, bench_size, judges
                         FROM authority_registry
                         WHERE bench_size_known AND year IN ({year_list})""").fetchdf()
    if df.empty:
        sys.exit(f"no judgments with a known bench for years {years}. Did you run apply_bench.py?")
    df["judges"] = df["judges"].map(lambda l: " | ".join(list(l)) if l is not None else "")
    df["flags"] = df["authority_id"].map(parsed_flags)

    parts = []
    for size, g in df.groupby(df["bench_size"].clip(upper=5)):
        if size >= 5:
            parts.append(g.head(MAX_LARGE))
        else:
            parts.append(g.sample(min(PER_SIZE.get(int(size), 10), len(g)), random_state=42))
    parts.append(df[df["flags"].str.contains("no_tail")])    # always check these
    s = pd.concat(parts).drop_duplicates("authority_id").sample(frac=1, random_state=1).reset_index(drop=True)
    s["header"] = s["authority_id"].map(header_text)
    s["true_bench_size"] = ""
    out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(out, index=False)
    print(f"{len(s)} rows -> {out}")
    print(s["bench_size"].value_counts().sort_index().to_string())
    print(f"rows accepted without a 'JJ.' ending: {int(s['flags'].str.contains('no_tail').sum())}")
    print(f"\nNext:  python registry/bench_sampler.py --review --file {out}")


def review(path: Path) -> None:
    df = pd.read_csv(path, dtype={"true_bench_size": "Int64"})
    todo = df.index[df["true_bench_size"].isna()]
    print(f"{len(todo)} rows left. For each one, count the judges named in the header and type the number.")
    print("Type s to skip a row, q to save and quit. Progress is saved after every answer.\n")
    for n, i in enumerate(todo, 1):
        row = df.loc[i]
        print("-" * 78)
        print(f"[{n}/{len(todo)}] {row['authority_id']}  {row['title']}")
        print(textwrap.fill(str(row["header"]), 90))
        while True:
            ans = input("number of judges> ").strip().lower()
            if ans in ("q", "s") or ans.isdigit():
                break
            print("  type a number, s or q")
        if ans == "q":
            break
        if ans.isdigit():
            df.loc[i, "true_bench_size"] = int(ans)
            df.to_csv(path, index=False)
    print("\nsaved. Run:  python registry/bench_sampler.py --score")


def score() -> None:
    files = sorted(glob.glob(PATTERN))
    if not files:
        sys.exit(f"no files match {PATTERN}")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["file"] = Path(f).name
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    done = df[df["true_bench_size"].notna()].copy()
    if done.empty:
        sys.exit("fill the true_bench_size column first")
    done["true_bench_size"] = done["true_bench_size"].astype(int)
    done["correct"] = done["bench_size"] == done["true_bench_size"]

    print("per file:")
    for name, g in done.groupby("file"):
        print(f"  {name}: checked {len(g)}, correct {int(g['correct'].sum())}")
    n, k = len(done), int(done["correct"].sum())
    print(f"\nCOMBINED: checked {n} | correct {k} | accuracy {k / n:.1%}")
    print("\nper parsed bench size:")
    print(done.groupby("bench_size")["correct"].agg(["count", "sum", "mean"]).to_string())
    if "flags" in done.columns:
        nt = done[done["flags"].fillna("").str.contains("no_tail")]
        print(f"\nrows accepted without a 'JJ.' ending: checked {len(nt)}, correct {int(nt['correct'].sum())}")
    wrong = done[~done["correct"]]
    if len(wrong):
        print("\nWRONG:")
        print(wrong[["file", "authority_id", "bench_size", "true_bench_size", "judges"]].to_string(index=False))
    else:
        print(f"\nno errors in {n} checks -> error rate is below about {3 / n:.1%} at 95% confidence (rule of three)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--years", type=int, nargs="+", help="decision years to sample from (with --make)")
    ap.add_argument("--file", help="CSV path (default for --make: data/interim/bench_verification_<years>.csv)")
    a = ap.parse_args()
    if a.make:
        if not a.years:
            ap.error("--make needs --years, e.g. --make --years 2019")
        default = f"data/interim/bench_verification_{'_'.join(map(str, sorted(a.years)))}.csv"
        make(a.years, Path(a.file or default))
    elif a.review:
        if not a.file:
            ap.error("--review needs --file")
        review(Path(a.file))
    elif a.score:
        score()
    else:
        ap.error("use --make, --review or --score")