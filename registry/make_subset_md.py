"""
registry/make_subset_md.py

Write SUBSET.md from facts in data/registry.duckdb, the parse reports and the
hand-verification CSVs, so the numbers are computed, not typed by hand.

Usage:  python registry/make_subset_md.py --years 2018 2019
"""
import argparse
import glob
import json
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--out", default="SUBSET.md")
    args = ap.parse_args()
    years = sorted(args.years)

    db = duckdb.connect("data/registry.duckdb", read_only=True)
    sl = db.execute("""
        SELECT authority_id, year, decision_date, bench_size, bench_size_known, is_constitution_bench
        FROM authority_registry WHERE in_tier2
    """).fetchdf()
    ids = set(sl["authority_id"])
    total_reg = db.execute("SELECT count(*) FROM authority_registry").fetchone()[0]

    # ---- sanity checks --------------------------------------------------
    print("=== CHECKS ===")
    outside = sl[~sl["year"].isin(years)]
    print(f"in_tier2 rows whose decision year is outside {years}: {len(outside)}")
    if len(outside):
        print(outside.head(5).to_string(index=False))

    parsed_ids = []
    for y in years:
        parsed_ids += [p.stem for p in Path(f"data/parsed/year={y}").glob("*.json")]
    print(f"parsed files: {len(parsed_ids)} | unique ids: {len(set(parsed_ids))} "
          f"| ids appearing in more than one folder: {len(parsed_ids) - len(set(parsed_ids))}")
    print(f"parsed ids not in the slice (e.g. dropped duplicate listings): {len(set(parsed_ids) - ids)}")
    print(f"slice ids with no parsed file: {len(ids - set(parsed_ids))}")

    # ---- parse report (a judgment listed in two folders is counted once) ----
    rep = pd.concat([pd.read_csv(f"data/interim/parse_report_{y}.csv") for y in years])
    rep = rep.drop_duplicates("authority_id")
    rep = rep[rep["authority_id"].isin(ids)]
    status_counts = rep["status"].value_counts()
    skipped = rep["skipped"].fillna(0)

    # ---- bench flags stored by 04 in the parsed json -------------------------
    seen, no_tail = set(), []
    for y in years:
        for f in Path(f"data/parsed/year={y}").glob("*.json"):
            if f.stem in ids and f.stem not in seen:
                seen.add(f.stem)
                flags = (json.loads(f.read_text()).get("bench") or {}).get("flags") or []
                if "no_tail" in flags:
                    no_tail.append(f.stem)
    print(f"bench accepted without a 'JJ.' ending (flag no_tail): {len(no_tail)} -> {sorted(no_tail)}")

    # ---- hand verification, compared with the CURRENT registry ---------------
    vfiles = sorted(glob.glob("data/interim/bench_verification*.csv"))
    frames = [pd.read_csv(f, usecols=["authority_id", "true_bench_size"]) for f in vfiles]
    ver = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["authority_id", "true_bench_size"])
    ver = ver[ver["true_bench_size"].notna()].drop_duplicates("authority_id", keep="last").copy()
    ver["true_bench_size"] = ver["true_bench_size"].astype(int)
    ver = ver.merge(sl[["authority_id", "year", "bench_size"]], on="authority_id", how="inner")
    ver["correct"] = ver["bench_size"] == ver["true_bench_size"]
    n_ver, n_ok = len(ver), int(ver["correct"].sum())
    print(f"hand-checked judgments in the slice: {n_ver} | agree with registry: {n_ok}")
    if n_ver > n_ok:
        print("MISMATCHES:")
        print(ver[~ver["correct"]][["authority_id", "bench_size", "true_bench_size"]].to_string(index=False))

    big_ids = set(sl[sl["is_constitution_bench"].fillna(False).astype(bool)]["authority_id"])
    big_checked = len(big_ids & set(ver["authority_id"]))
    print(f"Constitution benches in slice: {len(big_ids)} | hand-checked: {big_checked}")

    # ---- facts for the document -------------------------------------------
    per_year = sl.groupby("year").size()
    known = sl[sl["bench_size_known"]]
    dist = known.groupby("bench_size").size()
    ver_by_year = ver.groupby("year").size()
    ver_by_size = ver.groupby("bench_size").size()
    d0 = pd.to_datetime(sl["decision_date"]).min().date()
    d1 = pd.to_datetime(sl["decision_date"]).max().date()

    lines = []
    A = lines.append
    A("# SUBSET.md: Tier 2 test slice (single source of truth)")
    A("")
    A(f"Generated {date.today().isoformat()} by `registry/make_subset_md.py`. Numbers come from `data/registry.duckdb`, the parse reports and the hand-verification CSVs.")
    A("")
    A("## Decision")
    A(f"- **Tier 2 slice: judgments decided in {', '.join(map(str, years))}** (all bench sizes kept, none dropped for small benches).")
    A("- Proposed by Member B. Open to change by the team; widen after the pipeline passes end to end.")
    A("- The slice is defined by the registry (`in_tier2 = TRUE`), not by PDF folders. A judgment can be listed under two year folders, so folders can double count.")
    A("")
    A("## What is in the slice")
    A(f"- Judgments in the slice: **{len(sl):,}** (registry total: {total_reg:,})")
    A("- By decision year: " + ", ".join(f"{int(y)}: {int(n):,}" for y, n in per_year.items()))
    A(f"- Decision dates range from {d0} to {d1}")
    A(f"- Bench size known (parsed from the page-1 header): {len(known):,} of {len(sl):,}")
    A("- Bench size distribution: " + ", ".join(f"{int(k)} judges: {int(v):,}" for k, v in dist.items()))
    A(f"- Constitution benches (5 or more judges): {len(big_ids)}")
    A(f"- Bench accepted although the header has no 'JJ.' ending (flag `no_tail`): {len(no_tail)}")
    A("")
    A("## Bench verification (hand-checked against the PDF page-1 header)")
    A(f"- **{n_ver} judgments checked** ({', '.join(f'{int(y)}: {int(n)}' for y, n in ver_by_year.items())}); **{n_ok} agree** with the registry.")
    A(f"- Constitution benches (5+ judges) in the slice: {len(big_ids)}; checked: {big_checked}.")
    A("- Checked by bench size (registry value): " + ", ".join(
        f"{int(k)} judges: {int(n)} of {int(dist.get(k, 0)):,}" for k, n in ver_by_size.items()))
    A(f"- Rows accepted without a 'JJ.' ending: {len(no_tail)} in the slice.")
    A("- This shows the parser reads the printed header correctly. It does not test whether the header matches who actually sat. Only clean-text years were checked.")
    A("")
    A("## Text parsing status in the slice")
    for s, n in status_counts.items():
        A(f"- `{s}`: {int(n):,}")
    A(f"- Judgments with at least one skipped paragraph number: {int((skipped > 0).sum()):,} (total skipped numbers: {int(skipped.sum()):,}). A skipped number may be a lost paragraph or a gap in the source; not yet separated.")
    A("")
    A("## Known limits (at the time of writing)")
    A("- Bench size is **not** in the metadata. It is parsed from page 1 of the PDF, so it is **unknown** for every judgment outside this slice (`bench_size_known = FALSE`). Rules that compare benches cannot fire on those authorities until the team agrees what to do.")
    A("- Judge names are cleaned strings, not canonical IDs. Do not count or group by judge name yet.")
    A("- Some PDFs contain more than one case. Not yet handled; the registry row describes the first case only.")
    A("- Registry `title` is copied from the metadata and is sometimes wrong (e.g. one title starts with a bench line). Do not rely on it for matching.")
    A("- Years 2012 and 2017 are OCR scans (unreliable bench and paragraph parsing). 2018, 2019 and 2025 are clean digital text. Other years have not been checked.")
    A("")
    A("## Rebuild")
    A("```bash")
    for y in years:
        A(f"python ingest/02_download_tier2.py --years {y}")
        A(f"python ingest/04_parse_pdfs.py --year {y}")
    A(f"python registry/apply_bench.py --years {' '.join(map(str, years))} --mark-tier2")
    A(f"python registry/make_subset_md.py --years {' '.join(map(str, years))}")
    A("```")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()