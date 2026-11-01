# SUBSET.md: Tier 2 test slice (single source of truth)

Generated 2026-11-01 by `registry/make_subset_md.py`. Numbers come from `data/registry.duckdb`, the parse reports and the hand-verification CSVs.

## Decision
- **Tier 2 slice: judgments decided in 2018, 2019** (all bench sizes kept, none dropped for small benches).
- Proposed by Member B. Open to change by the team; widen after the pipeline passes end to end.
- The slice is defined by the registry (`in_tier2 = TRUE`), not by PDF folders. A judgment can be listed under two year folders, so folders can double count.

## What is in the slice
- Judgments in the slice: **1,842** (registry total: 38,394)
- By decision year: 2018: 793, 2019: 1,049
- Decision dates range from 2018-01-04 to 2019-12-18
- Bench size known (parsed from the page-1 header): 1,842 of 1,842
- Bench size distribution: 2 judges: 1,460, 3 judges: 362, 5 judges: 20
- Constitution benches (5 or more judges): 20
- Bench accepted although the header has no 'JJ.' ending (flag `no_tail`): 3

## Bench verification (hand-checked against the PDF page-1 header)
- **138 judgments checked** (2018: 83, 2019: 55); **138 agree** with the registry.
- Constitution benches (5+ judges) in the slice: 20; checked: 20.
- Checked by bench size (registry value): 2 judges: 67 of 1,460, 3 judges: 51 of 362, 5 judges: 20 of 20
- Rows accepted without a 'JJ.' ending: 3 in the slice.
- This shows the parser reads the printed header correctly. It does not test whether the header matches who actually sat. Only clean-text years were checked.

## Text parsing status in the slice
- `ok`: 1,832
- `unnumbered`: 9
- `no_body_marker`: 1
- Judgments with at least one skipped paragraph number: 85 (total skipped numbers: 136). A skipped number may be a lost paragraph or a gap in the source; not yet separated.

## Known limits (at the time of writing)
- Bench size is **not** in the metadata. It is parsed from page 1 of the PDF, so it is **unknown** for every judgment outside this slice (`bench_size_known = FALSE`). Rules that compare benches cannot fire on those authorities until the team agrees what to do.
- Judge names are cleaned strings, not canonical IDs. Do not count or group by judge name yet.
- Some PDFs contain more than one case. Not yet handled; the registry row describes the first case only.
- Registry `title` is copied from the metadata and is sometimes wrong (e.g. one title starts with a bench line). Do not rely on it for matching.
- Years 2012 and 2017 are OCR scans (unreliable bench and paragraph parsing). 2018, 2019 and 2025 are clean digital text. Other years have not been checked.

## Rebuild
```bash
python ingest/02_download_tier2.py --years 2018
python ingest/04_parse_pdfs.py --year 2018
python ingest/02_download_tier2.py --years 2019
python ingest/04_parse_pdfs.py --year 2019
python registry/apply_bench.py --years 2018 2019 --mark-tier2
python registry/make_subset_md.py --years 2018 2019
```
