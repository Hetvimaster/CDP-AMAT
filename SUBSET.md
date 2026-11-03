# SUBSET.md: Tier 2 test slice (full text + embeddings)

Decided 3 November 2026 by B. C to acknowledge.

## Slice
Decision years **2018 and 2019**, one contiguous window, as the brief allows (2 to 3 years).
Every bench size in those years is kept. Nothing is dropped for having fewer than 5 judges.

## Size (from data/registry.duckdb)
| Year | Judgments | 2 judges | 3 judges | 5 judges |
|---|---|---|---|---|
| 2018 | 793 | 612 | 168 | 13 |
| 2019 | 1,049 | 848 | 194 | 7 |
| Total | 1,842 | 1,460 | 362 | 20 |

The slice has 20 benches of 5 judges, so rule 8 (LARGER_BENCH_PREVAILS) can fire on real data.
No bench of 7 or more is in the slice. Test those cases with the hand-made registry cases.

## Indexing rules
- The indexer takes its list from the registry (`in_tier2 = TRUE`), not from the PDF folders.
- Skip `extra_case` in the three 2018 two-case PDFs whose second case has its own registry row
  (`2018_4_509_520`, `2018_4_599_611`, `2018_6_838_852`). Its text is identical to that row's text.
- Three more 2018 PDFs hold a second case with no registry row (Wockhardt in `2018_12_263_281`,
  Suresh Kumar Kohli in `2018_3_287_323`, Mohan Lal v. Nand Lal in `2018_3_68_82`).
  Their `extra_case` text (12, 22 and 9 paragraphs) is not indexed for now.

## Bench-size accuracy
138 benches in 2018 and 2019 were checked by hand against the PDF headers: 138 correct
(67 of 2 judges, 51 of 3, all 20 of 5). The 2- and 3-judge groups are random samples, so they are
not population estimates. 2024 benches are NOT hand-verified.

## Outside the slice
- 2024 is downloaded and parsed (782 judgments, benches of 2, 3, 5, 7, 8 and 9) but is not embedded.
- All other years are Tier 1 (registry only). Citations to them still resolve in the registry.