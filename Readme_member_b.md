# CDP-AMAT: Member B (data, registry, citations, indexing, retrieval)

This file explains what Member B built, how to use it, and what it does **not** do.
If you only want to call the search, read sections 1 to 4.

- **1. What this part does**
- **2. Quick start: call `retrieve()`**
- **3. What `retrieve()` returns**
- **4. Rules you must know** (as-of year, unknown values, unverified treatments)
- **5. What is in `data/registry.duckdb`**
- **6. Numbers and how good it is**
- **7. What is NOT done**
- **8. Rebuilding everything**
- **9. Files in this part**

---

## 1. What this part does

The reasoning system needs a library of Indian Supreme Court judgments and a way to search it.
Member B built that library and the search:

1. **Library (registry):** a table of 38,394 authorities (cases), with title, decision year and, where known, the number of judges (bench size).
2. **Full text slice (Tier 2):** the 1,842 judgments decided in **2018 and 2019**, parsed into paragraphs. Only these have searchable text.
3. **Citations:** code that finds citations such as `(2014) 3 SCC 183` inside a judgment and matches each to an authority in the registry.
4. **Citation graph:** who cites whom (7,633 links from the Tier 2 judgments).
5. **Treatment candidates:** sentences that say a case was overruled, doubted, held per incuriam, referred to a larger bench, distinguished or followed, with the case they are about.
6. **Search:** keyword search (BM25) plus meaning search (embeddings), merged, with a time filter.

Everything is behind one function: `retrieve()`.

## 2. Quick start: call `retrieve()`

Run from the repository root (`CDP_AMAT/`) so the imports work.

```python
import duckdb
from retrieval.retrieve import retrieve, load_dense

con = duckdb.connect("data/registry.duckdb", read_only=True)
dense = load_dense(con)          # None (with a warning) if embeddings are missing: BM25 only then

out = retrieve(con, "doctrine of per incuriam", k=8, as_of_year=2018, dense=dense)

out["hits"]          # paragraphs that match the query
out["cited"]         # authorities cited by those judgments
out["authorities"]   # facts about every hit judgment and cited authority (bench size, year, ...)
out["treatments"]    # treatment candidates against those authorities (unverified)
```

Command line, to try it:

```bash
python retrieval/retrieve.py "doctrine of per incuriam" --as-of 2018
python retrieval/retrieve.py "doctrine of per incuriam" --as-of 2018 --no-dense   # BM25 only
```

Parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `con` | | a DuckDB connection to `data/registry.duckdb` (open it `read_only=True`) |
| `query` | | the search text |
| `k` | 10 | maximum number of paragraphs returned |
| `as_of_year` | None | the time filter (see section 4). None means no filter |
| `per_authority` | 3 | at most this many paragraphs from one judgment, so one long judgment cannot fill the list |
| `expand` | True | also return `cited`, `authorities`, `treatments`. False returns `hits` only (faster) |
| `dense` | None | result of `load_dense(con)`. None means BM25 only |

## 3. What `retrieve()` returns

It returns a Python dict of four pandas tables. Each is empty (but has its columns) when nothing is found.

**`hits`**: matching paragraphs, best first.

| Column | Meaning |
|---|---|
| `authority_id` | the judgment the paragraph belongs to |
| `para_no` | paragraph number inside that judgment |
| `year` | decision year of that judgment |
| `score` | ranking score. With embeddings it is a fused score (about 0.01 to 0.03). With `dense=None` it is the BM25 score (can be 10 or more). Do not compare scores between the two modes |
| `text` | the paragraph text |

**`cited`**: authorities that the hit judgments cite (at most 20, most cited first). The hit judgments themselves are not repeated here.

| Column | Meaning |
|---|---|
| `authority_id`, `title`, `year` | which case it is |
| `bench_size` | number of judges. **Empty (NA) when unknown** |
| `bench_size_known` | True only when the bench size was read and accepted |
| `status` | always `unknown` for now (see section 7) |
| `cited_by` | how many of the hit judgments cite it |
| `mentions` | total number of times they cite it |

**`authorities`**: one row per hit judgment and per cited authority, with `authority_id, title, year, bench_size, bench_size_known, status` and a `role` column (`hit` or `cited`). Use this when you need the bench size of everything that came back.

**`treatments`**: treatment candidates against the authorities in `authorities`.

| Column | Meaning |
|---|---|
| `authority_id` | the authority the treatment is about (the one being overruled, doubted, ...) |
| `treatment` | `OVERRULED`, `PER_INCURIAM`, `DOUBTED`, `REFERRED_LARGER_BENCH`, `DISTINGUISHED` or `FOLLOWED` |
| `n_sources` | how many different judgments contain a sentence like this |
| `n_high_sources` | how many of those sentences have tier HIGH (the most reliable pattern) |
| `best_tier` | `HIGH`, `MEDIUM` or `LOW`, the best tier among the sentences |
| `sources` | the judgments that contain them, separated by ` ; ` |

## 4. Rules you must know

**As-of year.** `as_of_year=2018` means "pretend it is 2018".
- A paragraph is returned only if its judgment was decided in or before 2018.
- A cited authority is returned only if it was decided in or before 2018.
- A treatment is counted only if the judgment that contains it was decided in or before 2018.
- The filter works on the **year only**. A judgment decided later in the same year is still visible.
- `year` is the decision year stored in the registry. Do not read the year from the `authority_id` prefix: for report-based ids it is the report volume year and can differ by one.

**Unknown is not small.** `bench_size` is empty (NA) when we could not read it. Never treat an unknown bench as a small bench in pruning. Check `bench_size_known` first.

**Treatments are unverified candidates.** They come from text patterns. Nobody has checked them by hand, so we have **no precision number**. The self-test (44/44) only proves the patterns behave as designed on test sentences. Treat a treatment as a clue, not a fact. Registry `status` stays `unknown` for every case.

**Text exists only for 2018 and 2019.** Older cases appear in `cited` and `authorities` (title, year, bench size) but never in `hits`, because their full text is not in the index.

**Authority ids.** Format `{year}_{volume}_{first page}_{last page}`, for example `2018_2_1_231`. An `S_` prefix marks a Supplementary volume. The id is the file name of the judgment PDF.

## 5. What is in `data/registry.duckdb`

| Table | What it holds | Built by |
|---|---|---|
| `authority_registry` | one row per authority: `authority_id, title, year, in_tier2, bench_size, bench_size_known, bench_size_source, judges, is_constitution_bench, status` | registry scripts, `apply_bench.py`, `fill_older_benches.py` |
| `citation_alias` | citation key (for example `SCC\|2014\|3\|183`) to authority, with `n_candidates` and `support` | `registry/build_aliases.py` |
| `citation_edge` | `source, target, mentions, target_in_tier2`: judgment `source` cites authority `target` | `registry/build_citation_graph.py` |
| `treatment_candidate` | one row per (source judgment, cited case, treatment), with `tier`, `flags`, `resolution`, `evidence` | `registry/extract_treatments.py` |
| `treatment_summary` | the same, summed per cited case and treatment, with an evidence level | `registry/extract_treatments.py` |
| `bm25_doc`, `bm25_posting`, `bm25_term`, `bm25_stats` | the keyword index over paragraphs | `indexing/build_bm25.py` |

Outside the database: `data/index/para_emb.npy` and `data/index/para_emb_meta.json` (the paragraph embeddings, model `BAAI/bge-small-en-v1.5`). Row `i` of the array is `doc_id = i` of `bm25_doc`. If `bm25_doc` is rebuilt, rebuild the embeddings too. `load_dense()` detects this and falls back to BM25 only with a warning.

There is deliberately **no** `citation_name_alias` table (see section 7).

To turn a citation string into an authority:

```python
from registry.citations import extract_citations
from registry.resolve_citations import Resolver

R = Resolver()
for c in extract_citations("... (2014) 3 SCC 183 ..."):
    res = R.resolve(c.key)               # e.g. key "SCC|2014|3|183"
    # res.status is RESOLVED, AMBIGUOUS or UNKNOWN
    # res.candidates[0]["authority_id"] is the case when RESOLVED
```

## 6. Numbers and how good it is

| Item | Value |
|---|---|
| Authorities in the registry | 38,394 |
| Full-text slice (Tier 2) | 1,842 judgments decided in 2018 and 2019 |
| Authorities with a known bench size | 2,704 (the 2018 to 2019 slice and 80 older, heavily cited authorities from 2002 to 2017) |
| Indexed paragraphs | 54,342 (paragraphs under 4 words after stop-word removal are skipped) |
| Distinct index terms | 78,164 |
| Embeddings | 54,342 paragraphs x 384 numbers, 83 MB |
| Citation keys resolved to a registry row | 4,273 (4,212 to exactly one candidate, 61 to several) |
| Citation graph | 7,633 links, 4,429 distinct cited authorities, 164 links into the 2018 to 2019 slice |
| Treatment candidates | 127 rows |

**Bench sizes.** For the 2018 to 2019 slice, 138 bench sizes were checked by hand against the PDF headers and all were correct (20 five-judge benches in the slice). The 80 older benches were only sanity-checked by code (a bench of 1 judge, or a title such as CJI left inside a name, is rejected); they were **not** hand-verified.

**Citation resolution.** About 31% of citations found in the Tier 2 judgments (4,177 of 13,513) match no registry authority, and 168 are ambiguous. They create no graph link.

**Search quality.** Test: take a paragraph that cites a Tier 2 case, remove the citation text, search with it, and see whether the cited case comes back (as-of year of the citing judgment, the citing judgment removed). 163 test cases:

| | MRR | recall@5 | recall@10 | recall@20 |
|---|---|---|---|---|
| BM25 only | 0.548 | 0.693 | 0.773 | 0.847 |
| BM25 + embeddings | 0.528 | 0.693 | 0.755 | 0.816 |

This is a "silver" test built from citations, not human-judged relevance. On it, the embeddings did **not** beat BM25 alone, and the difference is small enough to be noise at 163 cases. Both modes are available. Use `dense=None` for BM25 only.

## 7. What is NOT done

- **Treatment precision is unmeasured.** No human labels exist. Statuses are all `unknown`. `evaluation/treatment_eval.py` and `evaluation/label_cli.py` are ready if someone wants to label rows later.
- **Treatments are sparse.** Only 127 candidates came out of 1,842 judgments. Most treatment sentences name the case without a citation, and the extractor skips those on purpose (low recall, higher precision).
- **Bench sizes are missing for many cited authorities**, including some very important cases (for example Maneka Gandhi, Rustom Cooper, Vishaka at the time of writing). Pruning must handle `bench_size_known = False`.
- **Older cases have no searchable text.** Only 2018 and 2019 judgments do. 2024 judgments were downloaded and parsed but are not indexed.
- **Duplicate registry rows.** Some cases appear twice (for example an `S_` row and a normal row). 61 citation keys point to several rows and are left ambiguous on purpose.
- **Name-based citation links are not applied.** `registry/resolve_by_name.py` found 639 extra links, but its matches are unverified (typos in registry titles, short sibling orders matched by mistake). **Do not run it with `--write`.**
- **No reranking.** Results are ordered by the merged BM25 and embedding score only.
- **Year-level time filter only**, not day-level.

## 8. Rebuilding everything

Run from the repository root. Each script has `--selftest`, which needs no database.

1. **Download and parse the judgments** (L0 and L1). Gives `data/raw/year=*/english/*.pdf` and `data/parsed/year=*/*.json`. 
   **TODO (Member B): add the exact download and parse commands here.**
2. **Registry and bench sizes** (L2): build the registry, then
   `python registry/apply_bench.py --years 2018 2019 --mark-tier2`
3. **Headnote cache:** `data/interim/headnotes.json` (`{authority_id: headnote text}`). It is needed by the next step.
   **TODO (Member B): add the command that builds it.**
4. **Citation aliases:** `python registry/build_aliases.py`
   (drops the old `citation_alias` table first; back up `data/registry.duckdb` before re-running)
5. **Treatment candidates:** `python registry/extract_treatments.py`
6. **Citation graph:** `python registry/build_citation_graph.py`
7. **Keyword index:** `python indexing/build_bm25.py`
8. **Embeddings:** `pip install sentence-transformers`, then `python indexing/build_embeddings.py`
   (about 12 minutes on a laptop CPU, downloads a 130 MB model the first time)
9. **Optional, more bench sizes:** `python registry/fill_older_benches.py` (plan only), then `--fetch` (downloads one yearly archive of about 300 MB per year) and `--write`.

Order matters: steps 5 and 6 read the aliases, so re-run them after step 4. Re-run step 8 after step 7.

Evaluation:

```bash
python evaluation/retrieval_eval.py              # BM25 vs hybrid, silver metric, no labels needed
python evaluation/treatment_eval.py --export     # writes data/eval/treatment_labels.csv for hand labelling
python evaluation/label_cli.py                   # label rows one at a time in the terminal
python evaluation/treatment_eval.py --score      # precision by tier and treatment, after labelling
```

Self-tests (all should pass):

```bash
python registry/extract_treatments.py --selftest        # 44 checks
python registry/resolve_by_name.py --selftest
python registry/build_citation_graph.py --selftest
python registry/fill_older_benches.py --selftest
python indexing/build_bm25.py --selftest
python indexing/build_embeddings.py --selftest
python retrieval/retrieve.py --selftest                 # 18 checks
python evaluation/retrieval_eval.py --selftest
python evaluation/treatment_eval.py --selftest
python evaluation/label_cli.py --selftest
```

## 9. Files in this part

```
registry/
  citations.py              find citations in text (extract_citations)
  resolve_citations.py      Resolver: citation key -> authority
  build_aliases.py          citation_alias table from headnote parallel citations (with guards against wrong headnote pairs)
  extract_treatments.py     treatment_candidate and treatment_summary tables
  build_citation_graph.py   citation_edge table
  bench_parser.py           reads the bench (judges) from the first page of a PDF
  apply_bench.py            writes parsed benches into the registry
  bench_sampler.py          hand-check bench sizes against PDF headers
  fill_older_benches.py     bench sizes for older, heavily cited authorities
  resolve_by_name.py        name-based citation links (experimental, do not --write)
indexing/
  build_bm25.py             keyword index (bm25_* tables) and search()
  build_embeddings.py       paragraph embeddings and dense_search()
retrieval/
  retrieve.py               retrieve(): the function everyone else calls
evaluation/
  retrieval_eval.py         search test without human labels
  treatment_eval.py         treatment precision from hand labels
  label_cli.py              terminal tool to label treatment rows
```

## Who to ask

Member B owns everything in this file. If `retrieve()` returns something that looks wrong, send the query, the `as_of_year`, and the output.