CDP-AMAT, status from B (nothing here needs your reply except the 3 decisions at the end)

Slice: Tier 2 = judgments decided in 2018 and 2019, 1,842 of the 38,394 unique judgments in the
registry (the dataset lists 43,578 rows; 5,181 are exact duplicates). Details in SUBSET.md.

Registry contract v1 is in shared/schemas.py. authority_id is an opaque string, do not parse it
(ids include a few shapes such as S_1992_2_454_1007). decision_date can be None for stubs. status
defaults to "unknown" (not "active"), because treatment labels are not extracted yet.
Synthetic fixtures for the pruning tests are in mock/stub_registry.json (all ids start STUB-).

Bench size is NOT in the dataset metadata (it holds one judge name, e.g. Kesavananda lists only the CJ).
I parse it from page 1 of the PDF, so it is known only inside the slice and unknown (bench_size_known
= False) for every other judgment. Inside the slice: 138 benches checked by hand against the PDF
headers, all 138 correct (all 20 five-judge benches included). The slice has 20 benches of 5 judges
and none of 7 or more, so rule 8 can fire on real data but test larger benches with the stub.

Decisions I need from you and Prof. Mehta:
1. What do rules 7, 8, 10 and 11 do when a bench is unknown (fire, skip, or flag)?
2. A case decided ON the as-of date: FUTURE_LAW? (brief says "before this date", so I assume yes)
3. Court rank values (supreme court 3, high court 2, tribunal 1: my proposal, in schemas.py).
Please also send me the 11-rule list; the stub's expected outcomes only cover rules 1, 2, 6, 7, 8, 10.

Citation resolution (rule 1, UNRESOLVED_CITATION) has a problem I am still measuring; I will send
numbers in a few days.