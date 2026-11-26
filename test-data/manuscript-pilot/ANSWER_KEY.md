# Synthetic manuscript pilot: answer key

Upload the three PDFs in the order A, B, C. The letters identify the intended
review challenge; they are not in the PDFs. All three are seven-page synthetic
documents. Their study data and results are invented, and each PDF repeats
that warning. They must not be cited as real research.

Use both integrations when testing: **Search live literature** is on by
default to check OpenAlex/Crossref retrieval, and enable **Use Gemini for deeper
review** to check page-grounded critique. These uploads are synthetic and safe
for a live LLM check. The two DOIs in each bibliography refer to genuine graph
learning papers, so the bibliography lookup should return those records when
the upstream service is reachable.

## Expected review differences

| Case | Intended quality | Strong signals the reviewer should find |
|---|---|---|
| A | Strong protocol, synthetic results | Explicit prediction-time cutoff; disjoint temporal cohorts; frozen test set; field/year outcome definition; complete confusion matrices; no unsupported significance claim; limitations clearly distinguish simulation from real evidence. |
| B | Mixed / needs major methods detail | Random rather than temporal split; unspecified citation snapshot and feature cutoff; possible target leakage; no confidence interval or paired test; no deduplication, seed, external validation, or field-level supports. The table arithmetic itself is consistent. |
| C | Weak design, correct arithmetic | Current citation features overlap the outcome window; test cases were reused to tune the threshold; convenience sample of 60; only 18 test cases; unclear tiers; no uncertainty; broad decision claims. The table arithmetic itself is consistent. |

These are challenge labels for checking review behavior, not gold-truth
judgments about a real paper. A useful report should quote the relevant pages,
separate documented facts from questions, avoid predicting acceptance, and
avoid claiming statistical significance without a reported test.

## Arithmetic checks

### Case A (n = 300)

Actual supports are lower 150, middle 105, top 45. The title-only diagonal is
129 + 70 + 27 = 226, so accuracy is 226/300 = 75.3%. GraphSAGE's diagonal is
132 + 77 + 33 = 242, so accuracy is 242/300 = 80.7%. The majority baseline is
150/300 = 50.0%. The reported difference is descriptive and has no paired
significance test.

### Case B (n = 180)

Actual supports are lower 90, middle 63, top 27. The title-only diagonal is
71 + 41 + 19 = 131, so accuracy is 131/180 = 72.8%. The graph diagonal is
75 + 45 + 21 = 141, so accuracy is 141/180 = 78.3%. The majority baseline is
90/180 = 50.0%.

### Case C (n = 18)

Actual supports are lower 10, middle 5, top 3. The title-only diagonal is
7 + 2 + 2 = 11, so accuracy is 11/18 = 61.1%. The graph diagonal is
8 + 2 + 2 = 12, so accuracy is 12/18 = 66.7%. The majority baseline is
10/18 = 55.6%.

## Important interpretation

The application forecasts citation tiers; it does not grade scientific
quality. All three PDFs intentionally share a title and references, so the
draft citation forecast may be identical even when their methods differ. That
is expected: manuscript critique and citation-impact forecasting are separate
jobs and must be evaluated separately.
