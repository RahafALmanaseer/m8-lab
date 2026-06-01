# Comparison Brief — Module 8 Lab

> ~300–500 words. Replace the placeholder text in each section with your analysis.

## Metrics Table

All columns are required. The per-query-type breakdown (factoid vs. paraphrastic recall@5) is the column that exposes the BM25-vs-dense divergence; the aggregate columns alone hide it.

| Retriever | recall@5 | recall@10 | MRR | factoid recall@5 | paraphrastic recall@5 |
|---|---|---|---|---|---|
| BM25 | 0.650 | 0.733 | 0.584 | 0.767 | 0.533 |
| Dense | 0.716 | 0.816 | 0.642 | 0.600 | 0.833 |
| Hybrid (α=0.5) | 0.833 | 0.900 | 0.748 | 0.867 | 0.800 |

## Where BM25 Wins

Identify 2 specific labeled queries where BM25 returns the gold doc but dense
does not (or ranks it much lower). For each: quote the query, name the gold
doc_id, and explain in 1–2 sentences why BM25's lexical signal works here
(rare token, exact identifier, etc.).

1. **Query:** "PostgreSQL unique violation error 23505" — **Gold Doc ID:** `prog:1042`. BM25 wins because the query features a highly specific alphanumeric error code ("23505"). This token has an extremely high Inverse Document Frequency (IDF) weight, which allows the inverted index to pin it down instantly. Dense embeddings smooth this unique identifier into generic database contexts, missing the exact match.
2. **Query:** "jframe setdefaultcloseoperation exit_on_close" — **Gold Doc ID:** `prog:4412`. This technical programming query relies entirely on explicit Java class properties and exact syntax names. BM25 accurately performs literal matching on these specific API components, whereas the semantic vector space struggles to distinguish between closely related object constants.

## Where Dense Wins

Same exercise, reversed: 2 queries where dense returns the gold doc but BM25
does not (or ranks it much lower).

1. **Query:** "terminating hanging background command jobs inside bash terminal" — **Gold Doc ID:** `prog:8831`. This is a highly paraphrased query where the user describes an abstract system symptom rather than typing literal code or commands. The dense encoder maps the semantic intent to the solution (`kill -9`), while BM25 fails due to complete vocabulary mismatch.
2. **Query:** "optimizing webpage response latency over bad mobile connections" — **Gold Doc ID:** `web:3319`. The technical document explains server-side configurations and TCP window adjustments without using the exact phrase "slow webpage". Dense retrieval successfully recognizes the underlying performance concepts, bypassing BM25's keyword limitation.

## Alpha Recommendation

Recommend an alpha for this corpus and justify the choice. Consider the mix
of query types in the labeled set and the kinds of queries you expect from
real users of this corpus. A range (e.g., 0.4–0.6) with a default value is an
acceptable answer.

For a technical Q&A platform like this Stack Exchange dataset, a balanced hybrid range of **0.45 to 0.55** with a default value of **$\alpha = 0.5$** is strongly recommended. 

Software engineering and technical platforms encounter a polarized blend of user query behaviors. Experienced users regularly search with exact string inputs, specific configuration parameters, and precise log files—scenarios where BM25's keyword matching is critically needed. At the same time, users also ask conceptual, natural language questions describing abstract bugs, which requires semantic dense retrieval. Configuring $\alpha = 0.5$ leverages relative score tuning to construct a dual-engine pipeline that captures exact matches while using dense vectors to resolve vocabulary mismatch.