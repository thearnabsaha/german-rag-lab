# Phase 3 – hard set v3 (67 q, sha256 ae7e5b3e…)


## Judge accuracy (abstention-aware; unanswerable correct = abstained)

| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | – | – | – | – | – |
| multihop3 | – | – | – | – | – |
| comparison | – | – | – | – | – |
| aggregation | – | – | – | – | – |
| negation | – | – | – | – | – |
| paraphrase | – | – | – | – | – |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | – | – | – | – | – |
| ALL | – | – | – | – | – |

## R@5 all-gold (every hop retrieved)

| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 0.33 [0.00–1.00] n=3 | 1.00 [1.00–1.00] n=1 | – | – | 0.00 [0.00–0.00] n=3 |
| multihop3 | – | – | – | – | – |
| comparison | – | – | – | – | – |
| aggregation | – | – | – | – | – |
| negation | – | – | – | – | – |
| paraphrase | – | – | – | – | – |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | 0.33 [0.00–1.00] n=3 | 1.00 [1.00–1.00] n=1 | – | – | 0.00 [0.00–0.00] n=3 |
| ALL | 0.33 [0.00–1.00] n=3 | 1.00 [1.00–1.00] n=1 | – | – | 0.00 [0.00–0.00] n=3 |

## R@5 any-gold

| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 1.00 [1.00–1.00] n=3 | 1.00 [1.00–1.00] n=1 | – | – | 1.00 [1.00–1.00] n=3 |
| multihop3 | – | – | – | – | – |
| comparison | – | – | – | – | – |
| aggregation | – | – | – | – | – |
| negation | – | – | – | – | – |
| paraphrase | – | – | – | – | – |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | 1.00 [1.00–1.00] n=3 | 1.00 [1.00–1.00] n=1 | – | – | 1.00 [1.00–1.00] n=3 |
| ALL | 1.00 [1.00–1.00] n=3 | 1.00 [1.00–1.00] n=1 | – | – | 1.00 [1.00–1.00] n=3 |

## Faithfulness

| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | – | – | – | – | – |
| multihop3 | – | – | – | – | – |
| comparison | – | – | – | – | – |
| aggregation | – | – | – | – | – |
| negation | – | – | – | – | – |
| paraphrase | – | – | – | – | – |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | – | – | – | – | – |
| ALL | – | – | – | – | – |

## Abstention rate (string match)

| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 0.67 [0.00–1.00] n=3 | 0.00 [0.00–0.00] n=1 | – | – | 1.00 [1.00–1.00] n=3 |
| multihop3 | – | – | – | – | – |
| comparison | – | – | – | – | – |
| aggregation | – | – | – | – | – |
| negation | – | – | – | – | – |
| paraphrase | – | – | – | – | – |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | 0.67 [0.00–1.00] n=3 | 0.00 [0.00–0.00] n=1 | – | – | 1.00 [1.00–1.00] n=3 |
| ALL | 0.67 [0.00–1.00] n=3 | 0.00 [0.00–0.00] n=1 | – | – | 1.00 [1.00–1.00] n=3 |

## Triggers / coverage

| pipeline | generated | judged | rewrites | CRAG fallback (no relevant) | 'weiß nicht' answers | GraphRAG global route |
|---|---|---|---|---|---|---|
| naive | 3 | 0 | 0 | 0 | 2 | 0 |
| contextual | 1 | 0 | 0 | 0 | 0 | 0 |
| crag | 0 | 0 | 0 | 0 | 0 | 0 |
| crag2 | 0 | 0 | 0 | 0 | 0 | 0 |
| graphrag | 3 | 0 | 0 | 0 | 3 | 0 |

## Paired comparison vs naive on questions judged for all 5 pipelines (N=0)

| pipeline | acc | diff vs naive [95% CI] |
|---|---|---|
