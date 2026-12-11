# Retrieval evaluation baseline

## Setup

The sample evaluation uses one fictional document: `examples/knowledge_base/employee_handbook.md`. Four manually phrased questions are paired with `relevant_phrases` in `examples/evaluation/sample_queries.jsonl`. A result is considered relevant when the retrieved chunk contains one of the case's labelled phrases.

## Observed baseline

Run: `docintel evaluate examples/evaluation/sample_queries.jsonl --top-k 5`

| Metric | Result |
|---|---:|
| Cases | 4 |
| Hit rate | 1.0000 |
| Precision@5 | 0.2000 |
| Recall@5 | 1.0000 |
| Mean reciprocal rank | 0.8750 |

All four cases retrieved a labelled passage. One case ranked its matching passage second; the other three ranked a match first. The denominator for precision@5 is five even when fewer than five chunks exist, so precision is intentionally conservative on this small corpus.

## Interpretation and limitations

This is a deterministic smoke test for wiring the sample corpus, labels, and retrieval metrics together. It is not a representative benchmark, does not measure answer faithfulness or citation correctness, and does not establish performance on unseen documents or user queries. The labelled phrases are simple and are not an independently adjudicated relevance set.

For a meaningful evaluation, create a larger, representative set of questions and have reviewers judge relevant source passages. Track retrieval quality (for example, Recall@k and MRR), answer faithfulness, citation correctness, abstention when evidence is missing, latency, and token cost separately. Keep the evaluation corpus separate from examples used during development where feasible.
