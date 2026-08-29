from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def dcg(relevances: Sequence[int], k: int) -> float:
    return sum((2**relevance - 1) / math.log2(rank + 2) for rank, relevance in enumerate(relevances[:k]))


def ndcg_at_10(ranking: Sequence[str], qrels: Mapping[str, int]) -> float:
    observed = [qrels.get(doc_id, 0) for doc_id in ranking[:10]]
    ideal = sorted(qrels.values(), reverse=True)[:10]
    denominator = dcg(ideal, 10)
    return dcg(observed, 10) / denominator if denominator > 0 else 0.0


def recall_at_100(ranking: Sequence[str], qrels: Mapping[str, int]) -> float:
    relevant = {doc_id for doc_id, relevance in qrels.items() if relevance > 0}
    if not relevant:
        return 0.0
    return len(set(ranking[:100]) & relevant) / len(relevant)


def evaluate(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    excluded: Mapping[str, set[str]],
) -> dict[str, float | int]:
    ndcg_values: list[float] = []
    recall_values: list[float] = []
    for qid, ranking in rankings.items():
        if qid not in qrels:
            continue
        excluded_for_query = excluded.get(qid, set())
        filtered_ranking = [doc_id for doc_id in ranking if doc_id not in excluded_for_query]
        filtered_qrels = {
            doc_id: relevance
            for doc_id, relevance in qrels[qid].items()
            if doc_id not in excluded_for_query
        }
        ndcg_values.append(ndcg_at_10(filtered_ranking, filtered_qrels))
        recall_values.append(recall_at_100(filtered_ranking, filtered_qrels))
    count = len(ndcg_values)
    return {
        "ndcg@10": sum(ndcg_values) / count if count else 0.0,
        "recall@100": sum(recall_values) / count if count else 0.0,
        "queries": count,
    }
