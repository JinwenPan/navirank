from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np


class CorpusView(Protocol):
    ids: list[str]

    def __len__(self) -> int: ...

    def text(self, index: int) -> str: ...


class PointwiseView(Protocol):
    def score_many(self, query: str, documents: Sequence[str]) -> list[float]: ...


class ListwiseView(Protocol):
    def rerank(self, query: str, documents: Sequence[tuple[int, str]]) -> list[int]: ...


@dataclass(frozen=True)
class NavigationResult:
    ranking: list[int]
    pointwise_ranking: list[int]
    evaluated_documents: int
    expanded_anchors: int


class NaviRank:
    def __init__(
        self,
        corpus: CorpusView,
        neighbors: np.ndarray,
        pointwise: PointwiseView,
        listwise: ListwiseView,
        config: Mapping[str, Any],
    ):
        self.corpus = corpus
        self.neighbors = neighbors
        self.pointwise = pointwise
        self.listwise = listwise
        self.seed_k = int(config["seed_k"])
        self.budget = int(config["budget"])
        self.expand_top_m = int(config["expand_top_m"])
        self.final_listwise_k = int(config["final_listwise_k"])
        self.output_k = int(config["output_k"])
        if not 0 < self.seed_k <= self.budget:
            raise ValueError("NaviRank requires 0 < seed_k <= budget")
        if self.expand_top_m <= 0:
            raise ValueError("expand_top_m must be positive")

    def rank(
        self,
        query: str,
        dense_seed_indices: Sequence[int],
        dense_backfill_indices: Sequence[int],
        excluded_doc_ids: set[str] | None = None,
    ) -> NavigationResult:
        scores: dict[int, float] = {}
        discovery_order: dict[int, int] = {}
        expanded: set[int] = set()

        def valid_unique(values: Sequence[int]) -> list[int]:
            output: list[int] = []
            seen: set[int] = set()
            for raw_value in values:
                value = int(raw_value)
                if 0 <= value < len(self.corpus) and value not in seen:
                    output.append(value)
                    seen.add(value)
            return output

        def score_new(values: Sequence[int]) -> None:
            remaining = self.budget - len(scores)
            if remaining <= 0:
                return
            new_indices = [value for value in valid_unique(values) if value not in scores][:remaining]
            if not new_indices:
                return
            documents = [self.corpus.text(index) for index in new_indices]
            new_scores = self.pointwise.score_many(query, documents)
            if len(new_scores) != len(new_indices):
                raise ValueError("Pointwise scorer returned the wrong number of scores")
            for index, score in zip(new_indices, new_scores):
                scores[index] = float(score)
                discovery_order[index] = len(discovery_order)

        def ranked_indices() -> list[int]:
            return sorted(
                scores,
                key=lambda index: (-scores[index], discovery_order[index], self.corpus.ids[index]),
            )

        seeds = valid_unique(dense_seed_indices)[: self.seed_k]
        score_new(seeds)
        while len(scores) < self.budget:
            candidates = [index for index in ranked_indices() if index not in expanded]
            anchors = candidates[: self.expand_top_m]
            if not anchors:
                break
            for anchor in anchors:
                if len(scores) >= self.budget:
                    break
                expanded.add(anchor)
                score_new(self.neighbors[anchor])

        pointwise_ranking = ranked_indices()
        queue = list(pointwise_ranking)
        queued = set(queue)
        for index in valid_unique(dense_backfill_indices):
            if index not in queued:
                queue.append(index)
                queued.add(index)

        cutoff = min(self.final_listwise_k, len(queue))
        if cutoff >= 2:
            listwise_input = [(index, self.corpus.text(index)) for index in queue[:cutoff]]
            reranked_prefix = self.listwise.rerank(query, listwise_input)
            queue = reranked_prefix + queue[cutoff:]

        excluded = excluded_doc_ids or set()
        final: list[int] = []
        seen_final: set[int] = set()
        for index in queue:
            if index in seen_final or self.corpus.ids[index] in excluded:
                continue
            final.append(index)
            seen_final.add(index)
            if len(final) == self.output_k:
                break

        return NavigationResult(
            ranking=final,
            pointwise_ranking=pointwise_ranking,
            evaluated_documents=len(scores),
            expanded_anchors=len(expanded),
        )
