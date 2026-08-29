from __future__ import annotations

import math

import numpy as np
import pytest

from navirank.llm import ListwiseReranker, parse_permutation, yes_probability
from navirank.indexing import _embed_batches
from navirank.method import NaviRank
from navirank.metrics import evaluate


def test_yes_probability_renormalizes_yes_and_no_mass() -> None:
    score = yes_probability(
        [
            {"token": " Yes", "logprob": math.log(0.6)},
            {"token": '"yes', "logprob": math.log(0.1)},
            {"token": " No", "logprob": math.log(0.2)},
            {"token": "Maybe", "logprob": math.log(0.1)},
        ]
    )
    assert score is not None
    assert score == pytest.approx(0.7 / 0.9)


def test_parse_permutation_deduplicates_and_appends_missing_ids() -> None:
    assert parse_permutation("[3] > [3] > [1] > [99]", 4) == [2, 0, 1, 3]


class _IdentityClient:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, *, max_tokens, logprobs=False, top_logprobs=None):
        del messages, max_tokens, logprobs, top_logprobs
        self.calls += 1
        return {"choices": [{"message": {"content": "[1] > [2] > [3] > [4] > [5] > [6] > [7] > [8] > [9] > [10]"}}]}


def test_top20_listwise_uses_four_sliding_windows() -> None:
    client = _IdentityClient()
    reranker = ListwiseReranker(
        client,
        {"listwise_window_size": 10, "listwise_step": 5, "listwise_max_tokens": 100},
    )
    documents = [(index, f"document {index}") for index in range(20)]
    assert reranker.rerank("query", documents) == list(range(20))
    assert client.calls == 4


class _Corpus:
    def __init__(self) -> None:
        self.ids = [f"d{index}" for index in range(6)]

    def __len__(self) -> int:
        return len(self.ids)

    def text(self, index: int) -> str:
        return self.ids[index]


class _Scorer:
    scores = {"d0": 0.2, "d1": 0.9, "d2": 0.1, "d3": 0.3, "d4": 0.8, "d5": 0.7}

    def score_many(self, query, documents):
        del query
        return [self.scores[document] for document in documents]


class _ReverseReranker:
    def rerank(self, query, documents):
        del query
        return [index for index, _text in reversed(documents)]


def test_navigation_expands_highest_scored_anchor_and_backfills() -> None:
    neighbors = np.asarray(
        [
            [2, 3],
            [4, 5],
            [0, 1],
            [0, 1],
            [0, 1],
            [0, 1],
        ],
        dtype=np.int32,
    )
    method = NaviRank(
        _Corpus(),
        neighbors,
        _Scorer(),
        _ReverseReranker(),
        {
            "seed_k": 2,
            "budget": 4,
            "expand_top_m": 1,
            "final_listwise_k": 2,
            "output_k": 4,
        },
    )
    result = method.rank("query", [0, 1], [0, 1, 2, 3, 4, 5], {"d4"})
    assert result.pointwise_ranking == [1, 4, 5, 0]
    assert result.ranking == [1, 5, 0, 2]
    assert result.evaluated_documents == 4
    assert result.expanded_anchors == 1


def test_metrics_apply_exclusions() -> None:
    metrics = evaluate(
        {"q": ["excluded", "relevant", "other"]},
        {"q": {"excluded": 1, "relevant": 1}},
        {"q": {"excluded"}},
    )
    assert metrics["ndcg@10"] == 1.0
    assert metrics["recall@100"] == 1.0


class _EmbeddingModel:
    def encode(self, texts, **_kwargs):
        return {"dense_vecs": np.asarray([[float(text), 1.0] for text in texts], dtype=np.float32)}


def test_embedding_artifact_respects_configured_dtype(tmp_path) -> None:
    output = tmp_path / "embeddings.npy"
    _embed_batches(
        _EmbeddingModel(),
        [["1", "2"], ["3"]],
        count=3,
        output_path=output,
        batch_size=2,
        max_length=8,
        output_dtype="float16",
        description="test",
    )
    embeddings = np.load(output)
    assert embeddings.dtype == np.float16
    np.testing.assert_array_equal(embeddings, [[1, 1], [2, 1], [3, 1]])
