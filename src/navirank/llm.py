from __future__ import annotations

import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

import requests


class ChatClient:
    """Small OpenAI-compatible client for a local vLLM server."""

    def __init__(self, config: Mapping[str, Any]):
        self.model = str(config["model"])
        self.url = str(config["base_url"]).rstrip("/") + "/chat/completions"
        self.api_key = str(config.get("api_key", "EMPTY"))
        self.timeout = float(config.get("timeout_seconds", 600))
        self.retries = int(config.get("retries", 3))
        self.concurrency = int(config.get("concurrency", 1))
        self._local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update({"Authorization": f"Bearer {self.api_key}"})
            self._local.session = session
        return session

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        logprobs: bool = False,
        top_logprobs: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs or 20

        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self._session().post(self.url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as error:
                last_error = error
                if attempt + 1 < self.retries:
                    time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"vLLM request failed after {self.retries} attempts: {last_error}")


def yes_probability(top_logprobs: Sequence[Mapping[str, Any]]) -> float | None:
    yes_mass = 0.0
    no_mass = 0.0
    for item in top_logprobs:
        token = str(item.get("token", "")).strip().strip('.,!"\'“”‘’').lower()
        probability = math.exp(float(item.get("logprob", float("-inf"))))
        if token == "yes":
            yes_mass += probability
        elif token == "no":
            no_mass += probability
    total = yes_mass + no_mass
    return yes_mass / total if total > 0 else None


class PointwiseScorer:
    def __init__(
        self,
        client: ChatClient,
        prompt_template: str,
        *,
        max_document_characters: int,
    ):
        self.client = client
        self.prompt_template = prompt_template
        self.max_document_characters = max_document_characters

    def score_many(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        prompts = [
            self.prompt_template.format(
                query=query,
                document=document[: self.max_document_characters],
            )
            for document in documents
        ]
        workers = min(self.client.concurrency, len(prompts))
        if workers <= 1:
            return [self._score_prompt(prompt) for prompt in prompts]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(self._score_prompt, prompts))

    def _score_prompt(self, prompt: str) -> float:
        response = self.client.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=1,
            logprobs=True,
            top_logprobs=20,
        )
        choice = (response.get("choices") or [{}])[0]
        content_logprobs = ((choice.get("logprobs") or {}).get("content") or [])
        for position in content_logprobs:
            score = yes_probability(position.get("top_logprobs", []))
            if score is not None:
                return score

        text = str((choice.get("message") or {}).get("content") or "").strip().lower()
        if text.startswith("yes"):
            return 1.0
        if text.startswith("no"):
            return 0.0
        raise ValueError("The pointwise response contained neither Yes/No logprobs nor a Yes/No answer")


class ListwiseReranker:
    def __init__(self, client: ChatClient, config: Mapping[str, Any]):
        self.client = client
        self.window_size = int(config["listwise_window_size"])
        self.step = int(config["listwise_step"])
        self.max_tokens = int(config["listwise_max_tokens"])

    def rerank(self, query: str, documents: Sequence[tuple[int, str]]) -> list[int]:
        ordered = list(documents)
        end = len(ordered)
        start = max(0, end - self.window_size)
        while end > 0:
            start = max(0, start)
            if end - start >= 2:
                ordered[start:end] = self._rerank_window(query, ordered[start:end])
            end -= self.step
            start -= self.step
        return [doc_index for doc_index, _text in ordered]

    def _rerank_window(self, query: str, documents: Sequence[tuple[int, str]]) -> list[tuple[int, str]]:
        messages = _listwise_messages(query, [text for _index, text in documents])
        response = self.client.chat(messages, max_tokens=self.max_tokens)
        choice = (response.get("choices") or [{}])[0]
        text = str((choice.get("message") or {}).get("content") or "")
        permutation = parse_permutation(text, len(documents))
        return [documents[index] for index in permutation]


def parse_permutation(response: str, size: int) -> list[int]:
    parsed: list[int] = []
    seen: set[int] = set()
    for value in re.findall(r"\d+", response):
        index = int(value) - 1
        if 0 <= index < size and index not in seen:
            parsed.append(index)
            seen.add(index)
    parsed.extend(index for index in range(size) if index not in seen)
    return parsed


def _listwise_messages(query: str, documents: Sequence[str]) -> list[dict[str, str]]:
    count = len(documents)
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert reranker for reasoning-intensive retrieval tasks. "
                "These queries often require multi-step reasoning, theorem/application matching, "
                "scientific or technical understanding, and careful distinction between superficially "
                "similar passages and passages that can actually help solve the problem."
            ),
        },
        {
            "role": "user",
            "content": (
                f"I will provide {count} candidate passages, each marked with an identifier like [1].\n\n"
                f"Query:\n{query}\n\n"
                "Rank the passages by how useful they are for answering or solving the query. "
                "Prefer passages that contain directly applicable facts, definitions, equations, "
                "algorithms, proofs, examples, or domain constraints. Penalize passages that only "
                "share keywords, are too generic, discuss a different setting, or cannot support the "
                "reasoning needed for the query.\n\n"
                "Read all passages before deciding. Do not explain yet; I will provide the passages next."
            ),
        },
        {"role": "assistant", "content": "Understood. Please provide the passages."},
    ]
    for rank, document in enumerate(documents, start=1):
        normalized = " ".join(document.strip().split())
        messages.append({"role": "user", "content": f"[{rank}] {normalized}"})
        messages.append({"role": "assistant", "content": f"Received passage [{rank}]."})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Query:\n{query}\n\n"
                f"Now rank the {count} passages above by their usefulness for answering this reasoning-heavy query.\n"
                "A passage should be ranked higher if it would help derive, justify, compute, or verify the answer, "
                "even if it does not contain the final answer verbatim. A passage should be ranked lower if it is "
                "only topically related or lacks the specific information needed for the reasoning chain.\n\n"
                "Return only the identifiers in descending relevance order. Use this exact format:\n"
                "[1] > [2] > [3]\n\n"
                "Do not include explanations, labels, scores, or any extra text."
            ),
        }
    )
    return messages
