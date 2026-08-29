from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from tqdm import tqdm

from .config import domain_dir, load_config, select_domains
from .data import Corpus, load_excluded, load_qrels, load_queries
from .llm import ChatClient, ListwiseReranker, PointwiseScorer
from .method import NaviRank
from .metrics import evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NaviRank")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--domains", type=str, default=None, help="Comma-separated subset; default: all configured domains")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N judged queries per domain")
    return parser.parse_args()


def _check_artifacts(root: Path) -> None:
    required = (
        "corpus.jsonl",
        "corpus_offsets.npy",
        "doc_ids.jsonl",
        "queries.tsv",
        "qrels.tsv",
        "excluded_ids.tsv",
        "hnsw_neighbors.npy",
        "dense_seed_indices.npy",
        "dense_backfill_indices.npy",
    )
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing prepared artifacts in {root}: {', '.join(missing)}. "
            "Run navirank-prepare first."
        )


def run_domain(
    config: dict[str, Any],
    domain: str,
    client: ChatClient,
    *,
    limit: int | None,
) -> tuple[dict[str, list[str]], dict[str, float | int]]:
    root = domain_dir(config, domain)
    _check_artifacts(root)
    queries = load_queries(root / "queries.tsv")
    qrels = load_qrels(root / "qrels.tsv")
    excluded = load_excluded(root / "excluded_ids.tsv")
    query_rows = [(row_index, qid, text) for row_index, (qid, text) in enumerate(queries) if qid in qrels]
    if limit is not None:
        query_rows = query_rows[:limit]

    seed_indices = np.load(root / "dense_seed_indices.npy", mmap_mode="r")
    backfill_indices = np.load(root / "dense_backfill_indices.npy", mmap_mode="r")
    neighbors = np.load(root / "hnsw_neighbors.npy", mmap_mode="r")
    if len(seed_indices) != len(queries) or len(backfill_indices) != len(queries):
        raise ValueError(f"Dense result/query mismatch in {root}")

    prompt_path = Path(config["llm"]["pointwise_prompt"])
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    pointwise = PointwiseScorer(
        client,
        prompt,
        max_document_characters=int(config["navirank"]["max_document_characters"]),
    )
    listwise = ListwiseReranker(client, config["llm"])
    rankings: dict[str, list[str]] = {}

    with Corpus(root) as corpus:
        method = NaviRank(corpus, neighbors, pointwise, listwise, config["navirank"])
        for row_index, qid, query in tqdm(query_rows, desc=f"NaviRank: {domain}", unit="query"):
            result = method.rank(
                query,
                seed_indices[row_index],
                backfill_indices[row_index],
                excluded.get(qid, set()),
            )
            rankings[qid] = [corpus.ids[index] for index in result.ranking]

    return rankings, evaluate(rankings, qrels, excluded)


def write_trec(path: Path, rankings: dict[str, Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for qid, documents in rankings.items():
            for rank, doc_id in enumerate(documents, start=1):
                handle.write(f"{qid}\tQ0\t{doc_id}\t{rank}\t{1.0 / rank:.8f}\tnavirank\n")


def _print_results(results: dict[str, dict[str, float | int]]) -> None:
    print("\nDomain                     NDCG@10  Recall@100")
    print("-" * 49)
    for domain, metrics in results.items():
        print(f"{domain:<26} {100 * float(metrics['ndcg@10']):>7.2f}  {100 * float(metrics['recall@100']):>10.2f}")
    if results:
        macro_ndcg = sum(float(value["ndcg@10"]) for value in results.values()) / len(results)
        macro_recall = sum(float(value["recall@100"]) for value in results.values()) / len(results)
        print("-" * 49)
        print(f"{'Macro average':<26} {100 * macro_ndcg:>7.2f}  {100 * macro_recall:>10.2f}")


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    config = load_config(args.config)
    domains = select_domains(config, args.domains)
    results_root = Path(config["data"]["results"])
    results_root.mkdir(parents=True, exist_ok=True)
    client = ChatClient(config["llm"])

    domain_metrics: dict[str, dict[str, float | int]] = {}
    for domain in domains:
        rankings, metrics = run_domain(config, domain, client, limit=args.limit)
        write_trec(results_root / f"{domain}.trec", rankings)
        domain_metrics[domain] = metrics

        summary = {
            "domains": domain_metrics,
            "macro_average": {
                "ndcg@10": sum(float(value["ndcg@10"]) for value in domain_metrics.values()) / len(domain_metrics),
                "recall@100": sum(float(value["recall@100"]) for value in domain_metrics.values()) / len(domain_metrics),
            },
        }
        (results_root / "metrics.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    _print_results(domain_metrics)
    print(f"\nRuns and metrics written to {results_root}")


if __name__ == "__main__":
    main()
