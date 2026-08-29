from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm import tqdm

from .config import domain_dir


def prepare_data(
    config: dict[str, Any],
    domains: list[str],
    *,
    force: bool = False,
) -> None:
    required = (
        "metadata.json",
        "corpus.jsonl",
        "corpus_offsets.npy",
        "doc_ids.jsonl",
        "queries.tsv",
        "qrels.tsv",
        "excluded_ids.tsv",
    )
    pending = [
        domain
        for domain in domains
        if force or not all((domain_dir(config, domain) / name).exists() for name in required)
    ]
    if not pending:
        print("[data] All selected domains are already formatted.")
        return

    from datasets import load_dataset

    dataset_name = config["data"]["huggingface_dataset"]
    revision = config["data"].get("revision", "main")
    print(f"[data] Loading {dataset_name}@{revision} from Hugging Face ...")
    examples = load_dataset(dataset_name, "examples", revision=revision)
    documents = load_dataset(dataset_name, "documents", revision=revision)

    for domain in pending:
        if domain not in examples or domain not in documents:
            raise KeyError(f"Domain {domain!r} is missing from {dataset_name}")
        _format_domain(
            domain_dir(config, domain),
            examples[domain],
            documents[domain],
        )


def _format_domain(root: Path, examples: Iterable[Any], documents: Any) -> None:
    root.mkdir(parents=True, exist_ok=True)
    corpus_path = root / "corpus.jsonl"
    ids_path = root / "doc_ids.jsonl"
    offsets: list[int] = []

    print(f"[data] Formatting {root.name}: {len(documents):,} documents")
    with corpus_path.open("wb") as corpus_handle, ids_path.open("w", encoding="utf-8") as ids_handle:
        for document in tqdm(documents, desc=f"{root.name}: corpus", unit="doc"):
            doc_id = str(document["id"])
            record = {
                "id": doc_id,
                "text": str(document.get("content", "")),
            }
            offsets.append(corpus_handle.tell())
            line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
            corpus_handle.write(line)
            ids_handle.write(json.dumps(doc_id, ensure_ascii=False) + "\n")
    np.save(root / "corpus_offsets.npy", np.asarray(offsets, dtype=np.int64))

    queries_path = root / "queries.tsv"
    qrels_path = root / "qrels.tsv"
    excluded_path = root / "excluded_ids.tsv"
    query_count = 0
    qrel_count = 0
    excluded_count = 0
    with (
        queries_path.open("w", newline="", encoding="utf-8") as query_handle,
        qrels_path.open("w", newline="", encoding="utf-8") as qrel_handle,
        excluded_path.open("w", newline="", encoding="utf-8") as excluded_handle,
    ):
        query_writer = csv.writer(query_handle, delimiter="\t", lineterminator="\n")
        qrel_writer = csv.writer(qrel_handle, delimiter="\t", lineterminator="\n")
        excluded_writer = csv.writer(excluded_handle, delimiter="\t", lineterminator="\n")
        query_writer.writerow(["qid", "query"])
        for example in tqdm(examples, desc=f"{root.name}: queries", unit="query"):
            qid = str(example["id"])
            query = str(example.get("query", "")).replace("\t", " ").replace("\r", " ").replace("\n", " ")
            query_writer.writerow([qid, query])
            query_count += 1
            for doc_id in example.get("gold_ids", []):
                qrel_writer.writerow([qid, "Q0", str(doc_id), 1])
                qrel_count += 1
            for doc_id in example.get("excluded_ids", []):
                if doc_id and str(doc_id) != "N/A":
                    excluded_writer.writerow([qid, "Q0", str(doc_id), 1])
                    excluded_count += 1

    metadata = {
        "domain": root.name,
        "documents": len(documents),
        "queries": query_count,
        "qrels": qrel_count,
        "excluded_ids": excluded_count,
    }
    (root / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_queries(path: Path) -> list[tuple[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        rows = list(reader)
    if rows and rows[0][:2] == ["qid", "query"]:
        rows = rows[1:]
    return [(str(row[0]), row[1]) for row in rows if len(row) >= 2]


def load_doc_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [str(json.loads(line)) for line in handle if line.strip()]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                qrels[parts[0]][parts[2]] = int(parts[3])
    return dict(qrels)


def load_excluded(path: Path) -> dict[str, set[str]]:
    excluded: dict[str, set[str]] = defaultdict(set)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                excluded[parts[0]].add(parts[2])
    return dict(excluded)


class Corpus:
    """Random-access view over a formatted JSONL corpus."""

    def __init__(self, root: Path):
        self.ids = load_doc_ids(root / "doc_ids.jsonl")
        self.offsets = np.load(root / "corpus_offsets.npy", mmap_mode="r")
        if len(self.ids) != len(self.offsets):
            raise ValueError(f"Corpus ID/offset mismatch in {root}")
        self._handle = (root / "corpus.jsonl").open("rb")

    def __len__(self) -> int:
        return len(self.ids)

    def text(self, index: int) -> str:
        self._handle.seek(int(self.offsets[index]))
        line = self._handle.readline()
        if not line:
            raise IndexError(f"Missing corpus row {index}")
        return str(json.loads(line.decode("utf-8"))["text"])

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "Corpus":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
