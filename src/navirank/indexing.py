from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
from tqdm import tqdm

from .config import domain_dir
from .data import load_queries


def domains_needing_embeddings(config: dict[str, Any], domains: list[str], force: bool) -> list[str]:
    if force:
        return domains
    needed = []
    for domain in domains:
        root = domain_dir(config, domain)
        required = (root / "corpus_embeddings.npy", root / "query_embeddings.npy")
        if not all(path.exists() for path in required):
            needed.append(domain)
    return needed


def load_embedding_model(config: dict[str, Any]) -> Any:
    from FlagEmbedding import BGEM3FlagModel

    settings = config["embedding"]
    print(f"[embed] Loading {settings['model']} on {settings['device']} ...")
    return BGEM3FlagModel(
        settings["model"],
        use_fp16=bool(settings["use_fp16"]),
        normalize_embeddings=True,
        device=settings["device"],
    )


def embed_domain(config: dict[str, Any], domain: str, model: Any, *, force: bool = False) -> None:
    root = domain_dir(config, domain)
    settings = config["embedding"]
    corpus_output = root / "corpus_embeddings.npy"
    query_output = root / "query_embeddings.npy"

    if force or not corpus_output.exists():
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        batches = _corpus_batches(root / "corpus.jsonl", int(settings["corpus_batch_size"]))
        _embed_batches(
            model,
            batches,
            count=int(metadata["documents"]),
            output_path=corpus_output,
            batch_size=int(settings["corpus_batch_size"]),
            max_length=int(settings["corpus_max_length"]),
            output_dtype=str(settings["output_dtype"]),
            description=f"{domain}: corpus embeddings",
        )
    else:
        print(f"[embed] {domain}: corpus embeddings already exist")

    if force or not query_output.exists():
        queries = [text for _qid, text in load_queries(root / "queries.tsv")]
        batches = _list_batches(queries, int(settings["query_batch_size"]))
        _embed_batches(
            model,
            batches,
            count=len(queries),
            output_path=query_output,
            batch_size=int(settings["query_batch_size"]),
            max_length=int(settings["query_max_length"]),
            output_dtype=str(settings["output_dtype"]),
            description=f"{domain}: query embeddings",
        )
    else:
        print(f"[embed] {domain}: query embeddings already exist")


def _corpus_batches(path: Path, batch_size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            batch.append(str(json.loads(line)["text"]))
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def _list_batches(values: list[str], batch_size: int) -> Iterator[list[str]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def _embed_batches(
    model: Any,
    batches: Iterable[list[str]],
    *,
    count: int,
    output_path: Path,
    batch_size: int,
    max_length: int,
    output_dtype: str,
    description: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.unlink(missing_ok=True)
    destination: np.memmap | None = None
    offset = 0
    progress = tqdm(total=count, desc=description, unit="text")
    for texts in batches:
        encoded = model.encode(
            texts,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )

        vectors = np.asarray(encoded["dense_vecs"], dtype=np.dtype(output_dtype))
        if destination is None:
            destination = np.lib.format.open_memmap(
                temporary_path,
                mode="w+",
                dtype=np.dtype(output_dtype),
                shape=(count, vectors.shape[1]),
            )
        destination[offset : offset + len(vectors)] = vectors
        offset += len(vectors)
        progress.update(len(vectors))
    progress.close()
    if destination is None or offset != count:
        raise ValueError(f"Embedded {offset} texts, expected {count}, for {output_path}")
    destination.flush()
    del destination
    temporary_path.replace(output_path)


def prepare_index_artifacts(config: dict[str, Any], domain: str, *, force: bool = False) -> None:
    import faiss

    root = domain_dir(config, domain)
    settings = config["index"]
    index_path = root / "corpus_index.faiss"
    if force or not index_path.exists():
        embeddings = np.load(root / "corpus_embeddings.npy", mmap_mode="r")
        dimension = int(embeddings.shape[1])
        index = faiss.IndexHNSWFlat(
            dimension,
            int(settings["hnsw_m"]),
            faiss.METRIC_INNER_PRODUCT,
        )
        index.hnsw.efConstruction = int(settings["ef_construction"])
        print(f"[index] {domain}: building HNSW over {len(embeddings):,} documents")

        vectors = np.asarray(embeddings, dtype=np.float32).copy()
        faiss.normalize_L2(vectors)
        index.add(vectors)
        temporary_path = index_path.with_suffix(index_path.suffix + ".tmp")
        temporary_path.unlink(missing_ok=True)
        faiss.write_index(index, str(temporary_path))
        temporary_path.replace(index_path)
    else:
        print(f"[index] {domain}: HNSW index already exists")

    index = faiss.read_index(str(index_path))
    index.hnsw.efSearch = int(settings["ef_search"])
    _export_graph_neighbors(config, domain, index, force=force)
    _run_dense_retrieval(config, domain, index, force=force)


def _export_graph_neighbors(
    config: dict[str, Any],
    domain: str,
    index: Any,
    *,
    force: bool,
) -> None:
    import faiss

    root = domain_dir(config, domain)
    settings = config["index"]
    output_path = root / "hnsw_neighbors.npy"
    if output_path.exists() and not force:
        print(f"[index] {domain}: graph neighbors already exist")
        return

    embeddings = np.load(root / "corpus_embeddings.npy", mmap_mode="r")
    k = int(settings["graph_neighbors"])
    batch_size = int(settings["graph_batch_size"])
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.unlink(missing_ok=True)
    neighbors = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=np.int32,
        shape=(len(embeddings), k),
    )
    print(f"[index] {domain}: exporting {k} HNSW-search neighbors per document")
    for start in tqdm(range(0, len(embeddings), batch_size), desc=f"{domain}: graph", unit="batch"):
        vectors = np.asarray(embeddings[start : start + batch_size], dtype=np.float32)
        faiss.normalize_L2(vectors)
        _scores, indices = index.search(vectors, min(k + 1, len(embeddings)))
        for row_offset, row in enumerate(indices):
            self_index = start + row_offset
            kept = [int(value) for value in row if int(value) >= 0 and int(value) != self_index][:k]
            if len(kept) != k:
                raise ValueError(f"Only {len(kept)} neighbors found for {domain} document {self_index}")
            neighbors[self_index] = kept
    neighbors.flush()
    del neighbors
    temporary_path.replace(output_path)


def _run_dense_retrieval(
    config: dict[str, Any],
    domain: str,
    index: Any,
    *,
    force: bool,
) -> None:
    root = domain_dir(config, domain)
    settings = config["index"]
    query_embeddings = np.load(root / "query_embeddings.npy", mmap_mode="r")
    outputs = (
        ("dense_seed_indices.npy", int(settings["dense_seed_pool"])),
        ("dense_backfill_indices.npy", int(settings["dense_backfill_pool"])),
    )
    for filename, requested_k in outputs:
        output_path = root / filename
        if output_path.exists() and not force:
            print(f"[index] {domain}: {filename} already exists")
            continue
        k = min(requested_k, int(index.ntotal))
        print(f"[index] {domain}: dense HNSW retrieval, top-{k}")
        _scores, indices = index.search(np.asarray(query_embeddings, dtype=np.float32), k)
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_path.unlink(missing_ok=True)
        with temporary_path.open("wb") as handle:
            np.save(handle, np.asarray(indices, dtype=np.int32))
        temporary_path.replace(output_path)
