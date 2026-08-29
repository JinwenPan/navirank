# NaviRank

Codebase for the Findings of EMNLP 2026 paper **NaviRank: LLM-Informed Latent Space Navigation Enhances Reasoning-Intensive Information Retrieval**.

NaviRank starts from dense HNSW seeds, scores documents with an LLM, and iteratively expands the highest-scored document into its one-hop HNSW neighborhood. A final listwise reranker calibrates the top candidates.

## Setup

NaviRank requires Python 3.10, `uv`, a CUDA GPU, and an OpenAI-compatible endpoint serving `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`.

```bash
uv python install 3.10
uv sync --extra serve
```

Start the model server:

```bash
uv run vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \
  --served-model-name Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \
  --enable-prefix-caching \
  --max-model-len 32768
```

## Run

Prepare the data, embeddings, and HNSW indices:

```bash
uv run navirank-prepare
```

Run NaviRank:

```bash
./scripts/run.sh
```
