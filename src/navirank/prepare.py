from __future__ import annotations

import argparse
import gc
from pathlib import Path

from .config import load_config, select_domains
from .data import prepare_data
from .indexing import (
    domains_needing_embeddings,
    embed_domain,
    load_embedding_model,
    prepare_index_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare retrieval artifacts for NaviRank")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--domains", type=str, default=None, help="Comma-separated subset; default: all configured domains")
    parser.add_argument("--stage", choices=("all", "data", "embed", "index"), default="all")
    parser.add_argument("--force", action="store_true", help="Rebuild artifacts that already exist")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    domains = select_domains(config, args.domains)

    if args.stage in {"all", "data"}:
        prepare_data(config, domains, force=args.force)

    if args.stage in {"all", "embed"}:
        pending = domains_needing_embeddings(config, domains, args.force)
        if pending:
            model = load_embedding_model(config)
            for domain in pending:
                embed_domain(config, domain, model, force=args.force)
            del model
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
        else:
            print("[embed] All selected domains already have embeddings.")

    if args.stage in {"all", "index"}:
        for domain in domains:
            prepare_index_artifacts(config, domain, force=args.force)

    print("[done] Preparation complete.")


if __name__ == "__main__":
    main()
