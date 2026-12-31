from __future__ import annotations

import argparse
import json

from common import get_env, project_path
from retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Compila contexto RAG híbrido y estructurado.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--config", default="config/retrieval.yaml")
    parser.add_argument("--sqlite", default=get_env("SQLITE_PATH", "data/processed/corpus_odisea.sqlite"))
    parser.add_argument("--qdrant-mode", choices=["server", "local", "memory"], default=get_env("QDRANT_MODE", "server"))
    parser.add_argument("--qdrant-url", default=get_env("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--local-path", default=get_env("QDRANT_LOCAL_PATH", "qdrant_storage"))
    parser.add_argument("--embedding-backend", choices=["fastembed", "hashing"], default="fastembed")
    args = parser.parse_args()

    retriever = HybridRetriever(
        config_path=project_path(args.config),
        sqlite_path=project_path(args.sqlite),
        mode=args.qdrant_mode,
        qdrant_url=args.qdrant_url,
        local_path=args.local_path,
        embedding_backend=args.embedding_backend,
    )
    try:
        hits = retriever.search(args.query, top_k=args.top_k, mode="hybrid")
        structured = retriever.structured_context([h.canto for h in hits])
        package = {
            "query": args.query,
            "retrieved_chunks": [
                {
                    "rank": rank,
                    "chunk_id": h.chunk_id,
                    "canto": h.canto,
                    "titulo": h.title,
                    "score": h.score,
                    "source": h.source,
                    "text": h.text,
                }
                for rank, h in enumerate(hits, start=1)
            ],
            "structured_context": structured,
        }
        print(json.dumps(package, ensure_ascii=False, indent=2))
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
