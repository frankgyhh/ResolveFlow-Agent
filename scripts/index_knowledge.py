"""Create or refresh the ResolveFlow Milvus knowledge collection."""

import argparse

from resolveflow.knowledge_milvus import MilvusHybridKnowledgeRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop and recreate only the configured ResolveFlow Milvus collection.",
    )
    args = parser.parse_args()
    count = MilvusHybridKnowledgeRetriever().initialize(force=args.rebuild)
    print(f"ResolveFlow Milvus collection is ready: {count} entities")


if __name__ == "__main__":
    main()
