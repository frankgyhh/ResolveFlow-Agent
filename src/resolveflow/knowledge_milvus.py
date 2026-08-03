"""BGE-M3 dense+sparse hybrid retrieval backed by Milvus."""

import json
from pathlib import Path
from typing import Any

from core.settings import settings
from resolveflow.models import EvidenceReference, TicketCategory

DEFAULT_KNOWLEDGE_PATH = Path("data/resolveflow_knowledge.json")


class MilvusHybridKnowledgeRetriever:
    """Production retriever; import-heavy dependencies are loaded lazily."""

    def __init__(self, collection: Any | None = None, embedding_function: Any | None = None):
        self._collection = collection
        self._embedding_function = embedding_function

    @property
    def embedding_function(self) -> Any:
        if self._embedding_function is None:
            from pymilvus.model.hybrid import BGEM3EmbeddingFunction

            self._embedding_function = BGEM3EmbeddingFunction(
                use_fp16=settings.MILVUS_EMBEDDING_DEVICE != "cpu",
                device=settings.MILVUS_EMBEDDING_DEVICE,
            )
        return self._embedding_function

    def _connect(self) -> Any:
        from pymilvus import Collection, connections

        token = settings.MILVUS_TOKEN.get_secret_value() if settings.MILVUS_TOKEN else None
        kwargs: dict[str, Any] = {"alias": "resolveflow", "uri": settings.MILVUS_URI}
        if token:
            kwargs["token"] = token
        connections.connect(**kwargs)
        return Collection(settings.MILVUS_COLLECTION, using="resolveflow")

    def initialize(self, path: Path = DEFAULT_KNOWLEDGE_PATH, force: bool = False) -> int:
        """Create the collection and seed it when empty; return inserted entity count."""
        from pymilvus import (
            Collection,
            CollectionSchema,
            DataType,
            FieldSchema,
            connections,
            utility,
        )

        token = settings.MILVUS_TOKEN.get_secret_value() if settings.MILVUS_TOKEN else None
        kwargs: dict[str, Any] = {"alias": "resolveflow", "uri": settings.MILVUS_URI}
        if token:
            kwargs["token"] = token
        connections.connect(**kwargs)
        name = settings.MILVUS_COLLECTION
        if force and utility.has_collection(name, using="resolveflow"):
            utility.drop_collection(name, using="resolveflow")
        if not utility.has_collection(name, using="resolveflow"):
            fields = [
                FieldSchema("pk", DataType.VARCHAR, is_primary=True, max_length=320),
                FieldSchema("document_id", DataType.VARCHAR, max_length=256),
                FieldSchema("chunk_id", DataType.VARCHAR, max_length=256),
                FieldSchema("title", DataType.VARCHAR, max_length=512),
                FieldSchema("url", DataType.VARCHAR, max_length=1024),
                FieldSchema("category", DataType.VARCHAR, max_length=64),
                FieldSchema("product", DataType.VARCHAR, max_length=128),
                FieldSchema("content", DataType.VARCHAR, max_length=8192),
                FieldSchema("sparse_vector", DataType.SPARSE_FLOAT_VECTOR),
                FieldSchema(
                    "dense_vector", DataType.FLOAT_VECTOR, dim=self.embedding_function.dim["dense"]
                ),
            ]
            schema = CollectionSchema(fields, description="ResolveFlow support knowledge chunks")
            collection = Collection(name, schema, using="resolveflow", consistency_level="Bounded")
            collection.create_index(
                "sparse_vector", {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"}
            )
            collection.create_index(
                "dense_vector", {"index_type": "AUTOINDEX", "metric_type": "IP"}
            )
        else:
            collection = Collection(name, using="resolveflow")

        if collection.num_entities == 0:
            records = json.loads(path.read_text(encoding="utf-8"))
            expanded = [
                record | {"category": category}
                for record in records
                for category in record.get("categories", [TicketCategory.GENERAL.value])
            ]
            texts = [f"{record['title']}\n{record['content']}" for record in expanded]
            vectors = self.embedding_function(texts)
            collection.insert(
                [
                    [f"{record['chunk_id']}|{record['category']}" for record in expanded],
                    [record["document_id"] for record in expanded],
                    [record["chunk_id"] for record in expanded],
                    [record["title"] for record in expanded],
                    [record.get("url", "") for record in expanded],
                    [record["category"] for record in expanded],
                    [record.get("product", "") for record in expanded],
                    [record["content"] for record in expanded],
                    vectors["sparse"],
                    vectors["dense"],
                ]
            )
            collection.flush()
        collection.load()
        self._collection = collection
        return collection.num_entities

    @property
    def collection(self) -> Any:
        if self._collection is None:
            self._collection = self._connect()
            self._collection.load()
        return self._collection

    def retrieve(
        self, query: str, category: TicketCategory, top_k: int = 3
    ) -> list[EvidenceReference]:
        from pymilvus import AnnSearchRequest, WeightedRanker

        expected = (
            TicketCategory.GENERAL.value if category == TicketCategory.UNKNOWN else category.value
        )
        embeddings = self.embedding_function([query])
        expression = f'category == "{expected}"'
        limit = max(top_k * 3, top_k)
        sparse_request = AnnSearchRequest(
            embeddings["sparse"][[0]],
            "sparse_vector",
            {"metric_type": "IP", "params": {}},
            limit=limit,
            expr=expression,
        )
        dense_request = AnnSearchRequest(
            [embeddings["dense"][0]],
            "dense_vector",
            {"metric_type": "IP", "params": {}},
            limit=limit,
            expr=expression,
        )
        results = self.collection.hybrid_search(
            [sparse_request, dense_request],
            rerank=WeightedRanker(0.7, 1.0),
            limit=top_k,
            output_fields=[
                "document_id",
                "chunk_id",
                "title",
                "url",
                "category",
                "product",
                "content",
            ],
        )[0]
        evidence: list[EvidenceReference] = []
        for hit in results:
            entity = hit.entity
            evidence.append(
                EvidenceReference(
                    document_id=entity.get("document_id"),
                    chunk_id=entity.get("chunk_id"),
                    title=entity.get("title"),
                    excerpt=entity.get("content"),
                    score=min(1.0, max(0.0, float(hit.distance))),
                    url=entity.get("url") or None,
                    metadata={
                        "categories": [entity.get("category")],
                        "product": entity.get("product") or None,
                        "retrieval": "milvus-bge-m3-dense+sparse",
                    },
                )
            )
        return evidence
