from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_array
from sqlalchemy.dialects import mysql
from sqlalchemy.schema import CreateTable

from resolveflow.business_mysql import Base
from resolveflow.knowledge_milvus import MilvusHybridKnowledgeRetriever
from resolveflow.models import TicketCategory


class FakeEmbeddingFunction:
    dim = {"dense": 3}

    def __call__(self, texts: list[str]):
        assert texts
        return {
            "dense": np.asarray([[0.1, 0.2, 0.3] for _ in texts]),
            "sparse": csr_array([[0.0, 1.0, 0.5] for _ in texts]),
        }


class FakeCollection:
    def hybrid_search(self, requests, **kwargs):
        assert len(requests) == 2
        assert kwargs["limit"] == 2
        entity = {
            "document_id": "kb-billing-duplicate-charge",
            "chunk_id": "kb-billing-duplicate-charge-1",
            "title": "Duplicate charge policy",
            "url": "https://docs.resolveflow.local/billing/duplicate-charge",
            "category": "refund",
            "product": "ResolveFlow Cloud",
            "content": "A confirmed duplicate charge requires approval before refund.",
        }
        return [[SimpleNamespace(entity=entity, distance=0.82)]]


def test_mysql_schema_contains_business_and_audit_tables() -> None:
    expected = {
        "customers",
        "orders",
        "payment_transactions",
        "service_statuses",
        "tickets",
        "ticket_events",
        "approvals",
        "refunds",
        "tool_executions",
        "resolutions",
    }

    assert expected <= set(Base.metadata.tables)
    for table in Base.metadata.sorted_tables:
        assert str(CreateTable(table).compile(dialect=mysql.dialect()))


def test_milvus_retriever_returns_grounded_hybrid_evidence() -> None:
    retriever = MilvusHybridKnowledgeRetriever(
        collection=FakeCollection(), embedding_function=FakeEmbeddingFunction()
    )

    evidence = retriever.retrieve("duplicate payment refund", TicketCategory.REFUND, top_k=2)

    assert len(evidence) == 1
    assert evidence[0].document_id == "kb-billing-duplicate-charge"
    assert evidence[0].score == 0.82
    assert evidence[0].metadata["retrieval"] == "milvus-bge-m3-dense+sparse"
