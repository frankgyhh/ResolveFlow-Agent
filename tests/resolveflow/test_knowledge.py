from resolveflow import TicketCategory
from resolveflow.knowledge import HybridKnowledgeRetriever


def test_hybrid_retriever_returns_billing_evidence() -> None:
    retriever = HybridKnowledgeRetriever.from_json()

    evidence = retriever.retrieve(
        "专业版已经付款扣款，但是订阅权益没有生效",
        TicketCategory.BILLING,
        top_k=2,
    )

    assert evidence
    assert evidence[0].document_id == "kb-billing-subscription-sync"
    assert evidence[0].score > 0.5
    assert evidence[0].metadata["retrieval"] == "bm25+hashed-vector"


def test_hybrid_retriever_applies_category_filter() -> None:
    retriever = HybridKnowledgeRetriever.from_json()

    evidence = retriever.retrieve("重复扣款，需要退款", TicketCategory.REFUND)

    assert evidence[0].document_id == "kb-billing-duplicate-charge"
    assert {item.document_id for item in evidence} == {
        "kb-billing-duplicate-charge",
        "kb-refund-review-process",
    }


def test_hybrid_retriever_finds_refund_process_policy() -> None:
    retriever = HybridKnowledgeRetriever.from_json()

    evidence = retriever.retrieve("退款需要等多久，人工审核流程是什么", TicketCategory.REFUND)

    assert evidence[0].document_id == "kb-refund-review-process"
