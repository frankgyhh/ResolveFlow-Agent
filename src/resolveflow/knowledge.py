import json
import math
import re
from collections import Counter
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from core.settings import RagBackend, settings
from resolveflow.models import EvidenceReference, TicketCategory

DEFAULT_KNOWLEDGE_PATH = Path("data/resolveflow_knowledge.json")
TOKEN_PATTERN = re.compile(r"[a-z0-9_-]+|[\u4e00-\u9fff]")
VECTOR_SIZE = 256


def _terms(text: str) -> list[str]:
    tokens = TOKEN_PATTERN.findall(text.lower())
    chinese = "".join(
        token for token in tokens if len(token) == 1 and "\u4e00" <= token <= "\u9fff"
    )
    bigrams = [chinese[index : index + 2] for index in range(max(0, len(chinese) - 1))]
    return tokens + bigrams


def _hashed_vector(text: str) -> list[float]:
    vector = [0.0] * VECTOR_SIZE
    compact = "".join(TOKEN_PATTERN.findall(text.lower()))
    features = _terms(text) + [
        compact[index : index + 3] for index in range(max(0, len(compact) - 2))
    ]
    for feature in features:
        digest = sha256(feature.encode()).digest()
        index = int.from_bytes(digest[:2], "big") % VECTOR_SIZE
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _cosine(left: list[float], right: list[float]) -> float:
    return max(0.0, sum(a * b for a, b in zip(left, right, strict=True)))


class HybridKnowledgeRetriever:
    def __init__(self, records: list[dict[str, Any]]):
        self.records = records
        self.term_frequencies = [Counter(_terms(record["content"])) for record in records]
        self.document_lengths = [sum(frequencies.values()) for frequencies in self.term_frequencies]
        self.average_length = sum(self.document_lengths) / max(len(self.document_lengths), 1)
        self.document_frequency = Counter(
            term for frequencies in self.term_frequencies for term in frequencies
        )
        self.vectors = [
            _hashed_vector(f"{record['title']} {record['content']}") for record in records
        ]

    @classmethod
    def from_json(cls, path: Path = DEFAULT_KNOWLEDGE_PATH) -> "HybridKnowledgeRetriever":
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list) or not records:
            raise ValueError("ResolveFlow knowledge base must contain at least one record")
        return cls(records)

    def _bm25(self, query_terms: list[str], index: int) -> float:
        frequencies = self.term_frequencies[index]
        length = self.document_lengths[index]
        score = 0.0
        for term in set(query_terms):
            frequency = frequencies.get(term, 0)
            if frequency == 0:
                continue
            document_count = len(self.records)
            containing = self.document_frequency[term]
            inverse_frequency = math.log(
                1 + (document_count - containing + 0.5) / (containing + 0.5)
            )
            denominator = frequency + 1.5 * (0.25 + 0.75 * length / max(self.average_length, 1))
            score += inverse_frequency * frequency * 2.5 / denominator
        return score

    def retrieve(
        self,
        query: str,
        category: TicketCategory,
        top_k: int = 3,
    ) -> list[EvidenceReference]:
        query_terms = _terms(query)
        query_vector = _hashed_vector(query)
        candidates: list[tuple[int, float, float]] = []
        expected_category = (
            TicketCategory.GENERAL.value if category == TicketCategory.UNKNOWN else category.value
        )
        for index, record in enumerate(self.records):
            categories = set(record.get("categories", []))
            if expected_category not in categories:
                continue
            candidates.append(
                (index, self._bm25(query_terms, index), _cosine(query_vector, self.vectors[index]))
            )

        maximum_bm25 = max((score for _, score, _ in candidates), default=0.0) or 1.0
        ranked = sorted(
            (
                (index, 0.55 * (bm25 / maximum_bm25) + 0.45 * dense)
                for index, bm25, dense in candidates
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]
        return [
            EvidenceReference(
                document_id=self.records[index]["document_id"],
                chunk_id=self.records[index]["chunk_id"],
                title=self.records[index]["title"],
                excerpt=self.records[index]["content"],
                score=min(1.0, score),
                url=self.records[index]["url"],
                metadata={
                    "categories": self.records[index].get("categories", []),
                    "product": self.records[index].get("product"),
                    "retrieval": "bm25+hashed-vector",
                },
            )
            for index, score in ranked
            if score > 0
        ]


@cache
def get_knowledge_retriever() -> Any:
    if settings.RAG_BACKEND == RagBackend.MILVUS:
        from resolveflow.knowledge_milvus import MilvusHybridKnowledgeRetriever

        return MilvusHybridKnowledgeRetriever()
    return HybridKnowledgeRetriever.from_json()
