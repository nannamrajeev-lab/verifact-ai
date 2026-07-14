"""
ledger_mock.py

Cryptographic audit ledger for VeriFact AI.

Generates immutable audit receipts for every AI response.
"""

import hashlib
import json
import time
from typing import Dict, List


class ComplianceLedger:
    """
    Generates cryptographic audit receipts for every completed RAG execution.
    """

    @staticmethod
    def _sha256(payload: str) -> str:
        """Generate SHA-256 hash."""
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def generate_document_hash(cls, document_text: str) -> str:
        """
        Generate SHA-256 hash of the uploaded document.
        """
        return cls._sha256(document_text)

    @classmethod
    def generate_context_hash(cls, retrieved_context: List[str]) -> str:
        """
        Generate SHA-256 hash of the retrieved RAG context.
        """
        context = "\n".join(retrieved_context)
        return cls._sha256(context)

    @classmethod
    def generate_audit_proof(
        cls,
        *,
        query: str,
        retrieved_context: List[str],
        synthesized_answer: str,
        risk_score: float,
        engine: str,
    ) -> Dict:
        """
        Generate a cryptographically verifiable audit receipt.
        """

        timestamp = time.time()

        context_hash = cls.generate_context_hash(retrieved_context)

        payload = {
            "query": query,
            "context_hash": context_hash,
            "answer": synthesized_answer,
            "risk_score": risk_score,
            "engine": engine,
            "timestamp": timestamp,
        }

        payload_json = json.dumps(payload, sort_keys=True)

        block_hash = cls._sha256(payload_json)

        receipt = {
            "status": "VERIFIED_AND_ANCHORED",
            "receipt_id": f"VF-{block_hash[:12].upper()}",
            "block_hash": block_hash,
            "timestamp": timestamp,
            "engine": engine,
            "integrity_score": round(
                max(0.0, 1.0 - (risk_score / 100.0) * 0.20),
                3,
            ),
        }

        return receipt

    @classmethod
    def verify_document(
        cls,
        document_text: str,
        expected_hash: str,
    ) -> bool:
        """
        Verify uploaded document integrity.
        """
        return cls.generate_document_hash(document_text) == expected_hash

    @classmethod
    def export_receipt(cls, receipt: Dict) -> str:
        """
        Export receipt as formatted JSON.
        """
        return json.dumps(receipt, indent=4, sort_keys=True)