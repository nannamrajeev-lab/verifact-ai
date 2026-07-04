import json
import os
import tempfile
from typing import Any, Dict, List

from src.data_processor import DataProcessor
from src.ledger_mock import ComplianceLedger
from src.ml_engine import MLEngine
from src.rag_pipeline import VeriFactRAGPipeline


class VeriFactEngine:
    """Central orchestration layer managing document compliance auditing and verification."""

    def __init__(self, fallback_to_local: bool = False) -> None:
        """Initializes processing modules and structures default system state."""
        self.processor = DataProcessor()
        self.ml = MLEngine()
        self.rag = VeriFactRAGPipeline(fallback_to_local=fallback_to_local)
        self.ledger = ComplianceLedger()
        self.clear()

    def clear(self) -> None:
        """Resets the system's centralized internal document state mapping."""
        self.document: Dict[str, Any] = {
            "filename": "",
            "text": "",
            "chunks": [],
            "analysis_results": [],
            "risk_summary": {},
            "document_hash": "",
            "receipt": None,
        }

    def process_uploaded_pdf(self, uploaded_file: Any) -> Dict[str, Any]:
        """Ingests, scores, indexes, and signs a target corporate or legal document."""
        self.clear()
        filename = getattr(uploaded_file, "name", "document.pdf")
        temp_path = None

       try:
    processed = self.processor.process_document(temp_path)

    text = processed.get("text", "")
    chunks = processed.get("chunks", [])

    analysis_results = self.ml.analyze_document(chunks)
    risk_summary = self.ml.overall_document_score(analysis_results)

    self.rag.ingest_document_chunks(chunks)

    document_hash = self.ledger.generate_document_hash(text)

    self.document.update({
        "filename": filename,
        "text": text,
        "chunks": chunks,
        "analysis_results": analysis_results,
        "risk_summary": risk_summary,
        "document_hash": document_hash,
        "receipt": None,
    })

except Exception as exc:
    raise RuntimeError(
        f"Document processing failed: {exc}"
    ) from exc
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

        return self.document

    def ask_question(self, query: str) -> Dict[str, Any]:
        """Queries grounded knowledge base and yields a cryptographically traced verdict."""
        if not self.is_document_loaded():
            raise RuntimeError("No document has been processed.")

        rag_result = self.rag.execute_rag_flow(query)

        answer = rag_result.get("answer", "")
        engine = rag_result.get("engine", "")
        context = rag_result.get("context", [])
        max_score = self.document["risk_summary"].get("maximum_score", 0.0)

        receipt = self.ledger.generate_audit_proof(
            query=query,
            retrieved_context=context,
            synthesized_answer=answer,
            risk_score=max_score,
            engine=engine,
        )

        self.document["receipt"] = receipt

        return {
            "query": query,
            "answer": answer,
            "engine": engine,
            "context": context,
            "receipt": receipt,
        }

    def is_document_loaded(self) -> bool:
        """Evaluates whether an active document is registered in system state memory."""
        return (
            len(self.document["chunks"]) > 0
            and self.document["document_hash"] != ""
        )

    def get_dashboard_metrics(self) -> Dict[str, Any]:
        """Extracts key evaluation statistics for user dashboard rendering."""
        summary = self.document["risk_summary"]
        return {
            "overall_risk": summary.get("overall_risk", "UNKNOWN"),
            "average_score": summary.get("average_score", 0.0),
            "maximum_score": summary.get("maximum_score", 0.0),
            "chunk_count": len(self.document["chunks"]),
        }

    def get_document_summary(self) -> Dict[str, Any]:
        """Provides structural metadata and verification states of the active registry."""
        return {
            "filename": self.document["filename"],
            "document_hash": self.document["document_hash"],
            "chunk_count": len(self.document["chunks"]),
            "risk_summary": self.document["risk_summary"],
        }

    def get_chunk_analysis(self) -> List[Any]:
        """Exposes granular contextual risk analytics for structural segment matching."""
        return self.document["analysis_results"]

    def get_document(self) -> Dict[str, Any]:
        """Exposes the primary state document object containing the current session metadata."""
        return self.document

    def export_receipt_json(self) -> str:
        """Serializes current audit execution receipt blocks into formal validation strings."""
        receipt = self.document["receipt"]
        if not receipt:
            return ""
        return json.dumps(
    receipt,
    indent=4,
    sort_keys=True
)