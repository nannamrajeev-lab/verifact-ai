import json
import os
import tempfile
from typing import Any, Dict, List

from src.data_processor import DataProcessor
from src.ml_engine import MLEngine
from src.rag_pipeline import VeriFactRAGPipeline
from src.ledger_mock import ComplianceLedger


class VeriFactEngine:
    """Central orchestration layer managing document compliance auditing and verification workflows."""

    def __init__(self, fallback_to_local: bool = False) -> None:
        """Initializes components and triggers baseline state allocation."""
        self.processor: DataProcessor = DataProcessor()
        self.ml: MLEngine = MLEngine()
        self.rag: VeriFactRAGPipeline = VeriFactRAGPipeline(fallback_to_local=fallback_to_local)
        self.ledger: ComplianceLedger = ComplianceLedger()
        self.clear()

    def clear(self) -> None:
        """Resets the internal centralized document data state container to default settings."""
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
        """Executes full extraction, risk calculation, vector indexing, and cryptographic hashing pipelines."""
        self.clear()
        filename: str = getattr(uploaded_file, "name", "document.pdf")
        temp_path: str = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                temp_path = temp_file.name

            processed: Dict[str, Any] = self.processor.process_document(temp_path)
            text: str = processed.get("text", "")
            chunks: List[str] = processed.get("chunks", [])

            analysis_results: List[Dict[str, Any]] = self.ml.analyze_document(chunks)
            risk_summary: Dict[str, Any] = self.ml.overall_document_score(analysis_results)

            self.rag.ingest_document_chunks(chunks)
            document_hash: str = self.ledger.generate_document_hash(text)

            self.document["filename"] = filename
            self.document["text"] = text
            self.document["chunks"] = chunks
            self.document["analysis_results"] = analysis_results
            self.document["risk_summary"] = risk_summary
            self.document["document_hash"] = document_hash
            self.document["receipt"] = None

            return self.document
        except Exception as error:
            raise RuntimeError(f"Ingestion pipeline failed: {str(error)}") from error
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def ask_question(self, query: str) -> Dict[str, Any]:
        """
        Execute a complete compliance audit workflow.
        """

        if not self.is_document_loaded():
            raise RuntimeError(
                "No compliance document has been processed."
            )

        rag_result = self.rag.execute_rag_flow(query)

        ai_answer = rag_result["answer"]
        engine = rag_result["engine"]
        context = rag_result["context"]

        summary = self.document["risk_summary"]

        analysis = self.document["analysis_results"]

        detected_keywords = set()

        for chunk in analysis:
            for keyword in chunk["matched_keywords"]:
                detected_keywords.add(keyword)

        detected_keywords = sorted(detected_keywords)

        executive_summary = f"""
        # Executive Compliance Summary

        ## Overall Risk
        {summary['overall_risk']}

        ## Average Risk Score
        {summary['average_score']}

        ## Maximum Risk Score
        {summary['maximum_score']}

        ## Detected Compliance Indicators
        {', '.join(detected_keywords) if detected_keywords else 'None'}

        ## AI Assessment

        {ai_answer}

        ## Supporting Evidence

        {chr(10).join('- ' + c[:250] + '...' for c in context)}

        """

        receipt = self.ledger.generate_audit_proof(
            query=query,
            retrieved_context=context,
            synthesized_answer=executive_summary,
            risk_score=summary["maximum_score"],
            engine=engine,
        )

        self.document["receipt"] = receipt

        return {
            "query": query,
            "answer": executive_summary,
            "engine": engine,
            "context": context,
            "receipt": receipt,
        }

    def is_document_loaded(self) -> bool:
        """Determines if a document payload with valid text segments and cryptographic hashes is ready."""
        return bool(self.document["document_hash"]) and len(self.document["chunks"]) > 0

    def get_dashboard_metrics(self) -> Dict[str, Any]:
        """Exposes operational compliance scoring vectors for interface visual layout building."""
        summary: Dict[str, Any] = self.document["risk_summary"]
        return {
            "overall_risk": summary.get("overall_risk", "UNKNOWN"),
            "average_score": summary.get("average_score", 0.0),
            "maximum_score": summary.get("maximum_score", 0.0),
            "chunk_count": len(self.document["chunks"]),
        }

    def get_document_summary(self) -> Dict[str, Any]:
        """Provides metadata statistics and verification tracking blocks of the active collection."""
        return {
            "filename": self.document["filename"],
            "document_hash": self.document["document_hash"],
            "chunk_count": len(self.document["chunks"]),
            "risk_summary": self.document["risk_summary"],
        }

    def get_chunk_analysis(self) -> List[Any]:
        """Yields granular text feature breakdowns and individual model derivation outputs."""
        return self.document["analysis_results"]

    def get_document(self) -> Dict[str, Any]:
        """Exposes the primary state tracking data dictionary directly."""
        return self.document

    def export_receipt_json(self) -> str:
        """Serializes current execution transaction receipt matrices into pretty-printed string forms."""
        receipt: Any = self.document.get("receipt")
        if receipt is None:
            return ""
        return json.dumps(receipt, indent=4, sort_keys=True)