"""
verifact_engine.py

Central orchestration engine for VeriFact AI.
"""

import json
import os
import tempfile

from src.data_processor import DataProcessor
from src.ledger_mock import ComplianceLedger
from src.ml_engine import MLEngine
from src.rag_pipeline import VeriFactRAGPipeline


class VeriFactEngine:
    """
    Central orchestration engine for the VeriFact AI workflow.
    """

    def __init__(self, fallback_to_local: bool = False):

        self.processor = DataProcessor()
        self.ml_engine = MLEngine()
        self.rag = VeriFactRAGPipeline(
            fallback_to_local=fallback_to_local
        )
        self.ledger = ComplianceLedger()

        self.clear()

    def clear(self):
        """
        Reset the engine state.
        """

        self.document = {
            "filename": "",
            "text": "",
            "chunks": [],
            "analysis_results": [],
            "risk_summary": {},
            "document_hash": "",
            "receipt": None
        }

    def process_uploaded_pdf(self, uploaded_file):
        """
        Process an uploaded PDF and initialize all downstream modules.
        """

        self.clear()

        suffix = os.path.splitext(uploaded_file.name)[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(uploaded_file.getbuffer())

            temp_path = temp_file.name

        processed = self.processor.process_document(temp_path)

        text = processed["text"]
        chunks = processed["chunks"]

        analysis_results = self.ml_engine.analyze_document(chunks)

        risk_summary = self.ml_engine.overall_document_score(
            analysis_results
        )

        self.rag.ingest_document_chunks(chunks)

        document_hash = self.ledger.generate_document_hash(text)

        self.document = {
            "filename": uploaded_file.name,
            "text": text,
            "chunks": chunks,
            "analysis_results": analysis_results,
            "risk_summary": risk_summary,
            "document_hash": document_hash,
            "receipt": None
        }

        os.remove(temp_path)

        return self.document

    def ask_question(self, query: str):
        """
        Execute the complete RAG workflow.
        """

        rag_result = self.rag.execute_rag_flow(query)

        receipt = self.ledger.generate_audit_proof(
            query=query,
            retrieved_context=rag_result["context"],
            synthesized_answer=rag_result["answer"],
            risk_score=self.document["risk_summary"]["maximum_score"],
            engine=rag_result["engine"]
        )

        self.document["receipt"] = receipt

        return {
            "answer": rag_result["answer"],
            "engine": rag_result["engine"],
            "context": rag_result["context"],
            "receipt": receipt
        }

    def get_dashboard_metrics(self):
        """
        Return dashboard metrics.
        """

        return {
            "overall_risk":
                self.document["risk_summary"].get(
                    "overall_risk",
                    "N/A"
                ),

            "average_score":
                self.document["risk_summary"].get(
                    "average_score",
                    0
                ),

            "maximum_score":
                self.document["risk_summary"].get(
                    "maximum_score",
                    0
                ),

            "chunk_count":
                len(self.document["chunks"])
        }

    def get_chunk_analysis(self):
        """
        Return detailed chunk analysis.
        """

        return self.document["analysis_results"]

    def get_document(self):
        """
        Return the current document state.
        """

        return self.document

    def export_receipt_json(self):
        """
        Export the audit receipt as formatted JSON.
        """

        if self.document["receipt"] is None:
            return ""

        return json.dumps(
            self.document["receipt"],
            indent=4
        )