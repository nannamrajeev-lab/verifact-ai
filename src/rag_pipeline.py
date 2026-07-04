import os
import numpy as np
import torch
import faiss
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Graceful import for the Google GenAI SDK
try:
    from google import genai
    from google.genai import errors
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

class VeriFactRAGPipeline:
    def __init__(self, fallback_to_local: bool = False):
        """
        Initializes the complete RAG Pipeline: Vector Storage + Hybrid Generation.
        """
        print("Initializing SentenceTransformer Embedding Engine (all-MiniLM-L6-v2)...")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.embedding_dim = 384  # Dimension for all-MiniLM-L6-v2
        
        # Core Vector Space Settings
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.metadata_chunks = []  # Maps FAISS indices back to raw text strings
        
        self.fallback_to_local = fallback_to_local
        self.local_generator = None
        self.gemini_client = None

        # Determine Primary Generation Strategy
        if not fallback_to_local and GEMINI_AVAILABLE and os.getenv("GOOGLE_API_KEY"):
            try:
                print("Connecting to Cloud Generation Layer (Gemini)...")
                # Automatically extracts GOOGLE_API_KEY from environment variables
                self.gemini_client = genai.Client()
            except Exception as e:
                print(f"Cloud initialization failed: {e}. Defaulting to Local Engine.")
                self.fallback_to_local = True
        else:
            self.fallback_to_local = True

        if self.fallback_to_local:
            self._init_local_transformer()

    def _init_local_transformer(self):
        """Pre-loads local fallback model using tokenizers and torch pipelines."""
        print("Loading Local Synthesis Engine (google/flan-t5-base)...")
        device = 0 if torch.cuda.is_available() else -1
        self.local_generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            device=device
        )

    def ingest_document_chunks(self, chunks: list):
        """
        Accepts raw string chunks, builds vector embeddings, and registers them to FAISS.
        """
        if not chunks:
            return
        
        print(f"Embedding {len(chunks)} text blocks into vector index...")
        embeddings = self.embedding_model.encode(chunks, show_progress_bar=False)
        embeddings_np = np.array(embeddings).astype("float32")
        
        # Reset and populate database index
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(embeddings_np)
        self.metadata_chunks = chunks

    def retrieve_context(self, query: str, top_k: int = 4) -> list:
        """
        Queries the FAISS index to extract the closest contextual text segments.
        """
        if self.index.ntotal == 0:
            return []
            
        query_vector = np.array([self.embedding_model.encode(query)]).astype("float32")
        distances, indices = self.index.search(query_vector, top_k)
        
        retrieved = []
        for idx in indices[0]:
            if idx != -1 and idx < len(self.metadata_chunks):
                retrieved.append(self.metadata_chunks[idx])
        return retrieved

    def generate_explanation(self, query: str, context_chunks: list) -> tuple[str, str]:
        """
        Synthesizes a response using retrieved context with cloud-to-local failover.
        Returns: (generated_answer, source_engine)
        """
        if not context_chunks:
            return "No document context is currently loaded. Please upload a PDF file first.", "NONE"

        # Build highly grounded engineering prompts to prevent hallucinations
        context_block = "\n".join([f"- {chunk}" for chunk in context_chunks])
        prompt = (
            "You are an elite legal and corporate compliance auditor.\n"
            "Analyze the document text snippets provided below to answer the query.\n"
            "Your answer must rely strictly on the provided text blocks. Do not make up facts.\n\n"
            f"--- RELEVANT CONTEXT ---\n{context_block}\n\n"
            f"--- USER AUDIT QUERY ---\n{query}\n\n"
            "Executive Audit Summary:"
        )

        # Execution Route 1: High-tier Cloud Execution
        if not self.fallback_to_local and self.gemini_client:
            try:
                response = self.gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )
                return response.text.strip(), "Gemini-Cloud"
            except Exception as cloud_err:
                print(f"Cloud generation interrupted ({cloud_err}). Activating local failover system...")
                if not self.local_generator:
                    self._init_local_transformer()

        # Execution Route 2: Local Hardware Generation Fallback
        try:
            # Flan-T5 max context safety optimization
            local_response = self.local_generator(
                prompt[:1024], 
                max_length=256, 
                temperature=0.2,
                do_sample=False
            )
            return local_response[0]["generated_text"].strip(), "Flan-T5-Local"
        except Exception as local_err:
            return f"Critical failure across all active processing modules: {local_err}", "FAILURE"

    def execute_rag_flow(self, query: str, top_k: int = 4) -> dict:
        """
        The unified operational entrypoint combining retrieval and abstractive synthesis.
        """
        retrieved_context = self.retrieve_context(query, top_k=top_k)
        answer, engine_used = self.generate_explanation(query, retrieved_context)
        
        return {
            "query": query,
            "answer": answer,
            "engine": engine_used,
            "context": retrieved_context
        }