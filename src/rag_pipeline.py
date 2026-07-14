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
        Generates a grounded compliance explanation using either Gemini
        or the local Flan-T5 fallback.

        Returns:
            (answer, engine_name)
        """

        if not context_chunks:
            return (
                "No document has been indexed yet. Please upload a document first.",
                "NONE",
            )

        # --------------------------------------------------------
        # Build Context
        # --------------------------------------------------------

        gemini_context = "\n\n".join(
            f"Context {i+1}:\n{chunk}"
            for i, chunk in enumerate(context_chunks)
        )

        # Flan-T5 performs much better with only the top 3 chunks
        local_context = "\n\n".join(
            f"Context {i+1}:\n{chunk}"
            for i, chunk in enumerate(context_chunks[:3])
        )

        # --------------------------------------------------------
        # Gemini Prompt
        # --------------------------------------------------------

        gemini_prompt = f"""
    You are a senior legal and corporate compliance auditor.

    Answer the user's question ONLY using the supplied document excerpts.

    If the answer is not present, clearly state that the document does not contain enough information.

    Return your response in this format:

    Summary:
    <2-4 sentence summary>

    Compliance Assessment:
    - Overall Risk:
    - Key Findings:
    - Potential Concerns:

    Question:
    {query}

    Document Context:
    {gemini_context}
    """

        # --------------------------------------------------------
        # Local Flan-T5 Prompt
        # --------------------------------------------------------

        local_prompt = f"""
        Summarize the following document in 4 concise sentences.

        Document:

        {local_context}

        Summary:
        """

        # --------------------------------------------------------
        # Gemini
        # --------------------------------------------------------

        if not self.fallback_to_local and self.gemini_client:

            try:

                response = self.gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=gemini_prompt,
                )

                text = response.text.strip()

                if text:
                    return text, "Gemini"

            except Exception as e:

                print(f"Gemini failed: {e}")

                if self.local_generator is None:
                    self._init_local_transformer()

        # --------------------------------------------------------
        # Local Flan-T5
        # --------------------------------------------------------

        try:

            response = self.local_generator(
                local_prompt,
                max_new_tokens=180,
                do_sample=False,
                temperature=0.1,
                repetition_penalty=1.2,
            )

            answer = response[0]["generated_text"].strip()

            if not answer:
                answer = (
                    "The local language model could not generate a meaningful "
                    "summary for this document."
                )

            return answer, "Local Flan-T5"

        except Exception as e:

            return (
                f"Local generation failed: {e}",
                "FAILURE",
            )
    def execute_rag_flow(self, query: str, top_k: int = 4) -> dict:
        """
        Unified RAG execution pipeline.

        - Document summary requests bypass FAISS and use the beginning of the document.
        - Specific questions use semantic retrieval.
        """

        normalized_query = query.strip().lower()

        summary_triggers = [
            "summarize",
            "summary",
            "overview",
            "describe",
            "what is this document",
            "explain this document",
            "give me an overview",
        ]

        is_summary_request = any(
            trigger in normalized_query
            for trigger in summary_triggers
        )

        if is_summary_request:
            # Use the first few chunks as representative context
            retrieved_context = self.metadata_chunks[:3]
        else:
            # Normal semantic retrieval
            retrieved_context = self.retrieve_context(
                query,
                top_k=top_k,
            )

        answer, engine_used = self.generate_explanation(
            query,
            retrieved_context,
        )

        return {
            "query": query,
            "answer": answer,
            "engine": engine_used,
            "context": retrieved_context,
            "mode": "Document Summary" if is_summary_request else "Semantic Search",
        }