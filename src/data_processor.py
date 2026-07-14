"""
data_processor.py

Handles:
1. Reading PDF documents
2. Extracting text
3. Cleaning text
4. Splitting text into chunks
"""

import re
from pathlib import Path
from typing import List

from pypdf import PdfReader


class DataProcessor:
    """
    Handles document loading and preprocessing.
    """

    def __init__(self, chunk_size: int = 500):
        self.chunk_size = chunk_size

    def load_pdf(self, pdf_path: str) -> str:
        """
        Load a PDF and return all extracted text.
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"File not found: {pdf_path}")

        reader = PdfReader(pdf_path)

        text = []

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text.append(page_text)

        return "\n".join(text)

    def clean_text(self, text: str) -> str:
        """
        Clean extracted text.
        """
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into fixed-size word chunks.
        """
        words = text.split()

        chunks = []

        for i in range(0, len(words), self.chunk_size):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)

        return chunks

    def process_document(self, pdf_path: str) -> dict:
        """
        Complete document processing pipeline.
        """
        text = self.load_pdf(pdf_path)
        text = self.clean_text(text)
        chunks = self.chunk_text(text)

        return {
            "text": text,
            "chunks": chunks
            }