"""
ml_engine.py

Hybrid Compliance Risk Engine

Combines:
1. Rule-based keyword detection
2. TF-IDF feature extraction
3. Isolation Forest anomaly detection
"""

from typing import Dict, List

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer


class MLEngine:
    """
    Hybrid compliance risk analysis engine.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")

        self.model = IsolationForest(
            contamination=0.10,
            random_state=42
        )

        self.is_trained = False

        self.risk_keywords = {
            "fraud": 30,
            "fake": 25,
            "forged": 35,
            "forgery": 35,
            "altered": 25,
            "tampered": 35,
            "bribe": 40,
            "bribery": 40,
            "corruption": 40,
            "illegal": 25,
            "money laundering": 45,
            "shell company": 40,
            "offshore": 15,
            "anonymous": 10,
            "crypto": 10,
            "bitcoin": 10,
            "cash": 10,
            "override": 20,
            "manual adjustment": 20,
            "backdated": 35,
            "confidential": 5,
            "urgent": 5,
            "wire transfer": 20,
            "beneficiary": 15,
            "unverified": 20
        }

    # -----------------------------------------------------
    # Model Training
    # -----------------------------------------------------

    def train_baseline(self, standard_texts: List[str]) -> None:
        """
        Train Isolation Forest on trusted documents.
        """

        if len(standard_texts) < 5:
            self.is_trained = False
            return

        X = self.vectorizer.fit_transform(standard_texts)

        self.model.fit(X.toarray())

        self.is_trained = True

    # -----------------------------------------------------
    # Keyword Risk
    # -----------------------------------------------------

    def keyword_score(self, text: str):
        """
        Rule-based keyword scoring.
        """

        score = 0
        matches = []

        lower = text.lower()

        for keyword, weight in self.risk_keywords.items():

            if keyword in lower:
                score += weight
                matches.append(keyword)

        score = min(score, 100)

        return score, matches

    # -----------------------------------------------------
    # ML Risk
    # -----------------------------------------------------

    def anomaly_score(self, text: str):
        """
        Isolation Forest anomaly score.
        Returns a value between 0 and 100.
        """

        if not self.is_trained:
            return 50.0

        X = self.vectorizer.transform([text])

        raw_score = self.model.decision_function(
            X.toarray()
        )[0]

        probability = 1.0 - (
            1.0 /
            (1.0 + np.exp(-raw_score * 10))
        )

        probability = np.clip(probability, 0, 1)

        return round(float(probability * 100), 2)

    # -----------------------------------------------------
    # Final Chunk Analysis
    # -----------------------------------------------------

    def score_chunk(self, chunk: str) -> Dict:
        """
        Analyze a document chunk.
        """

        keyword_score, matches = self.keyword_score(chunk)

        anomaly_score = self.anomaly_score(chunk)

        final_score = (
            keyword_score * 0.70 +
            anomaly_score * 0.30
        )

        final_score = min(round(final_score, 2), 100)

        return {
            "text": chunk,
            "keyword_score": keyword_score,
            "anomaly_score": anomaly_score,
            "risk_score": final_score,
            "matched_keywords": matches,
            "risk_level": self.get_risk_level(final_score)
        }

    # -----------------------------------------------------
    # Whole Document
    # -----------------------------------------------------

    def analyze_document(self, chunks: List[str]) -> List[Dict]:
        """
        Analyze every chunk.
        """

        if len(chunks) >= 5:
            self.train_baseline(chunks)

        return [
            self.score_chunk(chunk)
            for chunk in chunks
        ]

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    def overall_document_score(
        self,
        results: List[Dict]
    ) -> Dict:

        if not results:
            return {
                "average_score": 0,
                "maximum_score": 0,
                "overall_risk": "Low"
            }

        scores = [
            item["risk_score"]
            for item in results
        ]

        average = float(np.mean(scores))

        maximum = float(np.max(scores))

        return {
            "average_score": round(average, 2),
            "maximum_score": round(maximum, 2),
            "overall_risk": self.get_risk_level(maximum)
        }

    # -----------------------------------------------------
    # Risk Labels
    # -----------------------------------------------------

    @staticmethod
    def get_risk_level(score: float) -> str:

        if score >= 70:
            return "High"

        if score >= 40:
            return "Medium"

        return "Low"