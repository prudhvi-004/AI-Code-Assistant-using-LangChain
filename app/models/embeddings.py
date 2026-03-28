"""
Custom LangChain Embeddings using microsoft/codebert-base.
CodeBERT understands code tokens far better than generic text embeddings.
"""

from __future__ import annotations

import torch
import numpy as np
from typing import List

from transformers import AutoTokenizer, AutoModel
from langchain_core.embeddings import Embeddings

from app.config.settings import CODEBERT_MODEL, EMBEDDING_DEVICE


class CodeBERTEmbeddings(Embeddings):
    """
    LangChain-compatible embeddings using CodeBERT.
    Mean-pools the last hidden state to produce a single 768-d vector.
    """

    def __init__(
        self,
        model_name: str = CODEBERT_MODEL,
        device: str = EMBEDDING_DEVICE,
    ) -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    # ── internal helper ───────────────────────────────────────────────────────
    def _encode(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                output = self.model(**encoded)

            # mean-pool over token dimension → (1, 768)
            embedding = output.last_hidden_state.mean(dim=1).squeeze()
            vectors.append(embedding.cpu().numpy().tolist())

        return vectors

    # ── LangChain interface ───────────────────────────────────────────────────
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0]
