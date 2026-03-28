"""
Custom LangChain Embeddings using microsoft/codebert-base.
Optimized version with batching + normalization.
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
    Uses mean pooling + normalization.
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

    # ── internal helper ─────────────────────────────────────
    def _encode(self, texts: List[str]) -> List[List[float]]:
        # Batch tokenize (FAST)
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )

        # Move tensors to device
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)

        # Mean pooling
        embeddings = outputs.last_hidden_state.mean(dim=1)

        # Normalize (IMPORTANT for FAISS similarity)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy().tolist()

    # ── LangChain interface ────────────────────────────────
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0]