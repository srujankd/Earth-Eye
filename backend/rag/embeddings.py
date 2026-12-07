"""Gemini text embeddings (google-genai SDK), batched with simple retry."""

from __future__ import annotations

import os
import time

from backend import config


class GeminiEmbedder:
    """Embeds documents and queries with gemini-embedding-001.

    Documents and queries use different task types, which Gemini supports to
    improve retrieval quality.
    """

    def __init__(self, model: str = config.EMBED_MODEL, dim: int = config.EMBED_DIM,
                 client=None):
        from google import genai

        self.model = model
        self.dim = dim
        self.client = client or genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        out: list[list[float]] = []
        for i in range(0, len(texts), 50):
            batch = texts[i:i + 50]
            for attempt in range(5):
                try:
                    resp = self.client.models.embed_content(
                        model=self.model, contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type,
                                                        output_dimensionality=self.dim))
                    out.extend(e.values for e in resp.embeddings)
                    break
                except Exception as exc:  # rate limits on the free tier
                    if attempt == 4:
                        raise
                    wait = 2 ** attempt * 5
                    print(f"  embedding retry in {wait}s ({type(exc).__name__}: {str(exc)[:70]})")
                    time.sleep(wait)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]
