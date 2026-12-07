"""Semantic search over the knowledge base (Chroma + Gemini query embeddings)."""

from __future__ import annotations

from backend.rag.ingest import get_collection


class KnowledgeRetriever:
    def __init__(self, embedder=None, collection=None):
        if embedder is None:
            from backend.rag.embeddings import GeminiEmbedder

            embedder = GeminiEmbedder()
        self.embedder = embedder
        self.collection = collection if collection is not None else get_collection()

    @property
    def size(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int = 4, max_distance: float = 0.6) -> list[dict]:
        """Top-k chunks for a query; drops weak matches (cosine distance > max_distance)."""
        if self.size == 0:
            return []
        res = self.collection.query(query_embeddings=[self.embedder.embed_query(query)],
                                    n_results=k)
        hits = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                        res["metadatas"][0], res["distances"][0]):
            if dist > max_distance:
                continue
            hits.append({"id": cid, "text": doc, "title": meta.get("title", ""),
                         "url": meta.get("url", ""), "publisher": meta.get("publisher", ""),
                         "distance": round(float(dist), 3)})
        return hits


def try_load_retriever():
    """Retriever if the index exists and the API key is set, else None."""
    try:
        r = KnowledgeRetriever()
        return r if r.size > 0 else None
    except Exception as exc:  # missing key or index
        print(f"Knowledge base unavailable: {exc}")
        return None
