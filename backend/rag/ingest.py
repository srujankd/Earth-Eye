"""Build the Earth Eye knowledge base (RAG index).

Steps: download each source page -> keep its main text -> split into
overlapping chunks -> embed with Gemini -> store in a persistent Chroma
collection.

Run from the repo root:
    python -m backend.rag.ingest            # download (if needed) + index
    python -m backend.rag.ingest --refetch  # re-download every source
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from backend import config

COLLECTION = "heat_knowledge"
CHUNK_CHARS = 1000
OVERLAP_CHARS = 200
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) EarthEye/1.0 "
           "(student project; CIS 4626 Temple University)"}


# --------------------------------------------------------------------------
# Download + clean
# --------------------------------------------------------------------------
def html_to_text(html: str) -> str:
    """Main readable text of a page: <main> if present, without nav/scripts."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    root = soup.find("main") or soup.find("article") or soup.body or soup
    for tag in root(["script", "style", "nav", "header", "footer", "aside", "form",
                     "noscript", "svg", "button"]):
        tag.decompose()
    lines = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th"]):
        txt = " ".join(el.get_text(" ", strip=True).split())
        if len(txt) < 3:
            continue
        if el.name in {"h1", "h2", "h3", "h4"}:
            txt = f"\n## {txt}"
        elif el.name == "li":
            txt = f"- {txt}"
        if not lines or lines[-1] != txt:
            lines.append(txt)
    return "\n".join(lines).strip()


def fetch_source(src: dict, refetch: bool = False) -> Path | None:
    import requests

    out = config.RAG_DOCS_DIR / f"{src['id']}.txt"
    if out.exists() and not refetch:
        return out
    try:
        r = requests.get(src["url"], headers=HEADERS, timeout=30)
        r.raise_for_status()
    except Exception as exc:
        print(f"  ! could not download {src['url']}: {exc}")
        return out if out.exists() else None
    body = html_to_text(r.text)
    if len(body) < 300:
        print(f"  ! very little text extracted from {src['url']} ({len(body)} chars)")
    header = (f"TITLE: {src['title']}\nPUBLISHER: {src['publisher']}\nURL: {src['url']}\n\n")
    out.write_text(header + body, encoding="utf-8")
    print(f"  saved {out.name} ({len(body):,} chars)")
    return out


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
def read_document(path: Path) -> dict:
    """Return {'title', 'url', 'publisher', 'text'} for a .txt/.md/.pdf file."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        return {"title": path.stem.replace("_", " "), "url": "", "publisher": "", "text": text}
    raw = path.read_text(encoding="utf-8")
    meta = dict(re.findall(r"^(TITLE|URL|PUBLISHER): (.*)$", raw[:600], flags=re.M))
    body = re.sub(r"\A(?:(?:TITLE|URL|PUBLISHER): .*\n)+\n?", "", raw)
    return {"title": meta.get("TITLE", path.stem.replace("_", " ")),
            "url": meta.get("URL", ""), "publisher": meta.get("PUBLISHER", ""), "text": body}


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Split on paragraph/line boundaries into ~size-char chunks with overlap.

    Each chunk keeps the most recent section heading so it makes sense alone.
    """
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks: list[str] = []
    cur, heading = "", ""
    for p in paras:
        if p.startswith("## "):
            heading = p[3:]
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur.strip())
            tail = cur[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            prefix = f"[{heading}] " if heading and not tail.startswith("##") else ""
            cur = prefix + tail
        while len(p) > size:  # very long paragraph: hard split
            chunks.append((cur + " " + p[:size]).strip())
            p, cur = p[size - overlap:], ""
        cur = (cur + "\n" + p).strip()
    if cur.strip():
        chunks.append(cur.strip())
    return [c for c in chunks if len(c) > 80]


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------
def get_collection(reset: bool = False):
    import chromadb

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index(embedder=None, refetch: bool = False, sources_path=config.RAG_SOURCES_PATH):
    sources = json.loads(Path(sources_path).read_text())["sources"]
    print(f"Downloading {len(sources)} sources ...")
    for s in sources:
        fetch_source(s, refetch=refetch)

    docs = sorted(p for p in config.RAG_DOCS_DIR.iterdir()
                  if p.suffix.lower() in {".txt", ".md", ".pdf"})
    ids, texts, metas = [], [], []
    for path in docs:
        d = read_document(path)
        for i, ch in enumerate(chunk_text(d["text"])):
            ids.append(f"{path.stem}::{i}")
            texts.append(ch)
            metas.append({"doc": path.stem, "title": d["title"], "url": d["url"],
                          "publisher": d["publisher"], "chunk": i})
    print(f"Chunked {len(docs)} documents into {len(texts)} chunks; embedding ...")

    if embedder is None:
        from backend.rag.embeddings import GeminiEmbedder

        embedder = GeminiEmbedder()
    vectors = embedder.embed_documents(texts)
    col = get_collection(reset=True)
    for i in range(0, len(ids), 200):
        col.add(ids=ids[i:i + 200], documents=texts[i:i + 200],
                embeddings=vectors[i:i + 200], metadatas=metas[i:i + 200])
    print(f"Indexed {col.count()} chunks in {config.CHROMA_DIR}")
    return col.count()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refetch", action="store_true", help="re-download every source")
    args = ap.parse_args()
    build_index(refetch=args.refetch)


if __name__ == "__main__":
    main()
