"""Chunking strategies.

recursive: LangChain RecursiveCharacterTextSplitter (markdown-aware separators), fixed size + overlap.
semantic:  split into sentences, embed them, and cut where the cosine distance between neighbouring
           sentences is in the top (100 - percentile)% — i.e. where the topic shifts. Bounded by
           min/max sizes so a single long run does not become one giant chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from app.embeddings import embed_documents
from app.ingest.parsers import ParsedDoc


@dataclass
class Chunk:
    ord: int
    content: str
    start: int
    section: str | None
    page: int | None

    def embedding_text(self, filename: str) -> str:
        # Contextual chunk header: the embedding sees where the chunk lives, the LLM sees raw text.
        head = filename + (f" > {self.section}" if self.section else "")
        return f"{head}\n{self.content}"


def _finish(doc: ParsedDoc, pieces: list[tuple[str, int]]) -> list[Chunk]:
    out = []
    for i, (text, start) in enumerate(p for p in pieces if p[0].strip()):
        out.append(Chunk(ord=i, content=text.strip(), start=start, section=doc.section_at(start),
                         page=doc.page_at(start)))
    return out


def recursive_chunks(doc: ParsedDoc, chunk_size: int = 1000, overlap: int = 150) -> list[Chunk]:
    if doc.kind in ("markdown", "html"):
        splitter = RecursiveCharacterTextSplitter.from_language(
            Language.MARKDOWN, chunk_size=chunk_size, chunk_overlap=overlap, add_start_index=True
        )
    else:
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap,
                                                  add_start_index=True)
    docs = splitter.create_documents([doc.text])
    return _finish(doc, [(d.page_content, d.metadata["start_index"]) for d in docs])


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")


def split_sentences(text: str) -> list[tuple[str, int]]:
    out, pos = [], 0
    for m in _SENT.finditer(text):
        if text[pos:m.start()].strip():
            out.append((text[pos:m.start()], pos))
        pos = m.end()
    if text[pos:].strip():
        out.append((text[pos:], pos))
    return out


async def semantic_chunks(doc: ParsedDoc, max_size: int = 1500, min_size: int = 200,
                          percentile: float = 85.0) -> list[Chunk]:
    sents = split_sentences(doc.text)
    if len(sents) <= 2:
        return _finish(doc, [(doc.text, 0)])
    vecs = np.array(await embed_documents([s for s, _ in sents]), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    dist = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)  # distance between sentence i and i+1
    threshold = float(np.percentile(dist, percentile))

    pieces: list[tuple[str, int]] = []
    cur_start, cur_end = sents[0][1], sents[0][1] + len(sents[0][0])
    for i in range(1, len(sents)):
        s, start = sents[i]
        cur_len = cur_end - cur_start
        topic_shift = dist[i - 1] >= threshold and cur_len >= min_size
        if topic_shift or cur_len + len(s) > max_size:
            pieces.append((doc.text[cur_start:cur_end], cur_start))
            cur_start = start
        cur_end = start + len(s)
    pieces.append((doc.text[cur_start:cur_end], cur_start))
    return _finish(doc, pieces)


async def chunk(doc: ParsedDoc, strategy: str, chunk_size: int, overlap: int) -> list[Chunk]:
    if strategy == "semantic":
        return await semantic_chunks(doc, max_size=int(chunk_size * 1.5))
    return recursive_chunks(doc, chunk_size, overlap)
