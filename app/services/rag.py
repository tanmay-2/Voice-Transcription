from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from pathlib import Path

import numpy as np

from app.config import Settings
from app.schemas.transcription import RagMatch, TranscriptSegment

logger = logging.getLogger(__name__)

_LOCAL_DIM = 256


def _hash_embed(text: str, dim: int = _LOCAL_DIM) -> list[float]:
    """Deterministic lightweight char/word n-gram projection for zero-dependency local RAG."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
        for i in range(max(0, len(tok) - 2)):
            tri = tok[i : i + 3]
            tri_digest = hashlib.blake2b(tri.encode("utf-8"), digest_size=4).digest()
            tri_idx = int.from_bytes(tri_digest, "little") % dim
            vec[tri_idx] += 0.5
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


class TranscriptRAGService:
    """Indexes transcript segments and serves semantic search (Qdrant on GPU server or local JSON store)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embedder = None
        self._qdrant = None
        self._index_file: Path = settings.data_dir / "rag_index.json"
        self._docs: list[dict] = []
        self._init_backend()

    def _init_backend(self) -> None:
        if self.settings.rag_backend == "qdrant":
            try:
                from qdrant_client import QdrantClient
                from qdrant_client.models import Distance, VectorParams
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self.settings.embedding_model)
                dim = self._embedder.get_sentence_embedding_dimension()
                self._qdrant = QdrantClient(url=self.settings.qdrant_url)
                collections = {c.name for c in self._qdrant.get_collections().collections}
                if self.settings.qdrant_collection not in collections:
                    self._qdrant.create_collection(
                        collection_name=self.settings.qdrant_collection,
                        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                    )
                logger.info("Connected RAG backend to Qdrant (%s)", self.settings.qdrant_url)
                return
            except Exception as exc:
                logger.warning("Qdrant/SentenceTransformer unavailable (%s); falling back to local RAG store", exc)
                self._qdrant = None
                self._embedder = None

        self._load_local_store()

    def _load_local_store(self) -> None:
        if self._index_file.exists():
            try:
                self._docs = json.loads(self._index_file.read_text(encoding="utf-8"))
            except Exception:
                self._docs = []

    def _save_local_store(self) -> None:
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._index_file.write_text(json.dumps(self._docs, ensure_ascii=False), encoding="utf-8")

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self._embedder is not None:
            vectors = self._embedder.encode(texts, normalize_embeddings=True)
            return [v.tolist() for v in vectors]
        return [_hash_embed(t) for t in texts]

    def index_segments(self, file_name: str, segments: list[TranscriptSegment]) -> int:
        """Index transcript segments (grouped into ~3-segment chunks) for retrieval."""
        if not segments:
            return 0

        chunks: list[dict] = []
        window = 3
        for i in range(0, len(segments), window):
            group = segments[i : i + window]
            text = " ".join(s.text for s in group).strip()
            if not text:
                continue
            speakers = [s.speaker for s in group if s.speaker]
            chunks.append(
                {
                    "docId": str(uuid.uuid4()),
                    "fileName": file_name,
                    "start": group[0].start,
                    "end": group[-1].end,
                    "speaker": speakers[0] if speakers else None,
                    "text": text,
                }
            )

        if not chunks:
            return 0

        vectors = self._embed_texts([c["text"] for c in chunks])

        if self._qdrant is not None:
            from qdrant_client.models import PointStruct

            points = [
                PointStruct(id=c["docId"], vector=vec, payload=c)
                for c, vec in zip(chunks, vectors, strict=True)
            ]
            self._qdrant.upsert(collection_name=self.settings.qdrant_collection, points=points)
            return len(chunks)

        for c, vec in zip(chunks, vectors, strict=True):
            c["vector"] = vec
            self._docs.append(c)
        self._save_local_store()
        return len(chunks)

    def search(self, query: str, top_k: int = 5, file_name: str | None = None) -> list[RagMatch]:
        q_vec = self._embed_texts([query])[0]

        if self._qdrant is not None:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            q_filter = (
                Filter(must=[FieldCondition(key="fileName", match=MatchValue(value=file_name))])
                if file_name
                else None
            )
            hits = self._qdrant.search(
                collection_name=self.settings.qdrant_collection,
                query_vector=q_vec,
                query_filter=q_filter,
                limit=top_k,
            )
            return [
                RagMatch(
                    docId=str(h.payload["docId"]),
                    fileName=str(h.payload["fileName"]),
                    start=float(h.payload["start"]),
                    end=float(h.payload["end"]),
                    speaker=h.payload.get("speaker"),
                    text=str(h.payload["text"]),
                    score=round(float(h.score), 4),
                )
                for h in hits
            ]

        q_arr = np.asarray(q_vec, dtype=np.float32)
        q_tokens = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
        scored: list[tuple[float, dict]] = []
        for doc in self._docs:
            if file_name and doc.get("fileName") != file_name:
                continue
            d_arr = np.asarray(doc["vector"], dtype=np.float32)
            cosine = float(np.dot(q_arr, d_arr))
            doc_tokens = set(re.findall(r"[a-zA-Z0-9]+", doc["text"].lower()))
            lexical = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            score = 0.7 * cosine + 0.3 * lexical
            scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RagMatch(
                docId=doc["docId"],
                fileName=doc["fileName"],
                start=float(doc["start"]),
                end=float(doc["end"]),
                speaker=doc.get("speaker"),
                text=doc["text"],
                score=round(float(score), 4),
            )
            for score, doc in scored[:top_k]
        ]
