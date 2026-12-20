"""Local cosine index, lexical retrieval, reciprocal rank fusion and reranking."""
import json
import re
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from app.language import MINILM, CROSS, SEED

METHODS = ("dense", "bm25", "rrf", "cross")
FILTER_QUERY = "When will I receive a refund for cancelling my order?"


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def split_text(text, limit=300):
    """Recursively split at the last word boundary, then at the character limit."""
    if len(text) <= limit:
        return [text]
    cut = text.rfind(" ", 0, limit + 1)
    if cut <= 0:
        cut = limit
    return [text[:cut]] + split_text(text[cut:].lstrip(), limit)


def policies():
    rows = json.loads(Path("data/help_center.json").read_text(encoding="utf-8"))
    result = {row["doc_id"]: row["text"] for row in rows}
    assert len(rows) == len(result) == 18
    return result


def rrf(dense, lexical, k=60):
    totals = {}
    for ranking in (dense, lexical):
        for rank, key in enumerate(ranking[:10], start=1):
            totals[key] = totals.get(key, 0.0) + 1 / (k + rank)
    return sorted(totals, key=lambda key: (-totals[key], key))[:10]


class Index:
    def __init__(self, embedding="minilm", rebuild=False):
        assert embedding in {"minilm", "tfidf"}
        self.embedding = embedding
        self.raw = policies()
        self.ids = list(self.raw)
        self.docs = {key: f"{key}: {text}" for key, text in self.raw.items()}
        documents = list(self.docs.values())
        for text in [*self.raw.values(), *documents]:
            assert split_text(text) == [text]
        self.bm25 = BM25Okapi([tokens(text) for text in documents])
        self.cross = None
        if embedding == "minilm":
            from sentence_transformers import SentenceTransformer
            from transformers import set_seed
            set_seed(SEED)
            self.encoder = SentenceTransformer(MINILM, device="cpu")
            self.dim = 384
            assert self.encoder.get_sentence_embedding_dimension() == self.dim
        else:
            self.encoder = TfidfVectorizer(token_pattern=r"(?u)\b[a-z0-9]+\b").fit(documents)
            self.dim = len(self.encoder.vocabulary_)

        client = chromadb.PersistentClient(
            path="chroma_store", settings=Settings(anonymized_telemetry=False)
        )
        self.client = client
        name = f"help_{embedding}"
        if rebuild:
            vectors = self.encode(documents)
            self.check_vectors(vectors)
            if name in [c.name for c in client.list_collections()]:
                client.delete_collection(name)
            self.store = client.create_collection(
                name=name, metadata={"hnsw:space": "cosine"}, embedding_function=None
            )
            self.store.add(ids=self.ids, documents=documents, embeddings=vectors.tolist(),
                           metadatas=[{"category": key.split("-")[1]} for key in self.ids])
        else:
            self.store = client.get_collection(name=name, embedding_function=None)
        assert self.store.metadata["hnsw:space"] == "cosine"
        assert self.store.count() == len(self.ids)
        stored = self.store.get(include=["documents", "embeddings", "metadatas"])
        assert dict(zip(stored["ids"], stored["documents"])) == self.docs
        for key, meta in zip(stored["ids"], stored["metadatas"]):
            assert meta["category"] == key.split("-")[1]
        self.norm_error = self.check_vectors(np.asarray(stored["embeddings"]))

    def encode(self, texts):
        if self.embedding == "tfidf":
            return self.encoder.transform(texts).toarray().astype(np.float32)
        return self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def check_vectors(self, vectors):
        assert vectors.shape == (len(self.ids), self.dim)
        error = float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1)))
        assert error <= 1e-6
        return error

    def dense(self, question, category=None):
        vector = self.encode([question])[0]
        assert vector.shape == (self.dim,)
        length = np.linalg.norm(vector)
        if length == 0:  # An out-of-vocabulary TF-IDF query has no direction.
            return []
        assert abs(length - 1) <= 1e-6
        where = {"category": category} if category else None
        count = sum(key.split("-")[1] == category for key in self.ids) if category else len(self.ids)
        if count == 0:
            return []
        rows = self.store.query(query_embeddings=[vector.tolist()], where=where,
                                n_results=count, include=["distances"])
        pairs = [(key, 1 - float(distance)) for key, distance in
                 zip(rows["ids"][0], rows["distances"][0])]
        return sorted(pairs, key=lambda row: (-row[1], row[0]))[:10]

    def inspect(self):
        restricted = self.dense(FILTER_QUERY, "RF")
        assert len(restricted) == 3 and all(key.startswith("ZPOL-RF-") for key, _ in restricted)
        return {"count": self.store.count(), "dimension": self.dim, "norm_error": self.norm_error,
                "raw_max": max(map(len, self.raw.values())),
                "indexed_max": max(map(len, self.docs.values())),
                "raw_chunks": sum(len(split_text(t)) for t in self.raw.values()),
                "indexed_chunks": sum(len(split_text(t)) for t in self.docs.values()),
                "query": FILTER_QUERY, "refunds": restricted}

    def lexical(self, question):
        scores = self.bm25.get_scores(tokens(question))
        hits = [(key, score) for key, score in zip(self.ids, scores) if score > 0]
        return [key for key, _ in sorted(hits, key=lambda row: (-row[1], row[0]))[:10]]

    def rerank(self, question, candidates, mode):
        if mode == "hybrid" or not candidates:
            return list(candidates)
        if self.cross is None:
            from sentence_transformers import CrossEncoder
            from transformers import set_seed
            set_seed(SEED)
            self.cross = CrossEncoder(CROSS, device="cpu")
        pairs = [(question, self.docs[key]) for key in candidates]
        scores = self.cross.predict(pairs, show_progress_bar=False)
        return [key for key, _ in sorted(zip(candidates, scores), key=lambda x: (-x[1], x[0]))]

    def rankings(self, question, dense, reranker, need_cross=True):
        dense_ids = [key for key, _ in dense]
        lexical = self.lexical(question)
        hybrid = rrf(dense_ids, lexical)
        result = {"dense": dense_ids, "bm25": lexical, "rrf": hybrid}
        if need_cross:
            result["cross"] = self.rerank(question, hybrid, reranker)
        return result
