"""Shared answer path for the evaluation and the API."""
import json
from functools import lru_cache
from pathlib import Path

from app.language import generate, prompt
from guardrails.input_guard import check_input, SUICIDE_SUPPORT, BLOCK
from guardrails.output_guard import clean_output

REFUSAL = "I don't have information about that. Please contact support."
CONFIG = Path("models/support_config.json")


class Assistant:
    def __init__(self, index, config):
        self.index = index
        self.config = config

    def answer(self, question):
        backend = self.config["llm"]
        guard = check_input(question, backend)
        guard.update({"threshold": "skipped", "output_changed": False})
        result = {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": guard}
        if guard["action"] == "support":
            result.update(answer=SUICIDE_SUPPORT, refused=False)
            return result
        if guard["action"] != "allow":
            result["answer"] = BLOCK
            return result
        if guard["injection"]:
            return result
        dense = self.index.dense(question)
        similarity = dense[0][1] if dense else 0.0
        guard["top_similarity"] = float(similarity)
        if similarity < self.config["threshold"]:
            guard["threshold"] = "refuse"
            return result
        guard["threshold"] = "pass"
        method = self.config["retriever"]
        ranks = self.index.rankings(question, dense, self.config["reranker"], method == "cross")
        if not ranks[method]:
            return result
        key = ranks[method][0]
        context = self.index.docs[key]
        message = prompt("rag_answer").replace("{{context}}", context).replace("{{question}}", question)
        raw = self.index.raw[key] if backend == "stub" else generate(message, 96)
        if not raw.strip():
            return result
        clean = clean_output(raw)
        guard["output_changed"] = clean != raw
        result.update(answer=clean, refused=False, sources=[key])
        return result


@lru_cache(maxsize=1)
def load_assistant():
    from app.retrieval import Index
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    return Assistant(Index(config["embedding"]), config)


def answer(question):
    return load_assistant().answer(question)
