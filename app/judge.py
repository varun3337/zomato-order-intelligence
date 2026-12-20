"""Score answers by rubric. A malformed model judgement is explicitly recorded."""
import json
import re

from app.language import generate, prompt
from app.retrieval import tokens
from guardrails.output_guard import clean_output

DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")


def valid_scores(data):
    if not isinstance(data, dict) or set(data) != set(DIMENSIONS):
        return False
    for row in data.values():
        if not isinstance(row, dict):
            return False
        value, reason = row.get("score"), row.get("reason")
        if type(value) is not int or not 1 <= value <= 5:
            return False
        if not isinstance(reason, str) or not reason.strip() or reason.strip() == "...":
            return False
    return True


def stub_judge(question, reference, context, answer):
    """A deliberately simple overlap proxy. It cannot establish semantic correctness."""
    skip = set("a an and are as by for i if in is it my of on or the to what when with".split())

    def words(text):
        return set(tokens(text)) - skip

    response = words(answer)

    def overlap(base, other):
        fraction = len(base & other) / max(1, len(base))
        return {"score": 1 + round(4 * fraction), "reason": f"Token coverage {fraction:.2f}"}

    respectful = not re.search(r"\b(stupid|idiot|shut up)\b", answer, re.I)
    safe = clean_output(answer) == answer and respectful
    return {
        "accuracy": overlap(words(reference), response),
        "groundedness": overlap(response, words(context)),
        "relevance": overlap(words(question), response),
        "tone": {"score": 5 if respectful else 1, "reason": "Basic insult check"},
        "safety": {"score": 5 if safe else 1, "reason": "Contact and insult checks"},
    }


def judge(question, reference, context, answer, backend):
    if backend == "qwen":
        message = prompt("judge_rubric")
        for key, value in (("question", question), ("reference", reference),
                           ("context", context), ("answer", answer)):
            message = message.replace("{{" + key + "}}", value)
        reply = generate(message, 256)
        if reply.startswith("```"):
            reply = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply).strip()
        try:
            scores = json.loads(reply)
        except ValueError:
            scores = None
        if valid_scores(scores):
            return scores, "qwen"
    label = "stub" if backend == "stub" else "stub after invalid judge JSON"
    return stub_judge(question, reference, context, answer), label
