"""Invalid output has its own value and always counts as an error."""
import json
import re

from app.language import generate

LABELS = ("delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account")
INVALID = "invalid"


def stub_ticket(text):
    rules = {
        "refund": r"refund|money back|reimburse",
        "payment_failure": r"debited|deducted|charged|payment|wallet|upi|bank",
        "wrong_item": r"item|different dish|wrong order|bag|someone else|missing|instead",
        "account": r"account|phone|otp|log in|address|profile",
        "food_quality": r"cold|stale|hair|oily|quality|soggy|bad|sour|rotten",
        "delivery_delay": r"late|wait|rider|hour|increas|schedule",
    }
    label = next((name for name, pattern in rules.items()
                  if re.search(pattern, text.casefold())), INVALID)
    return json.dumps({"category": label})


def parse_category(raw):
    try:
        # Preserve repeated keys so a duplicate category is rejected.
        value = json.loads(raw, object_pairs_hook=lambda pairs: ("object", pairs))
    except (ValueError, TypeError):
        return INVALID
    if not isinstance(value, tuple) or len(value[1]) != 1:
        return INVALID
    key, label = value[1][0]
    return label if key == "category" and label in LABELS else INVALID


def classify_ticket(text, prompt, backend="qwen"):
    assert backend in {"qwen", "stub"}
    message = prompt.replace("{{ticket}}", text)
    raw = stub_ticket(text) if backend == "stub" else generate(message, 36)
    return parse_category(raw)
