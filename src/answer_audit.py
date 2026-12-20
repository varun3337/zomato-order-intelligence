"""Distinguish retrieval, generation and judge errors in an existing support run."""


def unknown_only(text):
    reply = text.casefold().strip().replace("’", "'").rstrip(".!? ")
    return reply in {"i don't know", "i do not know"}


def diagnostics(results):
    retrieval = results["retrieval"]
    rows = retrieval["golden"]
    method = retrieval["winner"]
    first = [n for n, g in enumerate(rows, 1) if g["ranks"][method] == 1]
    blanks = [n for n, g in enumerate(rows, 1) if unknown_only(g["response"]["answer"])]
    correct_source = [n for n in blanks if rows[n-1]["response"]["sources"]
                      == [rows[n-1]["expected_doc_id"]]]
    return {
        "first": first,
        "blanks": blanks,
        "correct_source": correct_source,
        "admitted": sum(g["similarity"] >= retrieval["threshold"] for g in rows),
        "model_judgements": sum(g["judge_source"] == "qwen" for g in rows),
        "overlap_judgements": sum(g["judge_source"].startswith("stub") for g in rows),
    }


def numbers(ids):
    return ", ".join(map(str, ids)) or "none"


def audit_text(results):
    rows = results["retrieval"]["golden"]
    stats = diagnostics(results)
    total = len(rows)
    paragraphs = [
        "### Where answers were lost",
        f"The similarity gate admitted {stats['admitted']} of {total} questions. "
        f"The expected policy ranked first for {len(stats['first'])} of {total}. "
        "Only the first policy reaches the answer prompt. A top-three hit can therefore "
        "leave the generator without the policy it needs.",
        f"On {len(stats['blanks'])} questions the entire reply was a variant of “I don't know” "
        f"(question numbers {numbers(stats['blanks'])}). The assistant received the correct "
        f"source for {len(stats['correct_source'])} of those replies "
        f"(question numbers {numbers(stats['correct_source'])}). "
        "These replies are distinct from a refusal produced by the similarity gate.",
        f"The five means combine {stats['model_judgements']} model judgements and "
        f"{stats['overlap_judgements']} overlap judgements. "
        "Word overlap can undervalue a concise answer, while a model can reward a fluent "
        "answer that contradicts the policy."
    ]
    # Pair each unexpected source with the reference that only the judge saw.
    for n, row in enumerate(rows, 1):
        sources = row["response"]["sources"]
        if not sources or sources[0] == row["expected_doc_id"]:
            continue
        score = row["judge"]["accuracy"]["score"]
        paragraphs.append(
            f"**Question {n}.** The assistant received {sources[0]}. "
            f"The expected policy {row['expected_doc_id']} ranked "
            f"{row['ranks'][results['retrieval']['winner']] or 'outside the top ten'}. "
            f"Reference policy — {row['reference']} The judge gave {score}/5 for accuracy."
        )
    return "\n\n".join(paragraphs)
