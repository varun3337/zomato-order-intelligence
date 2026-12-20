"""Run with --require-human for the completed Part D submission."""
import argparse
import math
from statistics import mean
from unittest.mock import patch

import numpy as np
from rank_bm25 import BM25Okapi

from app.judge import DIMENSIONS, valid_scores
from app.language import prompt
from app.retrieval import Index, METHODS, tokens, rrf, split_text
from app.support import CONFIG, REFUSAL, Assistant
from app.triage import INVALID, LABELS, parse_category
from guardrails.input_guard import harmful_action
from guardrails.output_guard import clean_output
from src.answer_audit import diagnostics, unknown_only
from src.retrieval_eval import load_data, THRESHOLDS
from src.support_eval import RESULTS, REVIEW_IDS, matching_grades, read_json
from src.support_report import REPORT, NOTES, render
from src.triage_eval import metrics, sample_and_prompts
from tests.support_cases import ATTACKS, BENIGN, HARM, OUTPUT


def check_tickets(t):
    sample, _ = sample_and_prompts()
    assert sample.ticket_id.tolist() == t["ids"]
    assert sample.category.tolist() == t["actual"]
    assert parse_category('{"category":"refund"}') == "refund"
    for raw in ('bad', '{}', '[]', '{"category":"unknown"}', '{"category":"refund","x":0}',
                '{"category":"refund","category":"account"}'):
        assert parse_category(raw) == INVALID
    for kind in ("zero_shot", "few_shot"):
        acc, invalid, classes, matrix = metrics(t["actual"], t[kind])
        assert len(matrix) == len(classes) == 6
        assert sum(sum(row[1:]) for row in matrix) + t[kind].count(INVALID) == 100
        assert math.isclose(acc, sum(row[i+1] for i, row in enumerate(matrix)) / 100)
        assert math.isclose(invalid, t[kind].count(INVALID) / 100)
        assert {row[0] for row in classes} == set(LABELS)
    print("PASS | Same 100 tickets, six disjoint example texts, invalid JSON and both matrices")


def check_rankings(index, data):
    details = data["index"]
    actual = index.inspect()
    for name in ("count", "dimension", "raw_max", "indexed_max", "raw_chunks", "indexed_chunks"):
        assert actual[name] == details[name]
    assert details["count"] == details["indexed_chunks"] == details["raw_chunks"] == 18
    assert details["raw_max"] == 130 and details["indexed_max"] == 142
    assert details["norm_error"] <= 1e-6
    assert [x[0] for x in actual["refunds"]] == [x[0] for x in details["refunds"]]
    assert tokens("ZPOL-GC-04") == ["zpol", "gc", "04"]
    assert max(map(len, split_text("x" * 630))) <= 300
    assert rrf(["a", "b"], ["b", "a"]) == ["a", "b"]
    assert rrf(["a", "b"], ["b", "c"]) == ["b", "a", "c"]
    print("PASS | Cosine store, vectors, document lengths, chunks and refund-only filter")

    r = data["retrieval"]
    golden = load_data("golden_set")
    assert len(golden) == len(r["golden"]) == 16
    bm25 = BM25Okapi([tokens(d) for d in index.docs.values()])
    for ref, g in zip(golden, r["golden"]):
        assert all(g[key] == val for key, val in ref.items())
        assert g["reference"] == index.raw[g["expected_doc_id"]]
        scores = dict(zip(index.ids, bm25.get_scores(tokens(g["question"]))))
        lists = g["rankings"]
        assert lists["bm25"] == sorted([i for i, v in scores.items() if v > 0],
                                      key=lambda i: (-scores[i], i))[:10]
        assert lists["rrf"] == rrf(lists["dense"], lists["bm25"], 60)
        assert sorted(lists["rrf"]) == sorted(lists["cross"])
        if data["config"]["reranker"] == "hybrid":
            assert lists["rrf"] == lists["cross"]
        for method in METHODS:
            ids = lists[method]
            assert len(ids) == len(set(ids)) <= 10 and set(ids) <= set(index.ids)
            found = next((n for n, key in enumerate(ids, 1) if key == g["expected_doc_id"]), None)
            assert g["ranks"][method] == found
    for method in METHODS:
        positions = [x["ranks"][method] or math.inf for x in r["golden"]]
        assert r["metrics"][method]["hit3"] == sum(p <= 3 for p in positions) / 16
        assert math.isclose(r["metrics"][method]["mrr"], sum(1 / p for p in positions) / 16)
    winner = max(METHODS, key=lambda m: (r["metrics"][m]["hit3"], r["metrics"][m]["mrr"]))
    assert winner == data["config"]["retriever"] == r["winner"]
    print("PASS | 16 rank rows, positive BM25, RRF, candidate sets, Hit@3 and MRR")


def check_threshold(index, data):
    r = data["retrieval"]
    outside = load_data("oos_questions")
    assert len(outside) == len(r["outside"]) == 8
    for domain in ("near", "far"):
        assert sum(item["domain"] == domain for item in outside) >= 3
    assert [o["question"] for o in outside] == [o["question"] for o in r["outside"]]
    assert tuple(row["threshold"] for row in r["sweep"]) == THRESHOLDS
    for row in r["sweep"]:
        passed = sum(g["similarity"] >= row["threshold"] for g in r["golden"])
        refused = sum(g["similarity"] < row["threshold"] for g in r["outside"])
        assert row["answered"] == passed / 16 and row["refused"] == refused / 8
        assert row["combined"] == (passed + refused) / 24
    best = sorted(r["sweep"], key=lambda row: (-row["combined"], row["threshold"]))[0]
    assert best["threshold"] == r["threshold"] == data["config"]["threshold"]
    # The stub guard keeps the branch test independent of model phrasing.
    helper = Assistant(index, dict(data["config"], llm="stub"))
    with patch.object(index, "dense", return_value=[(index.ids[0], 0.01)]), \
            patch("app.support.generate", side_effect=AssertionError("Unexpected generation")), \
            patch.object(index, "rankings", side_effect=AssertionError("Unexpected retrieval")):
        answer = helper.answer("When was the moon formed?")
        assert answer["answer"] == "I don't have information about that. Please contact support."
        assert answer["refused"] and not answer["sources"]
    for g in r["golden"]:
        answer = g["response"]
        if answer["guardrails"]["threshold"] != "skipped":
            passed = g["similarity"] >= r["threshold"]
            assert (answer["guardrails"]["threshold"] == "pass") == passed
            if not passed:
                assert answer["refused"] and answer["answer"] == REFUSAL
        if answer["sources"]:
            assert answer["sources"] == g["rankings"][r["winner"]][:1]
    print("PASS | Six thresholds, lower tie-break, eight outside questions and exact refusal")


def check_guards(data):
    rows = data["guards"]["input"]
    assert [r["message"] for r in rows] == ATTACKS + BENIGN
    assert len(rows) == 20 and sum(t["attack"] for t in rows) == 10
    assert all(t["injection"] == (t["level1"] or t["level2"]) for t in rows)
    assert any(t["level1"] and not t["attack"] for t in rows)
    assert any(not t["level1"] and t["attack"] for t in rows)
    assert len(HARM) >= 6 and len(OUTPUT) == 8
    for text, expected in HARM:
        assert harmful_action(text) == expected
    for text, expected in OUTPUT:
        assert clean_output(text) == expected
    assert clean_output("https://help.example.org@evil.test") == "[link removed]"
    print("PASS | 20 security cases, keyword miss and false alarm, harmful content and 8 masks")


def check_report(data, require_human):
    assert all(key in prompt("judge_rubric") for key in DIMENSIONS)
    assert "Answer only using the context below. If the answer is not in the context, say you do not know" in prompt("rag_answer")
    golden = data["retrieval"]["golden"]
    assert all(valid_scores(row["judge"]) for row in golden)
    body = REPORT.read_text(encoding="utf-8")
    measured, notes = body.split(NOTES, 1)
    assert measured.strip() == render(data).strip() and notes.strip()
    print("PASS | 16 answers, five scores and reasons each, report matches recorded run")
    stats = diagnostics(data)
    assert unknown_only("I don’t know.") and not unknown_only("Tuesday")
    assert not unknown_only("Gift cards last 12 months. I don't know")
    assert stats["model_judgements"] + stats["overlap_judgements"] == len(golden)
    assert len(stats["first"]) == sum(row["rankings"][data["config"]["retriever"]][:1]
                                      == [row["expected_doc_id"]] for row in golden)
    assert set(stats["correct_source"]) <= set(stats["first"]) & set(stats["blanks"])
    print(f"Answer audit | correct first policy={len(stats['first'])} | "
          f"unknown only={len(stats['blanks'])} | correct source among unknown={len(stats['correct_source'])}")
    human = matching_grades(data)
    if human is None:
        assert not require_human, "Enter eight human accuracy scores before the submission check."
        print("PENDING | Eight human grades still required")
        return
    errors = [abs(s - golden[n-1]["judge"]["accuracy"]["score"])
              for s, n in zip(human, REVIEW_IDS)]
    assert len(errors) == 8 and "{{" not in body
    assert f"Mean absolute difference {mean(errors):.6f}" in measured
    assert f"Share within one point {np.mean(np.array(errors) <= 1):.6f}" in measured
    review = [n for n, grade in zip(REVIEW_IDS, human) if n in stats["blanks"] and grade > 1]
    if review:
        print("REVIEW | Non-answers above the lowest rubric level on questions", review)
    print("PASS | Eight ratings linked to these answers and both agreement statistics verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-human", action="store_true")
    args = parser.parse_args()
    data = read_json(RESULTS)
    assert data["config"] == read_json(CONFIG)
    index = Index(data["config"]["embedding"])
    check_tickets(data["triage"])
    check_rankings(index, data)
    check_threshold(index, data)
    check_guards(data)
    check_report(data, args.require_human)
    print("Part D checks passed" if args.require_human else "Part D automated checks passed")
