"""Evaluate the support assistant and write the report and reproducible decisions."""
import argparse

from src.support_eval import evaluate
from src.support_report import write_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", choices=("minilm", "tfidf"), default="minilm")
    parser.add_argument("--llm", choices=("qwen", "stub"), default="qwen")
    parser.add_argument("--judge", choices=("qwen", "stub"))
    parser.add_argument("--reranker", choices=("cross", "hybrid"), default="cross")
    args = parser.parse_args()
    results = evaluate(args.embedding, args.llm, args.reranker, args.judge or args.llm)
    write_report(results)
