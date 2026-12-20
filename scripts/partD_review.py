"""Show eight answers without judge scores, then accept real human ratings."""
import argparse

from src.support_eval import (HUMAN, RESULTS, REVIEW_IDS, fingerprint, matching_grades,
                              read_json, review_items, write_json)
from src.support_report import write_report


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--show", action="store_true")
    mode.add_argument("--interactive", action="store_true")
    mode.add_argument("--scores", nargs=8, type=int, choices=range(1, 6))
    mode.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    results = read_json(RESULTS)
    if args.show or args.interactive:
        scores = []
        print("Grade the assistant reply against the policy. A missing or wrong answer is 1.")
        print("Use 2 for major errors, 3 for partial credit, 4 for a small omission, 5 for complete accuracy.")
        for row in review_items(results):
            print(f"\nQuestion {row['id']} — {row['question']}")
            print("Correct policy —", row["reference"])
            print("Assistant —", row["answer"])
            if args.interactive:
                score = input("Your accuracy score (1 to 5) ").strip()
                while score not in {"1", "2", "3", "4", "5"}:
                    score = input("Enter one integer from 1 to 5 ").strip()
                scores.append(int(score))
        if args.show:
            return
        args.scores = scores
    if args.scores:
        write_json(HUMAN, {"review_sha256": fingerprint(results),
                           "ids": REVIEW_IDS, "scores": args.scores})
    if matching_grades(results) is None:
        raise SystemExit("Review the current answers first. Their human scores are missing or stale.")
    write_report(results)


if __name__ == "__main__":
    main()
