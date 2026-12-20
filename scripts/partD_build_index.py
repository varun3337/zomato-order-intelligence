"""Rebuild the local Chroma collection from the 18 supplied policies."""
import argparse
import json

from app.retrieval import Index

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", choices=["minilm", "tfidf"], default="minilm")
    args = parser.parse_args()
    info = Index(args.embedding, rebuild=True).inspect()
    print(json.dumps(info, indent=2))
    print(f"Index ready | {args.embedding} | {info['count']} documents | "
          f"{info['dimension']} dimensions | cosine")
