"""Run the end-to-end service verification and regenerate the Part E evidence."""
import argparse
import os

from src.release_run import release

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stub", action="store_true", help="Use the deterministic Part D LLM fallback")
    args = parser.parse_args()
    if args.stub:
        os.environ["ZOMATO_LLM_STUB"] = "1"
    release()
