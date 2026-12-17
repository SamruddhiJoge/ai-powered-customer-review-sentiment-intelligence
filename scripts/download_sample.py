"""Download a sample of Amazon Reviews 2023 (Electronics) from Hugging Face.

Streams the file and stops after N_REVIEWS lines, so the full
multi-GB file is never downloaded.
"""
import csv
import json
import sys
from pathlib import Path

import requests

URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/Electronics.jsonl"
)
N_REVIEWS = 50_000

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "raw"
JSONL_PATH = OUT_DIR / "electronics_reviews_sample.jsonl"
CSV_PATH = OUT_DIR / "electronics_reviews_sample.csv"

FIELDS = [
    "rating",
    "title",
    "text",
    "asin",
    "parent_asin",
    "user_id",
    "timestamp",
    "helpful_vote",
    "verified_purchase",
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Connecting to Amazon Reviews 2023 (Hugging Face)...")

    count = 0
    try:
        with requests.get(URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(JSONL_PATH, "w", encoding="utf-8") as jf, open(
                CSV_PATH, "w", encoding="utf-8", newline=""
            ) as cf:
                writer = csv.DictWriter(cf, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()

                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    jf.write(json.dumps(record, ensure_ascii=False) + "\n")
                    writer.writerow({k: record.get(k) for k in FIELDS})
                    count += 1

                    if count % 10_000 == 0:
                        print(f"  {count:,} reviews saved...")
                    if count >= N_REVIEWS:
                        break
    except requests.exceptions.RequestException as exc:
        print(f"\nDownload failed: {exc}")
        print("Check your internet connection and try again.")
        sys.exit(1)

    print(f"\nDone. Saved {count:,} reviews to:")
    print(f"  {JSONL_PATH}")
    print(f"  {CSV_PATH}")


if __name__ == "__main__":
    main()
