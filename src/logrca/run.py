"""Run an e2e V3 analysis without collecting cluster data."""

import argparse
import json
import time
from pathlib import Path

from logrca.e2e import analyze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        start = time.perf_counter()
        document = json.loads(args.input.read_text(encoding="utf-8-sig"))
        result = analyze(document)
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 3)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    except (ValueError, OSError, TypeError, AttributeError) as exc:
        parser.exit(2, f"logrca: {exc}\n")


if __name__ == "__main__":
    main()
