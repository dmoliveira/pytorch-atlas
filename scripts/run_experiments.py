"""Check each lesson's second Python program with a fresh global namespace."""

import argparse
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", type=Path, help="Write stdout for review to a new JSON file"
    )
    parser.add_argument("lessons", nargs="*", help="Optional lesson IDs")
    args = parser.parse_args()
    course = json.loads((ROOT / "docs/course.json").read_text())
    experiments = {
        lab["id"]: lab["chapter"]["experiment"]["code"]
        for module in course
        for lab in module["lessons"]
    }
    unknown = set(args.lessons) - experiments.keys()
    if unknown:
        parser.error(f"Unknown lessons {sorted(unknown)}")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    results = {}
    for slug in args.lessons or experiments:
        print(f"\n[{slug}]", flush=True)
        code = compile(experiments[slug], f"{slug}_experiment.py", "exec")
        output = io.StringIO()
        with redirect_stdout(output):
            exec(code, {"__name__": "__main__"})
        results[slug] = output.getvalue().strip()
        assert results[slug], slug
        print(results[slug])
    if args.record:
        with args.record.open("x") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(f"\n{len(args.lessons or experiments)} lesson experiments passed")


if __name__ == "__main__":
    main()
