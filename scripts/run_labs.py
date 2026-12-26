"""Execute each Python lab in its own process. No remote datasets or weights."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mac", action="store_true", help="Include Core ML on Apple silicon"
    )
    parser.add_argument(
        "--core", action="store_true", help="Skip optional dependencies"
    )
    parser.add_argument(
        "--record", type=Path, help="Write stdout for review to a new JSON file"
    )
    parser.add_argument(
        "slugs", nargs="*", help="Restrict execution to these lesson IDs"
    )
    args = parser.parse_args()
    course = json.loads((ROOT / "docs/course.json").read_text())
    entries = {lab["id"]: lab for m in course for lab in m["lessons"]}
    unknown = set(args.slugs) - entries.keys()
    if unknown:
        parser.error(f"Unknown lesson IDs {unknown}")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        MPLBACKEND="Agg",
    )
    results = {}
    with TemporaryDirectory() as directory:
        for slug, lesson in entries.items():
            if args.slugs and slug not in args.slugs:
                continue
            if slug == "coreml" and not args.mac or args.core and lesson["req"]:
                print("SKIP", slug, flush=True)
                continue
            print("RUN", slug, flush=True)
            output = subprocess.check_output(
                [sys.executable, ROOT / "docs" / "labs" / lesson["file"]],
                cwd=directory,
                env=env,
                text=True,
                timeout=180,
            )
            results[slug] = output.strip()
            assert results[slug], slug
            if slug == "tiny_bert":
                assert results[slug].count("tensor(") == 1 and results[slug].endswith(
                    "34"
                ), "Unexpected BERT output. Check optional imports."
            if slug == "sweep":
                rows = json.loads((Path(directory) / "runs/sweep.json").read_text())
                assert len(rows) == 10 and all(r["mse"] >= 0 for r in rows)
            if slug == "plots":
                assert (
                    (Path(directory) / "runs/curves.png")
                    .read_bytes()
                    .startswith(b"\x89PNG")
                )
    print(f"{len(results)} scripts completed")
    if args.record:
        with args.record.open("x") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
