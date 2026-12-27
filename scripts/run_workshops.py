"""Run the independent workshop programs and verify published measurements."""

import argparse
import json
import os
import subprocess
import sys
from math import isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from workshops import DIRECTORY, ISOLATED, read_module


def run_program(slug, code):
    # FAISS needs an isolated OpenMP runtime. DDP needs a real script for spawn.
    if slug in ISOLATED:
        command = (
            code
            + "\nif __name__ == '__main__':\n    import json\n    print(json.dumps(dict(rows=rows, probe=probe)))"
        )
        with TemporaryDirectory() as directory:
            script = Path(directory) / f"{slug}_workshop.py"
            script.write_text(command)
            output = subprocess.check_output([sys.executable, str(script)], text=True)
        *lines, result = output.strip().splitlines()
        print("\n".join(lines))
        return json.loads(result)
    namespace = {"__name__": "__main__"}
    exec(compile(code, f"{slug}_workshop.py", "exec"), namespace)
    return namespace


def measure(slug, workshop):
    namespace = run_program(slug, workshop["code"])
    rows = [list(row) for row in namespace["rows"]]
    assert 3 <= len(rows) <= 10, slug
    trial = list(namespace["probe"])
    print("New case", *trial, sep=" | ")
    for row in [*rows, trial]:
        assert len(row) == len(workshop["labels"]), (slug, row)
        assert isinstance(row[0], (int, float, str)), (slug, row)
        assert all(type(x) in (int, float) and isfinite(x) for x in row[1:]), (
            slug,
            row,
        )
    assert len({row[0] for row in [*rows, trial]}) == len(rows) + 1, slug
    assert len({tuple(row[1:]) for row in rows}) > 1, slug
    result = dict(rows=rows, probe=trial)
    if "views" in namespace:
        views = namespace["views"]
        assert 1 <= len(views) <= 5, slug
        for title, grid in views.items():
            assert title and 2 <= len(grid) <= 16 and 2 <= len(grid[0]) <= 16, slug
            assert all(len(row) == len(grid[0]) for row in grid), slug
            assert all(
                isinstance(v, (int, float)) and isfinite(v) for row in grid for v in row
            ), slug
        result["views"] = views
    return result


def compare(slug, actual, saved):
    assert actual.get("views") == saved.get("views"), slug
    for field in ("rows", "probe"):
        left = actual[field] if field == "rows" else [actual[field]]
        right = saved[field] if field == "rows" else [saved[field]]
        assert len(left) == len(right), slug
        for row, ref in zip(left, right):
            assert row[0] == ref[0] and len(row) == len(ref), (slug, row, ref)
            # The trained parity classifier has one boundary case that can
            # switch decisions on different CPU libraries. Check the paired
            # counts in the program and keep this drift visible in the log.
            if slug == "transfer" and row != ref:
                assert all(abs(x - y) <= 1 for x, y in zip(row[1:], ref[1:])), (
                    slug,
                    row,
                    ref,
                )
                print("One prediction changed with the numerical backend", row, ref)
                continue
            assert all(
                isclose(x, y, rel_tol=1e-6, abs_tol=1e-7)
                for x, y in zip(row[1:], ref[1:])
            ), (slug, row, ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*", type=int, help="Run selected modules")
    parser.add_argument(
        "--record", type=str, help="Write measured rows to a new file for review"
    )
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    programs = {}
    for n in args.modules or sorted(int(p.stem) for p in DIRECTORY.glob("*.md")):
        _, cases = read_module(n)
        assert not programs.keys() & cases.keys()
        programs.update(cases)
    saved = {} if args.record else json.loads((DIRECTORY / "results.json").read_text())
    results = {}
    for slug, case in programs.items():
        print(f"\n{slug}", flush=True)
        results[slug] = measure(slug, case)
        if not args.record:
            compare(slug, results[slug], saved[slug])
    if args.record:
        with open(args.record, "x") as file:
            json.dump(results, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
    print(f"\n{len(results)} workshops completed")


if __name__ == "__main__":
    main()
