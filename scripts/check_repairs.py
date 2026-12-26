"""Execute every faulty starter, correct patch and near miss on CPU."""

import argparse
import ast
import io
import json
from contextlib import redirect_stdout

from repair_cases import ROOT, programs, read_repairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*", type=int, help="Optional module numbers")
    args = parser.parse_args()
    course = json.loads((ROOT / "docs/course.json").read_text())
    errors = 0
    total = 0
    for n in args.modules or range(1, len(course) + 1):
        cases = read_repairs(n)
        assert list(cases) == [lab["id"] for lab in course[n - 1]["lessons"]]
        for slug, case in cases.items():
            for version, (code, observed, correct) in enumerate(programs(case)):
                result = {}
                output = io.StringIO()
                with redirect_stdout(output):
                    exec(compile(code, f"{slug}_repair.py", "exec"), result)
                actual = result["result"]
                status = "Pass" if correct else "Check the marked line"
                if (
                    repr(actual) != repr(ast.literal_eval(observed))
                    or output.getvalue().strip().splitlines()[-1] != status
                ):
                    print(slug, version, f"expected {observed}, observed {actual!r}")
                    errors += 1
                total += 1
    print(f"{total} debugging runs, {errors} discrepancies")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
