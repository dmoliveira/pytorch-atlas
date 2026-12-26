"""Run the exact student files with a pending, correct and faulty implementation."""

import contextlib
import io
import json
import runpy
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

# One intentional error per exercise. Substitutions affect copies in a temporary
# directory. Checking real mistakes prevents an empty check from passing CI.
FAULTS = {
    1: ("dim=1", "dim=0"),
    2: ("scores - scores.amax(dim=1, keepdim=True)", "scores"),
    3: ("torch.arange(batch.size(1))[None, :] < lengths[:, None]", "batch != 0"),
    4: (".cpu().clone()", ".cpu()"),
    5: ("4 if y", "1 if y"),
    6: ("windows * kernel", "windows * kernel.flip((0, 1))"),
    7: ("j < cut", "j <= cut"),
    8: (" if i not in seen", ""),
    9: ("safe.softmax(-1) * valid", "safe.softmax(-1)"),
    10: ("free_bytes - reserved_bytes", "free_bytes"),
    11: ("len(counts) * n / total", "1.0"),
    12: ("statistics.stdev", "statistics.pstdev"),
    13: ("grad[parent] +=", "grad[parent] ="),
    14: ("alphabet[0] + name + alphabet[0]", "alphabet[0] + name"),
    15: ("chunks[:, 1:]", "chunks[:, :-1]"),
    16: ("math.inf if delta", "0.0 if delta"),
    17: ("scores >= 0", "scores > 0"),
    18: ("centers.copy()", "centers"),
    19: ("len(group) * 2", "2"),
    20: ("len(errors) + 1", "len(errors)"),
    21: (".permute(0, 2, 4, 1, 3, 5)", ""),
    22: ("(lengths - 1).clamp_min(0)", "-1"),
    23: ("ids[:, None] == ids[None, :]", "torch.eye(len(ids),dtype=torch.bool)"),
    24: ("src, dst = edges", "dst, src = edges"),
    25: ("torch.where(ended, 0.0, future)", "future"),
    26: ("logvar * 0.5", "logvar"),
    27: ("math.sqrt(current)", "current"),
    28: ("length * kv_heads", "length * query_heads"),
}


def run(path):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        runpy.run_path(str(path), run_name="__main__")
    return output.getvalue()


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    torch.set_num_threads(1)
    course = json.loads((ROOT / "docs/course.json").read_text())
    assert set(FAULTS) == set(range(1, len(course) + 1))
    with tempfile.TemporaryDirectory() as temp:
        for n, m in enumerate(course, 1):
            path = ROOT / "docs/exercises" / f"{n:02}.py"
            task = m["challenge"]
            assert run(path).startswith("Pending.")
            assert run(ROOT / "solutions" / path.name).startswith(
                "Reference checks passed"
            )
            target = Path(temp) / path.name
            starter = path.read_text()
            assert starter.count(task["stub"]) == 1
            target.write_text(starter.replace(task["stub"], task["answer"]))
            assert run(target).startswith("Checks passed")
            old, new = FAULTS[n]
            assert task["answer"].count(old) == 1, (n, old)
            faulty = task["answer"].replace(old, new)
            target.write_text(starter.replace(task["stub"], faulty))
            try:
                run(target)
            except AssertionError:
                print(
                    f"{n:02} {task['name']} passed and rejected the faulty implementation"
                )
            else:
                raise AssertionError(f"Add a check for exercise {n} to catch {new!r}")
    print(
        f"{len(course)} starters, reference programs, completed exercises and negative controls verified"
    )


if __name__ == "__main__":
    main()
