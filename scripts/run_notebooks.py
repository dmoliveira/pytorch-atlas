"""Execute the course notebooks in independent Jupyter kernels and scratch folders.

Install nbclient and ipykernel alongside the extended requirements.
The optional Core ML cells run only with --mac on supported hardware.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    count = len(json.loads((ROOT / "docs/course.json").read_text()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mac", action="store_true", help="Execute optional Apple silicon cells"
    )
    parser.add_argument(
        "--projects", action="store_true", help="Run the semester workbooks"
    )
    parser.add_argument(
        "numbers", nargs="*", type=int, help=f"Module numbers from 1 to {count}"
    )
    args = parser.parse_args()
    if any(n not in range(1, count + 1) for n in args.numbers):
        parser.error(f"Module numbers must be between 1 and {count}")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    if args.projects:
        if args.numbers or args.mac:
            parser.error("Use --projects on its own for the semester workbooks")
        paths = sorted((ROOT / "docs/projects").glob("*.ipynb"))
        assert paths, "Generate the project notebooks with scripts/build.py"
    else:
        paths = [
            ROOT / "docs/notebooks" / f"{n:02}.ipynb"
            for n in args.numbers or range(1, count + 1)
        ]
    for path in paths:
        with tempfile.TemporaryDirectory() as tmp:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            if not args.mac:
                for cell in notebook.cells:
                    if "requires-apple-silicon" in cell.metadata.get("tags", []):
                        cell.metadata.tags = ["skip-execution"]
                        print("Skipping optional Core ML cell", flush=True)
            client = NotebookClient(
                notebook,
                timeout=180,
                kernel_name="python3",
                resources={"metadata": {"path": tmp}},
            )
            client.execute()
            print(path.name, "OK", flush=True)


if __name__ == "__main__":
    main()
