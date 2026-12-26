# Contributing to PyTorch Atlas

Ask for help in [Q&A](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/q-a). Post a replication or counterexample in [Show and tell](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/show-and-tell). For a bug, include the lesson URL, reproduction steps, expected result, actual result and environment. Omit private or identifying inputs.

## Edit a lesson

1. Start with a falsifiable prediction. Choose a small example that works on a laptop with generated data or a redistributable library dataset.
2. Edit the corresponding `docs/labs/*.py`. Each lab docstring starts with nine paragraphs. Use a title, motivating example, explanation, prediction prompt, prediction derivation, exercise, worked answer, a pipe-separated question with the correct option first and two distractors, and the explanation of the correct answer. The site changes the displayed answer order. For the classic experiments, finish with a tenth paragraph containing the named reading and HTTPS URL separated by a pipe. See [the scalar engine](docs/labs/scalar_graph.py).
3. Keep the lesson ID stable. Use the filename mapping in `scripts/build.py` if a name would shadow a third-party library. The `kernels` lesson uses `edge_filter.py` to avoid executing during a Transformers import. Bookmarks, notes and course links use that ID. Append new modules at the end to preserve existing numeric module bookmarks. The core modules live in `scripts/build.py`, and the reading paths live in `scripts/classics.py`. Run `python scripts/build.py` to rebuild `docs/course.json`, the notebooks and `CLASSICS.md`.
4. Run the changed example. To capture candidate outputs, run `python scripts/run_labs.py --record candidate.json shapes` with the desired IDs. Inspect and copy the corresponding entries into `docs/results.json`. Remove machine paths, sensitive values and user data. Keep the displayed environment description accurate. Never publish a fabricated result.
5. Check the knowledge question in Quick review. It should make sense away from the lesson, with the setup and code available on request. Keep the alternatives plausible and explain the answer in words.
6. Link exact documentation for any new library. Explain the expected shapes, data split, metrics and limits of the experiment. Add an explicit hardware fallback or label a device-only lesson.

## Maintain a coding exercise

The [reference directory](solutions/) contains one file per module. Its four opening paragraphs supply the title, problem, hint and explanation. Then come imports, the reference function with a one-line signature, a `check(fn)` function and the script entry point. Keep the problem self-contained. Test a normal input, a boundary case and a plausible error. State required shapes, conventions and tie rules.

Run `python scripts/build.py` to generate [the index](EXERCISES.md), downloadable starters and final notebook cells. Editing these generated files by hand will lose changes on the next build. In [tests/exercises.py](tests/exercises.py), specify a small incorrect change to the reference function. The test substitutes this mistake in a temporary file, checks for an assertion failure and verifies that the working answer passes. If an exercise changes, review its deliberate mistake too.

## Check the Python material

Use a fresh environment from [the setup instructions](README.md#-run-your-first-lab).

```bash
python scripts/build.py --check
python tests/content.py
python tests/exercises.py
python scripts/run_labs.py --core
python -m pip install -r extended.txt
python scripts/run_labs.py
python -m pip install nbclient ipykernel
python scripts/run_notebooks.py
python examples/character_gpt.py
python examples/digit_robustness.py
python examples/next_symbol.py
python examples/distributed_fit.py
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29547 examples/distributed_fit.py
```

The runner starts each lab in its own interpreter and writes temporary artifacts outside the checkout. The portable run excludes Core ML. For all 112 labs on Apple silicon, install `coremltools==9.0` and run `python scripts/run_labs.py --mac`. The notebook runner accepts the same Mac flag and optional module numbers. It launches a fresh Jupyter kernel and temporary directory per workbook. Modules 03, 08 and 11 use generated Python files for worker processes and native runtime isolation. A single lab can also be run directly, for example `python docs/labs/plots.py` creates `runs/curves.png`.

## Maintain a diagram or a recorded study

Keep the mathematical calculation separate from the artwork. The named experiments in [experiments.js](docs/experiments.js) are connected to their companion lab and the shared canvas renderer. Add range and numerical tests in [tests/experiments.js](tests/experiments.js). Preserve the derived values in plain text for keyboard and screen-reader users. Rebuild diagrams in films using the [media guide](ARTWORK.md).

The two study scripts accept a new JSON path with `--report`. Use a fresh file in `runs/`, inspect every field and compare the paired settings. Include failed predictions and check data redistribution rights. Update the teaching text, attribution, reference report and its regression checks together.

### Rebuild the decision surfaces

```bash
python examples/decision_surface.py --reference runs/boundaries
node tests/training.js runs/boundaries
node tests/training.js
```

The first check uses the fresh reference. The second checks the published data. Keep the starting conditions under `docs/surfaces.json` paired with the reference trajectories under `tests/surface-reference.json`. The classroom controls read only the starting conditions. Use the same test split, loss and optimizer when comparing implementations.

### Maintain the browser models

The [worked examples](LIVE.md) explain the two numerical forward passes. Train the reference models and compare the same checkpoint on both runtimes. The following commands require a new output directory.

```bash
python examples/export_models.py runs/candidate
node tests/models.js runs/candidate
node tests/models.js
```

The first Node run compares JavaScript against the newly trained models. The second checks the published versions. To refresh the public set after review, keep the two reports, the four files under `models/` and `model-reference.json` together. Publish the reports under `docs/`, tensors and layouts under `docs/models/` and the numerical references under `tests/`. Check the example scores, prompts, predictions, explanations and tests against the new evidence. Preserve the source and dataset credits. Keep the exported tensors free of executable code, training paths and private inputs.

## Check the reader

The published site is the static `docs/` tree. The site needs HTTP for modules, data and media. With Node 24 or newer and Python 3 installed, run the following commands.

```bash
npm ci
npx playwright install chromium
npm test
npm run serve
```

Open [localhost](http://127.0.0.1:8080/). Tests launch a separate loopback server. They exercise routing, controls, progress backups, mobile layouts, captions, playback and selected axe rules. Use `ATLAS_CAPTURE=1 npm test` to save local screenshots. For a deployed copy, set `ATLAS_URL` to its full address including the final slash. Browser speech availability requires a separate listening check.

## Submit a reviewable change

Keep code, generated outputs and documentation together by topic. Include the command you ran and a short account of the result. For visual changes, attach desktop and mobile screenshots. Respect authorship, licenses and privacy. Give feedback about the evidence and treat other learners respectfully. Use the [media guide](ARTWORK.md) for artwork and film reproduction.
