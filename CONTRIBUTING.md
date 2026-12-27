# Contributing to PyTorch Atlas

Ask for help in [Q&A](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/q-a). Post a replication or counterexample in [Show and tell](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/show-and-tell). For a bug, include the lesson URL, reproduction steps, expected result, actual result and environment. Omit private or identifying inputs.

## Edit a lesson

1. Start with a falsifiable prediction. Choose a small example that works on a laptop with generated data or a redistributable library dataset.
2. Edit the corresponding `docs/labs/*.py`. Each lab docstring starts with nine paragraphs. Use a title, motivating example, explanation, prediction prompt, prediction derivation, exercise, worked answer, a pipe-separated question with the correct option first and two distractors, and the explanation of the correct answer. The site changes the displayed answer order. Finish every lab with a tenth paragraph containing the named reading and its HTTPS URL separated by a pipe. See [the scalar engine](docs/labs/scalar_graph.py).
3. Keep the lesson ID stable. Use the filename mapping in `scripts/build.py` if a name would shadow a third-party library. The `kernels` lesson uses `edge_filter.py` to avoid executing during a Transformers import. Bookmarks, notes and course links use that ID. Append new modules at the end to preserve existing numeric module bookmarks. The core modules live in `scripts/build.py`, and the reading paths live in `scripts/classics.py`. Run `python scripts/build.py` to rebuild `docs/course.json`, the notebooks, the coding starters and the lesson, exercise and reading indexes.
4. Run the changed example. To capture candidate outputs, run `python scripts/run_labs.py --record candidate.json shapes` with the desired IDs. Inspect and copy the corresponding entries into `docs/results.json`. Remove machine paths, sensitive values and user data. Keep the displayed environment description accurate. Never publish a fabricated result.
5. Pair the original knowledge check with an independent case in `reviews/NN.md`. Try both in the lesson and in Quick review. The questions should stand on their own with the supplied setup.
6. Link exact documentation for any new library. Explain the expected shapes, data split, metrics and limits of the experiment. Add an explicit hardware fallback or label a device-only lesson.

## Teach one idea through a complete lesson

Start with [the first tensor chapter](chapters/01/shapes.md). The [chapter parser](scripts/lesson_text.py) turns the same material into reader sections and notebook cells. Keep all student-facing text in plain paragraphs, inline code and the worked table. Leave a blank line between paragraphs.

- **Concept** — State a concrete problem and introduce the notation needed to solve it. Name the axes, units and assumptions. Explain a case where the method can mislead.
- **Worked example** — Include one small Markdown table and derive a result by hand. Under `### Quick check` give a new numerical question, a block-quoted hint and a bold numeric answer followed by the explanation. State any rounding in the question. Independently derive the target in [tests/calculations.py](tests/calculations.py).
- **Interactive figure** — Add a pure Python function under [scripts/figures](scripts/figures/). The [first figure](scripts/figures/foundations.py) varies one reading. Keep the reference setting aligned with the chapter. Check the default values by a separate calculation and test invariants across settings in [tests/figures.py](tests/figures.py).
- **Code tour** — Trace values through the actual lab in `docs/labs`. Pick a line where a wrong assumption can survive a shape or accuracy check. Explain how a second test would expose it.
- **Experiment** — Give the reader a prediction to make, then include one independent CPU program in a Python fence. Include its imports, output and assertions. End with a paragraph interpreting the numbers. Run `python scripts/run_experiments.py shapes --record candidate-experiment.json` after building. Check the output before copying the new entry into [experiment-results.json](docs/experiment-results.json).
- **Debugging** — Each module has [four cases](repairs/01.md). Supply a failing starter that assigns a plain Python literal value to `result`. Mark one complete top-level line with two spaces and `# edit`. Record the starter output and two replacements with their outputs and explanations. Put the working replacement first in the source. The reader mixes their order. Run `python scripts/check_repairs.py 1` to execute the starter and both edits for module 01. Keep examples deterministic and usable without downloads.
- **Practice** — Ask a new question that requires a decision or a change of assumptions. Include a hint and a worked solution explaining the intermediate steps. Give students a way to identify a wrong answer without comparing a single number.

After rebuilding, follow the [lesson index](LESSONS.md) to check the article, links and notebook. Verify that search finds the new heading and that the library links to the correct activity. Keep the existing lesson and section IDs stable so saved links and progress remain valid.

## Write a workshop

Each module has four workshops in `workshops/NN.md`. Start with [the motor measurements](workshops/01.md) and [the parser](scripts/workshops.py). Keep the lesson IDs in module order. Give the module one title and each workshop a heading of the form `## slug · Title`.

1. Introduce a concrete question in at least three paragraphs. Use the next two headings to derive a result and describe the experiment before the student runs it.
2. Supply a standalone Python block with an assertion that checks the underlying idea. Put three to ten settings in `rows` and one new setting in `probe`. Each row begins with a unique setting followed by two to four finite Python numbers. Use a single table header and mark the quantity to predict in bold. When a grid of values helps explain the result, add a `views` dictionary of named rectangular matrices.
3. Explain the measured pattern. Ask for the new case, add a hint as a blockquote, then give the numerical derivation under `### Worked solution`. Include a follow-up question that changes an assumption.
4. Run `python scripts/run_workshops.py 1 --record candidate.json` with a fresh path and the relevant module number. Review the results before copying those entries into [the reference measurements](workshops/results.json). Rebuild with `python scripts/build.py`, then run `python scripts/run_workshops.py 1` to verify the result.
5. Check the lesson on a narrow screen. Open the plot, select a quantity and compare two rows. Test the download with and without `--reveal`. In the notebook the prediction and reveal cell follows the exercise.

## Write an application problem

Add the four problems for a module to `applications/NN.md` using [the tensor examples](applications/01.md). The [application parser](scripts/applications.py) builds the web questions and notebook cells from the same source.

1. Give each case a heading of the form `## slug · Title` in module order. Introduce a concrete situation, specify the available data and name the assumptions needed to solve it.
2. Add two `###` headings using the names and units of the quantities to calculate. Under each heading, write one question and a separate hint as a blockquote. Make the second question use or interpret the first quantity.
3. Under `### Worked solution`, start the two explanation paragraphs with the numerical answers in bold. The number of decimal places controls grading. Derive both results and explain how a changed assumption would affect the conclusion.
4. Finish the case with a short Python block that computes `first` and `second` from the inputs. Use standard library tools so the checks run in the static reader job. Keep the calculation independent of previously executed notebook cells.
5. Run `python scripts/applications.py 1` for a single module or `python scripts/applications.py` for the full collection. Rebuild and check the direct lesson link, search result and notebook. Test a partially correct answer and confirm the completion badge appears only after both answers are correct.

## Write a review case

Use the [tensor examples](reviews/01.md) and the [review parser](scripts/reviews.py). Keep the four entries in module order. Each entry has a heading `## slug`, a short setup for the original question and two blockquotes. The first addresses the second option in the lab docstring. The second addresses the third. Explain the reasoning error and give the learner a way to try again.

Under a `###` heading, ask a new question that changes the inputs or assumptions. List three answers with the correct one first. Follow them with a worked explanation and two more blockquotes for the alternatives. The reader and workbook rotate the displayed order, so refer to the reasoning behind each choice.

Check both questions on a narrow screen. Confirm that choosing either incorrect option gives its own hint and that retrying a missed case in Quick review brings back the same question.

## Maintain a semester project

The [project sources](projects/) combine an investigation, executable Python and a six-milestone plan. [Sensor calibration](projects/calibration.md) demonstrates the format. Keep the project ID stable so a student can reopen a saved report.

1. Introduce the decision, design and comparison. In the Python block, define `study()` to return the measured rows and the quantity that answers the project question. Each row has a setting and three numerical results in the same units. Include an independent check of a key invariant.
2. Follow the code with the metric and column labels. Explain how to interpret the comparison. Give a numerical question, a hint and a worked answer that starts with the value in bold. Describe the evidence to collect at each two-week milestone.
3. Run `python scripts/projects.py calibration --record candidate.json` with a fresh file. Compare its results with the original run. Copy the reviewed rows into [the reference measurements](projects/results.json) and update any affected explanation. Run `python scripts/build.py` to regenerate the project page, script and notebook.
4. Execute the downloaded file with and without `--reveal`. Check that changing the reference updates the signed differences. Record one milestone, export the report and restore the progress backup.

## Maintain a coding exercise

The [reference directory](solutions/) contains one file per module. Its four opening paragraphs supply the title, problem, hint and explanation. Then come imports, the reference function with a one-line signature, a `check(fn)` function and the script entry point. Keep the problem self-contained. Test a normal input, a boundary case and a plausible error. State required shapes, conventions and tie rules.

Run `python scripts/build.py` to generate [the index](EXERCISES.md), downloadable starters and final notebook cells. Editing these generated files by hand will lose changes on the next build. In [tests/exercises.py](tests/exercises.py), specify a small incorrect change to the reference function. The test substitutes this mistake in a temporary file, checks for an assertion failure and verifies that the working answer passes. If an exercise changes, review its deliberate mistake too.

## Check the Python material

Use a fresh environment from [the setup instructions](README.md#-run-your-first-lab).

```bash
python scripts/build.py --check
python tests/content.py
python tests/calculations.py
python tests/figures.py
python scripts/applications.py
python scripts/run_experiments.py
python scripts/check_repairs.py
python scripts/run_workshops.py
python scripts/projects.py
python tests/exercises.py
python scripts/run_labs.py --core
python -m pip install -r extended.txt
python scripts/run_labs.py
python -m pip install nbclient ipykernel
python scripts/run_notebooks.py
python scripts/run_notebooks.py --projects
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
