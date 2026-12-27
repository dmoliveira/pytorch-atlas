# Validation record

## Semester projects and review cases

The [eight projects](PROJECTS.md) have 48 investigation milestones. The [lesson library](https://dmoliveira.github.io/pytorch-atlas/#library/quiz) has two knowledge checks per lesson. Local project runs used Python 3.12.16 and PyTorch 2.16.0 on Apple silicon with the [course dependencies](requirements.txt). The browser checks used Chromium through Playwright. The [Linux workflow](https://github.com/dmoliveira/pytorch-atlas/actions/runs/52073777283) passed the reader, notebook and lab jobs.

| Check | Observed result |
| --- | --- |
| `python scripts/projects.py` | Reran all eight programs, checked 33 settings with three methods each and verified the numerical answers. The data pipeline emitted each of 23 IDs once after sharding, compared with twice each without sharding. The weighted two-rank Gloo run matched the single-process parameters and validation errors at every step. |
| `python scripts/run_notebooks.py --projects` | Ran the eight workbooks in separate local Jupyter kernels. The two projects that launch workers used standalone files. The Linux workflow ran the eight projects and all 28 module notebooks. |
| `python scripts/build.py --check` and `python tests/content.py` | Verified the generated material, 224 review questions, 448 distinct hints and the placement of the questions, choices and solutions in all 28 module notebooks. |
| `npm test` | Tested grading, direct links, search, return to a filtered library, project comparisons, report downloads, progress restoration and the review schedule. The reader checks cover early practice, a miss followed by a retry and the alternating cases at the 120-day interval. |

The [reference measurements](projects/results.json) use the local CPU results. The first Linux run differed by up to 0.0002 nats per token for the trained decoder. The check allows an absolute difference of 0.0003 for that column alone. The bigram, grammar and other published columns must match at the displayed precision. The language question uses three decimal places.

The layout review exercised all 99 project comparisons at seven widths from 320 to 1,460 pixels and both quiz cases in all 112 lessons at six widths from 320 to 1,350 pixels. A missed alternate case returned after reload. On GitHub Pages, all eight project notebooks downloaded byte for byte, all 112 quiz links were present and eight sampled quizzes returned the expected hints and explanations. All 250 published files outside the video set matched the local build. Each of the 14 video files served a partial request.

A matched browser check compared `cc29e57` with `ee1e11d`. It counted opening a page, selecting a filter, typing a search, choosing an answer, returning and scrolling as separate actions. The six paths covered the project list at two widths, returning to a filtered library and three lesson quizzes. The paths passed five of six checks before the change and six of six afterward, with 17 and 16 actions respectively. At 390 × 850 pixels, the first project title moved from 1,068 to 491 pixels below the page origin. Back navigation now restores the topic as well as the path.

## Workshops and application problems

Each of the [112 lessons](LESSONS.md) now includes a workshop and a two-part application problem. The study times allow an estimated 25 minutes for a workshop and 15 minutes for the application. The reference runs used an Apple silicon Mac with Python 3.12.16, PyTorch 2.16.0, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0 and the [extended libraries](extended.txt). The [course workflow](https://github.com/dmoliveira/pytorch-atlas/actions/workflows/course.yml) also runs the portable programs on Linux.

| Check | Observed result |
| --- | --- |
| `python scripts/run_workshops.py` | All 112 programs reproduced the [reference measurements](workshops/results.json). This covers 540 comparison settings, 112 additional cases and 39 matrices. The transfer experiment permits one prediction to change near the decision boundary across CPU libraries. |
| `python scripts/applications.py` | Recomputed all 224 answers from the supplied inputs and compared them with the worked solutions at the displayed precision. |
| `python scripts/build.py --check` and `python tests/content.py` | Confirmed the generated lesson data, code, predictions, hints and solutions in 28 notebooks. Checked 1,204 distinct course and repository links. |
| `python tests/calculations.py` and `python tests/figures.py` | Independently checked 112 numerical targets and 1,385 figure settings. |
| `python scripts/run_notebooks.py` | All 28 modules passed with fresh Jupyter kernels on Linux. Modules 01, 08, 11, 15, 21 and 28 also passed locally. After a 180-second timeout in the LeNet cell, `python scripts/run_notebooks.py 21 28` passed both modules. The optional Apple conversion runs separately. |
| `npm test` and `ATLAS_URL=https://dmoliveira.github.io/pytorch-atlas/ npm test` | The local preview and GitHub Pages passed the Chromium suite. This includes the plots, downloads, numerical grading, search, direct links, hints, solutions, saved answers, backup restoration and accessibility checks. |

The browser review also checked all 112 application layouts at 320, 390, 850, 1,240 and 1,440 pixels. A separate plot check covered 1,764 bars across 365 measurement columns at five widths. The published files matched the build byte for byte, including all 28 notebooks and all 14 video files. The video files also served partial requests.

`python scripts/run_workshops.py 11` compared two Gloo workers against a single full batch. With one row on rank zero and five on rank one, the average of the two local gradients was −19. Scaling by the global count recovered the full-batch gradient of −30.3333.

`ATLAS_COREML=1 python scripts/run_workshops.py 10` selected MPS for the PyTorch device checks. Core ML matched all five reference outputs and decisions with both `CPU_ONLY` and `CPU_AND_NE`. Actual operator placement remains unverified. Core ML Tools 9.0 reported that the installed PyTorch and XGBoost versions were newer than its tested versions.

## Expanded lessons

The following checks cover the [112 chapters](LESSONS.md), their figures, companion programs and debugging exercises. The extra Python programs ran on an Apple silicon Mac using Python 3.12.16, PyTorch 2.16.0 on CPU, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.10.0. The reader was checked with Chromium and Playwright.

| Check | Evidence |
| --- | --- |
| `python scripts/build.py --check` and `python tests/content.py` | Rebuilt course data and verified chapter text, lab code, experiments, debugging inputs, solutions and links in all 28 notebooks. |
| `python tests/calculations.py` | Independently recomputed all 112 numerical targets. |
| `python tests/figures.py` | Checked the reference values for all 112 figures and invariants across 1,385 settings. |
| `python scripts/run_experiments.py` | Ran all 112 additional CPU programs with separate global namespaces. A second run matched [the stored output](docs/experiment-results.json). Floating-point output can vary by library version. |
| `python scripts/check_repairs.py` | Verified 336 runs. Every faulty starter and alternative misses the target, and each proposed fix matches it. |
| `npm test` | Checked the lesson library, section links, numerical grading, figure settings, all three download variants per debugging exercise, backups, progress and session resumption. Verified the speech events for pause, resume, speed changes, table reading and section changes. |
| [Course checks](https://github.com/dmoliveira/pytorch-atlas/actions/workflows/course.yml) | The Linux runners executed all 28 notebooks with their portable cells, 111 portable primary labs, the companion programs, debugging variants and single- and two-process CPU training. The optional Apple conversion cell is skipped on Linux. |

Browser tests checked the lesson reader at narrow and wide widths. A separate review covered all 112 source links and checked documentation fragments. External pages can move. The debugging interface displays verified Python results, and downloaded files execute the corresponding calculation locally. The simulated timing and sharding cases are arithmetic checks. They cannot establish accelerator performance or placement.

## Earlier primary lab reference runs

Run on an Apple silicon Mac with Python 3.13.14, PyTorch 2.16.0, NumPy 2.5.5, pandas 3.1.2, PyArrow 24.0.0, SciPy 1.18.1, scikit-learn 1.10.0, Matplotlib 3.11.2, XGBoost 3.5.0, FAISS CPU 1.16.1, Transformers 4.57.6 and coremltools 9.0. These versions describe the reference run. Use [requirements.txt](requirements.txt) and [extended.txt](extended.txt) for installation.

### Python

- `python scripts/build.py --check` and `python tests/content.py` verify 112 unique IDs, the reading guide, Python source in 28 workbooks, recorded outputs, study reports and video files.
- `python scripts/run_labs.py --mac --record .work/observed.json` completed the original 48 programs in separate interpreters with one OpenMP thread and the Hugging Face Hub offline. Create the parent directory before recording. The reviewed standard output is in [results.json](docs/results.json). Run without `--mac` on other platforms.
- The convolution script is now named [edge_filter.py](docs/labs/edge_filter.py). Its former filename collided with an optional dependency in Transformers. Both affected labs and workbooks 06 and 09 were rerun after the change. The public lesson ID remains `kernels`.
- All 64 additional classic experiments ran on the Mac. The first 32 ran in separate interpreters. The other 32 ran in groups using fresh script namespaces in a shared CPU process to reduce library initialization cost. The Linux lab job uses a fresh interpreter per lab. The [saved outputs](docs/results.json) show a representative run, with hardware-dependent variation expected.
- `python scripts/run_notebooks.py` exercises full workbooks in separate kernels. The 16 additional workbooks were executed in groups 13–16, 17–24 and 25–28 locally. A subsequent edit added explanatory Markdown without changing the executable cells. The [workflow](.github/workflows/course.yml) runs all portable notebooks on Linux.
- `python examples/character_gpt.py --report runs/character-study.json` trained a 53,310-parameter model for 400 steps. The resulting [report](docs/character-study.json) includes all 36 validation prompts, 34 exact greedy completions, 11 sampled checkpoints and a smoothed bigram loss of 1.40298 nats per character. The GPT finished at 0.1854. The split tests unseen color and animal combinations within one grammar.
- `python examples/digit_robustness.py --report runs/digit-study.json` used seeds 17, 31 and 53 on the fixed 450-row test split. Original and augmented models used the same initial weights and batch order within each pair. The [report](docs/digit-study.json) preserves six sets of counts, the first twelve images by split order and all their predictions. This is an exploratory follow-up on a known split.
- `python examples/distributed_fit.py` and `torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29547 examples/distributed_fit.py` reached the same validation MSE of 0.010387 after five epochs. Use a free loopback port. On this workload, distributed execution was slower.
- `python examples/next_symbol.py` passed a future-token invariance check for both designs. The full attention model with learned positions predicted 4 of 30 held-out continuation tokens correctly. The local version without positions predicted 30 of 30. This tiny example changes **two** factors together. Compare all four combinations and repeat several seeds before attributing the effect to either factor.
- Four exercise variants ran in addition to their unmodified programs. The scalar graph blocked a slope of 0.5 at ReLU, the byte tokenizer counted three overlapping pairs and made two replacements, the graph without self-loops returned a pulse only on even rounds, and shrinking patches to width two produced a 17-token sequence.

## Coding exercises

`python tests/exercises.py` ran every unmodified starter, every reference program and each starter with the reference implementation inserted. All 28 exercises accepted their solutions and rejected a specific incorrect implementation. The [tests](tests/exercises.py) include examples of reversing a convolution kernel, overwriting accumulated gradients, counting the wrong number of cache heads and averaging a padded query. Those checks are examples students can extend. They do not prove correctness on every input.

The final exercise cells of the notebooks match the downloadable files. Modules 01, 13, 21 and 28 ran in fresh local Jupyter kernels after the additions. The browser suite checks all 28 problem pages, compares a download byte-for-byte with the starter, filters on completion and restores a manually recorded result from a backup.

## Interpreting the outputs

| Experiment | Observed result | What remains open |
| --- | --- | --- |
| Synthetic tabular prediction | Validation MAE of 0.140 for XGBoost and 0.439 for a dense net | One split, one seed, different optimization procedures. Repeat with a matched tuning budget. |
| Digits | 94.7% validation accuracy | No untouched final test result or claim about real photographs. |
| Rolling forecast | MAE of 0.147 for persistence and 0.046 for least squares | Real sensor drift and multi-step forecasts need separate evaluation. |
| Accelerators | MPS output matched CPU within tolerance. Core ML converted the exported program and matched the reference with CPU and Neural Engine permitted. | No placement trace. The Core ML converter warned that this PyTorch version was newer than its tested range. CUDA, ROCm, NCCL and multi-host training were not run on this Mac. |

### Reading the robustness comparison

| Evaluation on the same split | Original training | Horizontal augmentation |
| --- | ---: | ---: |
| Shift left one pixel | 63.33% | 91.04% |
| Original image | 93.48% | 91.85% |
| Shift right one pixel | 46.44% | 90.74% |

Each entry averages accuracy over the three seeds. These rows use 450 images repeatedly. They do not constitute 1,350 distinct examples.

## Live training

The [decision-surface reference](examples/decision_surface.py) ran all 16 combinations of four datasets and four widths for 500 updates on CPU. JavaScript and PyTorch matched all training and validation hit counts at seven checkpoints each. The largest absolute difference across 5,768 parameter and loss comparisons was approximately 1.15 × 10⁻¹⁴. The [training test](tests/training.js) also checks all parameter gradients by central differences on noisy XOR, removes validation examples before an update and checks a grid of learning rates and decay values for finite results. See the [worked results](LIVE.md).

## Browser inference

Retraining through `python examples/export_models.py runs/browser` reproduced both published reports on this Mac. The [inference tests](tests/models.js) compare the JavaScript implementation with saved PyTorch values. All 216 digit predictions (12 images, three shifts, three seeds, two methods) and 36 greedy completions matched, including both wrong completions. The largest absolute difference across 3,917 checks was about 0.00000378. The checks cover class and character logits, a feature map from each convolutional network, the last attention row for each head in the first prompt, and numerical helpers. These checks establish agreement for the tested inputs. They do not measure generalization to new drawings or free-form text.

## Reader and media

`npm test` runs Chromium through Playwright. It opens every lesson, exercises 26 experiments, verifies WAV playback and seven video caption tracks, tests search by algorithm and author, exercises the two recorded studies, saves predictions and notes, verifies experiment links, restores a 48-lesson backup and rejects invalid input. It checks for page overflow at 320, 390, 768, 1024 and 1280 pixels, plus selected axe rules on representative routes. Desktop and phone screenshots were also reviewed. These checks supplement manual accessibility testing.

[Review tests](tests/review.js) cover calendar day boundaries, early answers, the seven intervals, misses, bookmark expansion, due order and invalid backup entries. The browser test answers a question incorrectly, retries it, reviews a four-lesson module and moves the schedule through an exported backup. It also verifies that practicing all four questions leaves just the original lesson marked complete.

The [narration test](tests/narration.js) uses real film playback and simulated browser speech events. It exercises slow and fast speech relative to scene boundaries, transcript seeking, stopping, navigating away, voice errors and reduced motion. Caption text and timestamps are compared to all 28 spoken cues. This test supplies event timing without producing voice audio.

FFprobe verified 24 seconds at 1280 × 720 for each film in H.264 and VP9. The four new film diagrams were also checked visually after separating the timeline from the plotting surface. The files have no audio stream. Narration uses web speech synthesis and depends on device voices. The checks do not certify speech quality, physical phones or hosted Colab execution. The Python notebook checks used local Jupyter kernels.

[See GitHub Actions](https://github.com/dmoliveira/pytorch-atlas/actions) for the current Linux checks and Pages deployment.
