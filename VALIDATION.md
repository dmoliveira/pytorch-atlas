# Validation record

Run on an Apple silicon Mac with Python 3.13.14, PyTorch 2.16.0, NumPy 2.5.5, pandas 3.1.2, PyArrow 24.0.0, SciPy 1.18.1, scikit-learn 1.10.0, Matplotlib 3.11.2, XGBoost 3.5.0, FAISS CPU 1.16.1, Transformers 4.57.6 and coremltools 9.0. These versions describe the reference run. Use [requirements.txt](requirements.txt) and [extended.txt](extended.txt) for installation.

## Python

- `python scripts/build.py --check` and `python tests/content.py` verified 48 unique IDs, the generated pages data, Python source in 12 workbooks, stored results and video files.
- `python scripts/run_labs.py --mac --record .work/observed.json` completed all 48 programs in separate interpreters with one OpenMP thread and the Hugging Face Hub offline. Create the parent directory before recording. The reviewed standard output is in [results.json](docs/results.json). Run without `--mac` on other platforms.
- `python examples/distributed_fit.py` and `torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29547 examples/distributed_fit.py` reached the same validation MSE of 0.010387 after five epochs. Use a free loopback port. On this workload, distributed execution was slower.
- `python examples/next_symbol.py` passed a future-token invariance check for both designs. The full attention model with learned positions predicted 4 of 30 held-out continuation tokens correctly. The local version without positions predicted 30 of 30. This tiny example changes **two** factors together. Compare all four combinations and repeat several seeds before attributing the effect to either factor.

## Interpreting the outputs

| Experiment | Observed result | What remains open |
| --- | --- | --- |
| Synthetic tabular prediction | Validation MAE of 0.140 for XGBoost and 0.439 for a dense net | One split, one seed, different optimization procedures. Repeat with a matched tuning budget. |
| Digits | 94.7% validation accuracy | No untouched final test result or claim about real photographs. |
| Rolling forecast | MAE of 0.147 for persistence and 0.046 for least squares | Real sensor drift and multi-step forecasts need separate evaluation. |
| Accelerators | MPS output matched CPU within tolerance. Core ML converted the exported program and matched the reference with CPU and Neural Engine permitted. | No placement trace. The Core ML converter warned that this PyTorch version was newer than its tested range. CUDA, ROCm, NCCL and multi-host training were not run on this Mac. |

## Reader and media

`npm test` runs Chromium through Playwright. It opens every lesson, exercises the ten experiments, verifies WAV playback and three video caption tracks, tests course filtering and search, stores notes and bookmarks, reloads progress, restores a backup and rejects an invalid one. It checks for page overflow at 320, 390, 768, 1024 and 1280 pixels, plus selected axe rules on representative routes. Desktop and phone screenshots were also reviewed. These checks supplement manual accessibility testing.

FFprobe verified 24 seconds at 1280 × 720 for each film in H.264 and VP9. The files have no audio stream. Narration uses web speech synthesis and depends on device voices. The checks do not certify speech quality, physical phones or hosted Colab execution. Python was exercised as scripts, without executing complete notebook sessions in Colab.

[See GitHub Actions](https://github.com/dmoliveira/pytorch-atlas/actions) for the current Linux checks and Pages deployment.
