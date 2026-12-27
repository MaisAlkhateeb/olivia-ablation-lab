# Native downstream reference

This optional protocol uses [the unmodified Olivia launcher](../upstream/run.py) on one CUDA GPU. It evaluates the test set immediately after each run. Use it for the historical baseline and protocol audit. Select improvement settings separately on validation data.

## Run one case

Start from a trusted single-GPU **tuned** Olivia state dictionary or its receipt. By default this is `runs/source_b2048/tune/done.json`, produced by the [source stages](source.md). Run from the project root with the pinned environment active.

```bash
python -m olivia_lab.native --root runs --datasets ETTh2 --settings full --horizons 192
```

## Expand after checking the first log

```bash
python -m olivia_lab.native --root runs --datasets ETTh2 --settings zero few full --horizons 96 192 336 720 --batch 2048
python -m olivia_lab.native --root runs --datasets all --settings zero few full
```

Use `--source /path/to/tune/done.json` if the checkpoint lives outside this root. `all` selects seven regular panels, including ETTm1 as an additional case. `paper` selects six panels. The launcher can fetch missing benchmark data or reuse the local verified cache. It runs the original model on standardized, channel-independent windows. Fine-tuning uses two epochs and 10% or 100% of the training span. The source checkpoint is copied into the isolated attempt directory each time.

Each run stores `done.json` under `runs/native/<dataset>/<setting>/h<horizon>_b<effective batch>/`. The receipt records MSE, MAE, test coverage, source and data hashes, upstream revision and the selected weights. Check `attempt_01/run.log` for the exact command and epoch summaries. Reruns verify existing weights, log metrics and input identities. Select a new `--attempt` for interrupted jobs. Choose a new experiment root for incompatible inputs. Keep a single process per run.

## Interpretation and cost

- The source loader and native downstream launcher use `drop_last=True`. Compare MSE or MAE only when the exact scored windows match. At ETTh2 H192 and batch 2,048, the native protocol scores 18,432 of 18,823 windows. Use the separate controlled study for all-window comparisons.
- ETTh1 and ETTh2 have only 651 few-shot training examples at H720. A requested batch of 2,048 automatically changes to 217 for this case, yielding three batches per epoch. This historical deviation scores 14,973 out of 15,127 test windows. Zero and full with batch 2,048 score 14,336 out of 15,127. The different test subsets prevent a direct comparison of these native scores.
- For a training request larger than the available training set, the runner caps it at that set size outside the special case above. Empty validation or test loaders cause an error.
- The upstream test routine materializes predictions and targets in host RAM and periodically creates PDFs. Large panels such as Traffic at H720 can require tens of GB of host RAM. A smaller batch alone does not remove that cost. Start with one run and provision storage and memory before launching the complete grid of 84 jobs.
- Keep this native protocol separate from the controlled study. The latter evaluates every window with fixed targets and allows validation-only selection. Exact recovery of the published numbers cannot be inferred from a successful run.
