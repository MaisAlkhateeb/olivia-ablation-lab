# Last-window transfer checks

These optional zero-adaptation checks score one frozen source checkpoint on external collections. They provide point forecast diagnostics. They do **not** reproduce the GIFT-Eval leaderboard, official rolling origins, probabilistic metrics or Olivia's published external results. Keep the outputs separate from the seven CI panels.

## Run a small check first

Use a root that already contains `source_b2048/tune/done.json`. Add `--source /path/to/tune/done.json` for a separate trusted source. The command prepares and verifies each selected collection, then evaluates it. Use `--device cpu` for small checks without CUDA.

```bash
python -m olivia_lab.external --root runs --group gift --only jena_weather --device cuda
python -m olivia_lab.external --root runs --group gluonts --only m4_hourly --device cuda
```

Remove `--only` to evaluate all seven GIFT groups or all six GluonTS datasets in the [data guide](datasets.md). The following command expands the GIFT sweep to every top-level group in the pinned archive. Each loadable subfolder receives its own score, even if its frequency differs from the other variants.

```bash
python -m olivia_lab.external --root runs --group gift-all --batch 128 --device cuda
```

Some external series may overlap the source corpus, particularly Saugeen, KDD Cup and Temperature Rain. A frozen model can still have seen related histories during pretraining. Establish source disjointness separately before claiming transfer to unseen data. Keep external test scores out of checkpoint and variant selection.

## Fixed protocol

1. **Choose the horizon before scoring.** GIFT uses the [short-term prediction lengths](https://github.com/SalesforceAIResearch/gift-eval/blob/main/src/gift_eval/data.py) in samples. Monthly, weekly, daily, hourly, minute and second frequencies use 12, 8, 30, 48, 48 and 60 respectively. M4 annual, quarterly, monthly, weekly, daily and hourly series use 6, 8, 18, 13, 14 and 48 respectively. GluonTS uses the prediction length in each stored metadata file, including the two locally defined Monash splits.
2. **Hold out the last H samples** from each target channel of each GIFT record or GluonTS test entry. Some GluonTS recipes already provide several origins for the same underlying series. Every supplied test row counts once. A multivariate row has shape channels × time. Variables are predicted independently. Calendar fields and covariates are ignored.
3. **Transform the history alone.** Keep at most the previous 512 samples. Compute their finite mean and population standard deviation, using 1 for a zero standard deviation. Forward-fill internal gaps. Replace leading gaps and left padding with the observed mean. Center and scale using these history statistics. The trained model retains its own RevIN. Skip channels lacking finite history or any finite held-out value.
4. **Predict once in evaluation mode.** Use the shortest available head in 1, 96, 192, 336, 720 covering H. Keep the first H predictions. Undo the external scaling. Exclude missing target elements from both metrics. No target values enter normalization or the model.
5. **Pool all finite target points per folder** in their original units. With $N$ scored points, NRMSE is $\sqrt{\sum_i (p_i-y_i)^2/N}/(\sum_i |y_i|/N)$. This is a ratio. sMAPE in percent is $200\sum_i |p_i-y_i|/(|p_i|+|y_i|)/N$, treating a zero-over-zero term as zero. A zero mean absolute target makes NRMSE undefined, recorded as JSON null. Both metrics are null if nothing is scored. Larger-scale series can dominate the pooled squared error.

Results live under `runs/external_scores/{gift,gluonts}/<name>/<digest>.json`. The filename identifies the source weights, data manifest, evaluation code, batch size, device and Torch version. A finished dataset is reused on re-entry with the same configuration. Each result records the selected head and horizon, counts of entries, channels, scored windows and points, exclusions, padded steps and filled steps. To inspect the protocol offline, run `python -m unittest -v tests.test_external`. These tests use synthetic native-format files and controlled forecasts.
