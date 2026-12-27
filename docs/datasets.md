# Data guide

Use an experiment root outside the checkout. The examples use a writable local directory. In Colab, choose a directory on Drive to preserve the source checkpoints and the data manifests. Training from scratch starts with the [11 source datasets](source.md). These commands prepare the separate evaluation collections.

## Step 1. Recreate the ETTh2 panel

```bash
ROOT="$HOME/olivia-runs"
python -m olivia_lab.data --root "$ROOT" --datasets ETTh2
```

The command reads or creates `$ROOT/benchmarks/ETTh2.csv` and `ETTh2.json`. Compare the recorded SHA-256 with the original reproduction before claiming an exact match.

```text
a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b
```

Start with the 192-step experiment. This gives 18,823 test windows. The original batch size of 2,048 retains only 18,432 with incomplete batches dropped. In a variable-major dataset, those 391 omitted windows all come from the final variable. Always compare variants on identical origins and channels.

## Step 2. Expand to the TSLib matrix

```bash
python -m olivia_lab.data --root "$ROOT" --datasets paper
python -m olivia_lab.data --root "$ROOT" --datasets all
```

`paper` covers all six datasets in Tables 9 and 12 of the [Olivia paper](https://arxiv.org/html/2605.17340v2). Table 13 gives full-shot scores for ETTh2, ETTm2, Weather and Traffic only. `all` also includes ETTm1 as an extension. A new result for a missing paper cell has no direct published comparator.

| Dataset | Cadence | Variables | File rows | Training | Validation | Test | Test windows at H = 192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 60 min | 7 | 17,420 | 8,640 | 2,880 | 2,880 | 18,823 |
| ETTh2 | 60 min | 7 | 17,420 | 8,640 | 2,880 | 2,880 | 18,823 |
| ETTm1 | 15 min | 7 | 69,680 | 34,560 | 11,520 | 11,520 | 79,303 |
| ETTm2 | 15 min | 7 | 69,680 | 34,560 | 11,520 | 11,520 | 79,303 |
| Weather | 10 min | 21 | 52,696 | 36,887 | 5,270 | 10,539 | 217,308 |
| Electricity | 60 min | 321 | 26,304 | 18,412 | 2,632 | 5,260 | 1,627,149 |
| Traffic | 60 min | 862 | 17,544 | 12,280 | 1,756 | 3,508 | 2,859,254 |

The [original CI loader](https://github.com/TSTS13/Olivia/blob/a7fffbfdf2ad98f661e0a652021b97b36e8496ea/data_provider/data_loader_benchmark.py) fixes ETT boundaries at 12, 16 and 20 months of 30 days each. It ignores the remaining rows. The other panels use 70% for training and 20% for testing, both rounded down. Validation uses the balance. The forecast horizon counts observations. At H = 192 the ETTh2 forecast covers eight days and the ETTm2 forecast covers two days. Convert spectral periods into physical time before comparing frequencies across datasets.

For a training split of length T, fraction p, context 512, horizon H and C variables, the training count is C × max(0, floor((T − 512)p) − H + 1). Validation and test use C × max(0, split length − H + 1), borrowing the preceding 512 observations as history. The upstream scaler fits each variable on the **entire training split**, including when p = 0.10. Restricting scaling to the observed training prefix would change that protocol and should be a separate experiment.

At H = 720 with p = 0.10, each hourly ETT panel has 651 examples. Use three batches of 217 for this special case. Record this departure from the 2,048 default. During validation and testing, retain the final partial batch. Overlapping windows share observations, so treating each window as an independent statistical replicate would overstate precision.

### Data provenance and imports

The downloader uses [ETDataset from the ETT authors](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small) and a pinned [Timeseries-PILE Autoformer mirror](https://huggingface.co/datasets/AutonLab/Timeseries-PILE/tree/2cc8d1cff846915f9f35020ccdec2f4a6c4da630/forecasting/autoformer) for Weather, Electricity and Traffic. All seven panels total roughly 265 MB of CSV data. The program verifies fixed SHA-256 values for downloaded ETTh2, Electricity and Traffic. For each panel it checks shape, column structure, parseable timestamps and finite values. It records the source and digest and rechecks the digest when the data command repeats. It preserves row order and records irregular intervals. ETT requires regular intervals. It applies no interpolation, outlier replacement or scaling at import.

To use an extracted copy from the [authors' archive](https://github.com/TSTS13/Olivia/blob/a7fffbfdf2ad98f661e0a652021b97b36e8496ea/README.md), choose a separate root and point the command at the folder containing the CSVs. The importer requires exactly one matching file for each panel, searches recursively and refuses ambiguous copies.

```bash
python -m olivia_lab.data --root "$HOME/olivia-archive" --datasets paper --source-dir /path/to/extracted-panels
```

Matching filenames are `ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv`, `weather.csv`, `electricity.csv` and `traffic.csv`. Different local bytes are recorded as a new dataset version. A matching shape cannot establish that a mirror matches the authors' original archive. Compare digests within each paired study. Respect upstream terms and keep raw data out of Git.

## Step 3. Prepare external zero-shot checks separately

```bash
python -m olivia_lab.data --root "$ROOT" --external gift --only M_DENSE
python -m olivia_lab.data --root "$ROOT" --external gluonts --only solar_nips
python -m olivia_lab.data --root "$ROOT" --external both
python -m olivia_lab.data --root "$ROOT" --external gift-all
```

- `gift` prepares the seven Table 8 groups from [Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0). These are M_DENSE, LOOP_SEATTLE, SZ_TAXI, bizitobs_application, bizitobs_l2c, bizitobs_service and jena_weather. The data retain native Arrow files and nested frequency variants. Use `gift_paths(root, name)` to enumerate loadable folders.
- `gift-all` expands to the entire 1.59 GB archive. There are 28 top-level dataset folders at this revision, counting the six M4 frequencies separately. The paper describes 23 datasets. Some of the additional folders share names or source series with pretraining, including Saugeen and Temperature Rain. Screen overlaps and exclude them from claims about unseen data.
- `gluonts` uses the pinned [GluonTS recipes](https://github.com/awslabs/gluonts/blob/v0.16.0/src/gluonts/dataset/repository/datasets.py) for solar_nips, fred_md, wiki2000_nips and m4_hourly. External GluonTS servers may change independently of the package. Two names in Table 2 lack native recipes in GluonTS 0.16.0. The importer converts the original Monash [elecdemand](https://zenodo.org/records/3903233) and [oikolab_weather](https://zenodo.org/records/5184708) TSF files into GluonTS format and reserves the final 48 steps for each. This local choice covers one day and two days respectively. The paper does not establish these exact splits.
- `both` prepares all 13 groups that appear in Tables 2 and 8. It can be combined with `--datasets all` for the panels. To prepare the full catalog use `--datasets all --external gift-all` and then `--external gluonts`. Previously verified files are reused.

Every external group is staged under `$ROOT/external/{gift,gluonts}` with an `olivia_source.json` inventory. External tasks have their own forecast lengths, sampling frequencies and metrics. Keep their NRMSE and sMAPE apart from the standardized CI panel scores. The exported Olivia CI class has no matching GluonTS or GIFT-Eval evaluation recipe. Record context padding, missing-value handling, origin selection, forecast head, frequency and metric aggregation before comparing external results to the paper.
