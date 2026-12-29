# Olivia ablation lab

A reproducible workflow to rebuild Olivia from random initialization and measure **one change at a time**. Start with **ETTh2 at 192 steps**. In the earlier all-window experiment, full-shot adaptation raised MSE by 4.12% while lowering MAE. This is the clearest place to test why the two metrics disagree.

[Windows PowerShell and Linux GPU server](server/README.md) · [Colab notebook](notebooks/Olivia_Study.ipynb) · [Research plan](docs/plan.md) · [Source training](docs/source.md) · [Datasets](docs/datasets.md) · [Ablations](docs/variants.md) · [Original launcher](docs/native.md) · [External benchmarks](docs/external.md)

## Experiments 18–22

The ETTh2 H192 pilot found that fixed-band blending reduced test MSE relative to global blending in **4 of 17** matched comparisons. The follow-up keeps global blending as the primary control. It tests freezing or shrinking the slow correction, learning frequency boundaries, using multiscale averages, and fitting frequency weights by forecast lead.

[Methods and evaluation plan](docs/plan.md#8-experiments-1822) · [Run from Windows PowerShell on server2](server/README.md#experiments-1822) · [Calibration code](olivia_lab/frequency.py)

For an existing locked `pilot192`, use the separate frequency runner to reuse all 17 fits on later ETTh2 observations. The optional ETTh1 and Electricity study fits only new downstream models. Both workflows leave the original results in place.

## Start from Windows PowerShell

Download and extract the project ZIP. From its root, run the following on the Windows computer where the SSH alias `server2` is configured. The launcher transfers the source and sets up a separate environment on the server.

```powershell
Set-Location .\server
.\Olivia.ps1 Check
.\Olivia.ps1 Start
.\Olivia.ps1 Status
```

The detached job runs the original pretraining and tuning stages, then compares two loss weights on ETTh2 at 192 steps using validation only. Once the job completes, use `.\Olivia.ps1 Download` to review validation and `.\Olivia.ps1 Finish` to lock the planned runs and test them. Download the final reports after Finish completes. See the [server guide](server/README.md) for GPU selection, recovery, checkpoint reuse and more datasets.

## Start in Colab

1. While signed in to GitHub, choose **Code → Download ZIP**. Extract a copy of the notebook from the ZIP’s `notebooks` folder. Keep the original ZIP.
2. Open [Colab](https://colab.research.google.com/), select **File → Upload notebook** and choose the notebook. For training, select a GPU under **Runtime → Change runtime type**.
3. Leave **ACTION** on **checks**. Choose **Run all**, then upload the project ZIP when prompted. The checks run on CPU and do not mount Drive.
4. For a completely fresh model, leave **USE_EXISTING** off. Select **prepare**, **pretrain**, and **tune** in order, choosing **Run all** after each change. Save the same settings between sessions. The source model is shared by all downstream runs.
5. For an existing source, skip step 4 and select **USE_EXISTING**. Point **EXISTING** at the trusted tuned checkpoint receipt. Old experiment folders are never training destinations.
6. Run **data**, **smoke**, then **fit**. Review validation scores. Start with `baseline lambda_010`. Add controls by changing **VARIANTS** and rerunning **fit**. Matching completed fits are reused. A partially trained downstream arm restarts from the shared tuned checkpoint.
7. List the exact study to evaluate before choosing **lock**. Then select **test**. The notebook saves comparison tables under the study folder on Drive. **Report** recreates the tables.

Training the source requires substantial GPU time and storage. A single Colab session may end early. Read [recovery instructions](docs/source.md) first. The notebook uses periodic recovery by default. A dedicated GPU server is preferable for the larger grids.

## Replication status

| Evidence | Scope |
|---|---|
| [Historical run](references/etth2_historical.csv) | All 12 ETTh2 results from the supplied completed comparison, rounded to six decimals |
| [Published comparisons](references/olivia_tslib.csv) | 64 horizon-specific MSE/MAE pairs in Tables 9, 12 and 13 of [Olivia](https://arxiv.org/html/2605.17340v2) |
| Source | Reconstruct eleven input groups. Pretrain for ten epochs and tune all five output heads for two epochs |
| Main benchmark | Six reported TSLib panels, plus ETTm1 as an extension. Four horizons, zero-shot, 10% few-shot and full-shot |
| External evaluation | Downloaders for six GluonTS datasets and GIFT-Eval, including all seven groups reported in Table 8. The separate last-window evaluator uses documented local conventions |
| New improvements | Code and tests. The repository contains no new benchmark claims |

## Run on Linux with one GPU

From the project root, use CPython 3.11. A CPU is sufficient for the unit tests. For a CPU installation use the CPU wheel index in the first pip install command.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m olivia_lab.bootstrap
OMP_NUM_THREADS=1 python -m unittest discover -v
ROOT="$HOME/olivia-runs"
python -m olivia_lab.data --root "$ROOT" --datasets ETTh2
python -m olivia_lab.smoke --root "$ROOT" --variants baseline lambda_010
```

The smoke check uses two ETTh2 training windows and a single update. No results are registered. The full rebuild starts below. A previous tuned checkpoint can be supplied with `--source /path/to/tune/done.json` to the downstream commands instead of running source training.

```bash
python -m olivia_lab.source --root "$ROOT" --stage all
python -m olivia_lab.experiment plan --variants baseline lambda_010
COMMON=(--root "$ROOT" --study pilot192 --datasets ETTh2 --horizons 192 --settings full --seeds 2021)
python -m olivia_lab.experiment fit "${COMMON[@]}" --variants baseline
python -m olivia_lab.experiment fit "${COMMON[@]}" --variants lambda_010
python -m olivia_lab.report --root "$ROOT" --study pilot192
```

Inspect `validation.csv`. Freeze the complete list of methods before evaluating the test split.

```bash
python -m olivia_lab.experiment lock "${COMMON[@]}" --variants baseline lambda_010
python -m olivia_lab.experiment test --root "$ROOT" --study pilot192
python -m olivia_lab.report --root "$ROOT" --study pilot192
```

Every pilot includes a tuned zero-shot reference. The controlled runner evaluates all windows in order, freezes validation decisions, and includes the unadapted model as an optional fallback. Use [the native launcher](docs/native.md) separately for the authors' original shuffled validation and incomplete batch handling. Do not pool the two protocols.

## Where to find the answers

Open `ROOT/studies/pilot192/summary.csv`. Filter to **variant** and **forecast** for the main matched contrasts. Negative error differences favor the candidate. Positive percentage gains also favor the candidate.

| File | Contents |
|---|---|
| `validation.csv` | Per-epoch forecast, reconstruction and parameter counts, resource use and selected epochs |
| `lock.json` | Allowed jobs and hashes of the fitted rules and checkpoints through their receipts |
| `scores.csv` | MSE, MAE and absolute-error variance for each evaluation method with available paper and historical references |
| `paired.csv` | Matched controls, absolute changes and percentage gains per seed |
| `summary.csv` | Mean paired differences, seed standard deviations and counts of wins, kept separate by horizon and dataset |
| `attribution.csv` | How much each lead, channel and frequency band contributes to the change in MSE |
| `fit.json` in each job | Train diagnostics, timings, checkpoint hashes, validation choices and blend coefficients |

## Provenance

The [upstream directory](upstream) contains a verified subset of [TSTS13/Olivia](https://github.com/TSTS13/Olivia/tree/a7fffbfdf2ad98f661e0a652021b97b36e8496ea) under its [Apache 2.0 license](upstream/LICENSE). The 25 files are unmodified. Figures and unrelated assets are omitted. The lab code, controls and reports are independent research additions. See the [published paper](https://proceedings.mlr.press/v306/fei26b.html). No dataset, access token, experiment log or model weight is committed. Respect each dataset’s access and redistribution terms.
