# Experiment 19 · low-frequency regularization

Does shrinking the slow part of Olivia's correction lower held-out MSE compared with one global blend coefficient? This run isolates that question on the original full-shot baseline. The existing 17 pilot variants stay archived. Experiments 23–28 remain proposals.

## Fixed design

| Item | Choice |
| --- | --- |
| Forecasting panels | ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, Traffic |
| Forecast steps | 96, 192, 336, 720 at the native sampling rate |
| Downstream seeds | 2021, 2022, 2023 using the same tuned source |
| Fits | 84 cells including the completed ETTh2 / 192 / 2021 reference |
| Adaptation | Original joint loss, full training split, 512 context, two epochs, learning rate 0.0008, training batch 2048, evaluation batch 512 |
| Primary comparison | Experiment 19 against global blending, with MSE as the primary metric |
| Other controls | Zero-shot, unblended fine-tuned forecast, unregularized three-band blend |
| Additional metric | MAE on the same windows |

The seven panels are the repository's full-shot `--datasets all` collection. External zero-shot suites and source pretraining corpora use other protocols. Seeds vary downstream optimization only. No variant or seed is selected using test performance.

For each fitted model, let e be the target minus the zero-shot forecast and d be the fine-tuned forecast minus the zero-shot forecast. The slow coefficient is the validation inner product of e and the slow component of d divided by **twice** the slow component's squared norm, clipped to [0, 1]. A negligible denominator gives weight zero. The penalty is applied before clipping. Middle and fast coefficients match the original band blend. The model weights do not change during calibration. Each method uses the same predictions and all test windows.

The fixed middle band spans 12–48 hours inclusive. Forecast lengths count samples, so 96 steps correspond to 96 hours on an hourly panel, 24 hours on ETTm and 16 hours on Weather. At 48 hours or less, only the DC component enters the slow band.

ETTh2 uses the previously examined post-pilot period [14400, 17420). ETTm2 uses its standard test split and measures the same transformer at a finer resolution. Treat both as exploratory. All other panels use their standard chronological test splits. Earlier local test receipts mark the whole panel as previously tested. Check for prior external use separately. ETTh1 and ETTm1 also share a transformer. Keep per-panel outcomes separate and avoid counting overlapping windows or related datasets as independent replicates.

## Run on server2

This installation targets the existing server2 study. It expects the verified frequency release at `~/Mais/Olivia_Server/releases/frequency-6fca7603ff51`, the same env311 environment, the original tuned checkpoint and receipt, pilot192 study and its frequency results.zip. The code pins the source digest and the contents of the pilot lock and CSV. It never calls the source trainer. Missing downstream panel CSVs are fetched and checked through the original data module.

From a repository checkout with Python 3, run `python3 pack_exp19.py` to build the portable ASCII file, or use the supplied Olivia_Exp19_GPU1.py. The four new runtime modules are installed into a separate exp19-all-v1 directory. Use Windows PowerShell at the PS prompt. From an existing SSH shell, first use `exit`. The following block lets you select the downloaded file, even if the browser renamed it.

```powershell
Add-Type -AssemblyName System.Windows.Forms
$f = New-Object System.Windows.Forms.OpenFileDialog
$f.InitialDirectory = "$HOME\Downloads"
$f.Filter = "Experiment 19|Olivia_Exp19_GPU1*.py|Python|*.py"
if ($f.ShowDialog() -eq 'OK') {
    Get-Content -LiteralPath $f.FileName -Raw -Encoding ASCII -ErrorAction Stop |
        ssh.exe -T server2 'python3 -I -B - start'
}
```

For a read-only check of the saved pilot and source after installation, replace `start` with `plan`. The launcher checks physical GPU 1 and the shared worker lock. A busy or inaccessible GPU stops launch. An accepted worker continues after SSH disconnects. Check progress in PowerShell with

```powershell
ssh.exe server2 'cd ~/Mais/Olivia_Server && env311/bin/python -I -B -u releases/exp19-all-v1/exp19_launch.py status'
```

If interrupted, repeat the start block. Valid finished fits, calibration rules and scores are reused. A partially trained new cell can restart its two epochs. Changed input or checkpoint hashes stop the job. A completed archive prevents a second launch. Keep the output directory intact. Use `ssh.exe server2 'tail -n 30 ~/Mais/Olivia_Server/exp19_gpu1.log'` for more detail.

If the overlay is already installed, start or resume with

```powershell
ssh.exe server2 'cd ~/Mais/Olivia_Server && env311/bin/python -I -B -u releases/exp19-all-v1/exp19_launch.py start'
```

After COMPLETE, download the report with

```powershell
scp.exe server2:Mais/Olivia_Server/runs/original/exp19/all_v1/results.zip "$HOME\Downloads\Olivia_Exp19_All_Seeds.zip"
```

## Reuse and interpretation

The runner verifies all matching original-study fit receipts and checkpoint hashes before fitting missing baseline cells. It reads the completed pilot scores directly. Other matching saved frequency rules and scores are also reused. Incompatible or ambiguous prior fits require inspection. The new runner never launches experiments 1–17 or 18 and 20–22. Up to 83 new downstream fits are required to construct the missing forecast corrections. Each uses the same saved source. The extra validation pass computes the frequency coefficients.

The manifest fixes inputs before fitting. All 84 rules and selected validation epochs are locked before the new holdout pass. Score records are saved per cell. The final ZIP is published atomically after checking the full grid.

| File | Contents |
| --- | --- |
| scores.csv | 420 rows, five scores per cell |
| paired.csv | 336 within-cell comparisons against four controls |
| summary.csv | 112 comparisons by panel, horizon and control over three seeds |
| balanced.csv | 28 panel-by-control comparisons with horizons weighted equally |
| records.json, manifest.json | Frozen coefficients, source, selection, provenance and input hashes |

Negative error differences and positive percentage gains favor Experiment 19. Gain is 100 × (control error − Experiment 19 error) / control error. Summary gains use ratios of means. Balanced summaries average horizons within each seed before computing the sample SD of paired differences. Treat three-seed spread as descriptive. For the main analysis filter on global_blend and the replication cohort. Report all prespecified horizons, including negative results.

## Verification

Run `python3 -B -m unittest -v test_exp19 test_exp19_math test_exp19_export test_exp19_launch tests.test_frequency tests.test_metrics` under Linux with the repository dependencies. Tests include synthetic comparisons to the original pilot equations, receipt checks, locking, a simulated interruption and restart, and CPU-only launcher tests using a mock GPU inventory.

## Future research

Experiments 23–28 would respectively vary regularization strength, adapt it to the input, combine it with learned band boundaries, combine it with multiscale decomposition, vary it across lead times and incorporate it into fine-tuning. Review the replication first and reserve separate evaluation data before choosing a follow-up.
