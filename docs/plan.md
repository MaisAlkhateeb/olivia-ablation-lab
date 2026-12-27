# A research plan for one change at a time

## 1. Define the question before fitting

Does reducing reconstruction pressure improve ETTh2 forecast MSE without erasing the MAE benefit of adaptation? Use the previous ETTh2 run as a **discovery sample**. Its test scores are already known. Reserve fresh time periods or untouched panels for confirmation.

| Horizon | Historical zero MSE | Historical full MSE | Full minus zero | Full minus zero MAE |
|---:|---:|---:|---:|---:|
| 96 | 0.277336 | 0.281916 | +0.004580 | −0.009282 |
| 192 | 0.327402 | 0.340895 | +0.013493 | −0.006104 |
| 336 | 0.351727 | 0.360062 | +0.008335 | −0.003255 |
| 720 | 0.395069 | 0.389565 | −0.005504 | −0.008163 |

These are roundings from the completed comparison report. Few-shot 720 used 217 windows per batch because the training set had only 651 windows, giving three updates per epoch. The native batch-size result and all-window result are different measurements. The formulas below use complete windows.

For error $e$, $\mathrm{MSE}=\mathrm{MAE}^2+\mathrm{Var}(|e|)$. At 192, the fall in MAE squared is about 0.00465. The variance of absolute errors increases by about 0.01814. Inspect which channels and forecast leads drive that increase. This identity alone cannot show that the model overfits or that gradients conflict.

## 2. Rebuild and audit once

1. Run the unit tests and ETTh2 smoke check. Verify the 11 input groups in the [source guide](source.md).
2. Train the original model from random initialization. Retain the pretraining and tuning receipts, file order, weights, logs, source data manifest and software versions.
3. Use [native replication](native.md) for original-code comparability. Keep those scores in their own directory. In particular, the authors’ implementation drops the final partial test batch. Their article does not identify every evaluation detail.
4. Use the controlled baseline for all ablations. For each seed the runner resets the source weights and per-epoch random generators. Source seed 2021 stays fixed. Replicated downstream seeds only measure variation conditional on this checkpoint.
5. The original 512-sample context, 64-sample patch and stride, and five heads remain unchanged. Downstream seeds and the validation protocol intentionally differ from the historical random stream. The supervised loss is $L_f+\lambda L_r$ with original $\lambda=1$. Here $L_f$ is forecast MSE and $L_r$ is reconstruction MSE.

## 3. Run the following comparisons in order

Use the **same study** for adding configurations on validation. Each control is added automatically. An earlier winner is never silently combined with the next proposed change. Details of each method are in [the variant guide](variants.md).

| Stage | Values for the variants field | Primary question |
|---|---|---|
| A | `baseline` | Holding all weights fixed, does the validation objective or allowing epoch zero change the selected model? |
| B | `lambda_010` | Does reducing the reconstruction coefficient from 1 to 0.1 help? |
| C | `lambda_050 lambda_001 forecast_only` | Is a fixed level of auxiliary supervision robust? |
| D | `adaptive project` | Does the forecast gradient benefit from limiting or projecting conflicting reconstruction gradients? |
| E | `output_only shared_only shared_lr` | Is shared-transform drift responsible for the change? |
| F | `anchor_q protect_low` | Does restricting low-frequency transform drift help beyond an unrestricted anchor? |
| G | `pool_64 pool_multiscale` | Do 32, 64 and 128 sample windows help at matched parameter count? |
| H | `query_shared query_distinct query_free` | Can the resonators learn useful differences after source training? |
| I | [Separate source experiment](#6-rebuild-with-modified-attention) | Do separate local queries help when present from the first training step? |

The runner saves both trained epochs. **Joint** selects the smallest validation forecast plus reconstruction MSE among trained epochs. **Forecast** uses only forecast MSE among those same epochs. **Fallback** additionally allows epoch zero. These three policies use the same validation windows. The primary comparison for B to H is forecast versus forecast for the declared control. Evaluate the alternative selectors as explicit secondary comparisons.

## 4. Measure whether the correction is useful

Let $z$ be the tuned zero-shot forecast, $f$ the adapted forecast, $e=y-z$ and $d=f-z$. Then

$$\Delta\mathrm{MSE}=\mathbb{E}[d^2]-2\mathbb{E}[ed].$$

A large update helps only if it corrects enough of the original error. Each set of contributions by lead, channel or spectral band sums separately to the observed change. The runner checks this identity.

The global correction is $z+\alpha d$. Choose $\alpha=\mathrm{clip}_{[0,1]}(\sum ed/\sum d^2)$ on validation forecasts only. A zero denominator returns the zero-shot forecast. The spectral correction learns a separate coefficient in three orthogonal Fourier bands along the forecast axis. Band indices 1, 2 and 3 correspond to DC and periods over 48 samples, 12 through 48 samples, and under 12 samples. These units are time steps. At 15-minute resolution, 48 samples equal 12 hours. Reusing thresholds tests a sample-based hypothesis.

The scalar and band corrections change only the forecasts. They use the forecast-selected trained epoch. Their coefficients are fitted and hashed before test access. Examine shrinkage versus forecast, then multiband versus shrinkage. A lower validation loss from fitting extra coefficients is insufficient evidence of generalization.

## 5. Confirm on a fixed grid

Use a different study name for a confirmatory run. Before viewing its outcomes, record the variants, metric, datasets and exclusion rules. A recommended first confirmation uses three adaptation seeds and both settings. Select only a short list on pilot validation. A full seven-panel grid with 17 variants, four horizons, two settings and three seeds entails **2,856 fits**. Plan first.

```bash
python -m olivia_lab.data --root "$ROOT" --datasets all
GRID=(--root "$ROOT" --study confirm01 --datasets paper --horizons 96 192 336 720 --settings few full --seeds 2021 2022 2023 --variants baseline lambda_010)
python -m olivia_lab.experiment plan "${GRID[@]}"
python -m olivia_lab.experiment fit "${GRID[@]}"
python -m olivia_lab.experiment lock "${GRID[@]}"
python -m olivia_lab.experiment test --root "$ROOT" --study confirm01
python -m olivia_lab.report --root "$ROOT" --study confirm01
```

Run one writer per study. Use separate study directories for independent jobs. The lock freezes only its explicitly listed entries and their controls. Code, source, data hashes and environment must match. Partial evaluation cannot produce a complete comparison table. Report all prespecified horizons, including 720. Keep mean paired MSE as primary, with MAE, compute and per-seed variability alongside it. For a balanced grid, weight each horizon equally within a dataset and then each dataset equally, separately for few and full. Do not declare statistical significance from three seeds or treat overlapping windows as independent. A future uncertainty analysis should jointly resample contiguous origins across channels, accounting for horizon overlap.

## 6. Rebuild with modified attention

The stock query copies the token mean for every resonator. The source experiment uses $q_m=|G_m|^{-1}\sum_{i\in G_m}z_i$ for four consecutive groups of two tokens each. No parameters are added. A modified copy is generated outside the original repository. Its local revision tag, before and after code, and file hashes are recorded. Keep the unmodified project and this derived copy in separate output roots.

```bash
python -m olivia_lab.branch --dest "$HOME/olivia-grouped-code"
cd "$HOME/olivia-grouped-code"
GROUP="$HOME/olivia-grouped-runs"
python -m olivia_lab.bootstrap
python -m olivia_lab.source --root "$GROUP" --stage all --cache "$ROOT/source_cache"
python -m olivia_lab.experiment fit --root "$GROUP" --study query_origin --variants baseline
python -m olivia_lab.experiment lock --root "$GROUP" --study query_origin --variants baseline
python -m olivia_lab.experiment test --root "$GROUP" --study query_origin
python -m olivia_lab.report --root "$GROUP" --study query_origin
```

Run the same baseline protocol on the original project. Use matching training files and order, source and downstream seeds, batch sizes and recovery mode. Verify these in the source receipts. The two architectures require distinct pretraining and tuning. Do not pass old plain weights to a changed architecture or add downstream query variants to the grouped experiment. Compare the grouped zero-shot scores with the original zero-shot scores, then compare their matched forecast-selected downstream scores. A benefit would support the **whole training pipeline** with grouped queries. It would not isolate which source stage caused the gain.

## 7. Follow-up work

A protected frequency penalty is a first test of selective harmonization. A matched multiscale history adapter is a first test of multiple resolutions. Further questions include domain-specific spectral divergence measured on training data, exact preservation of selected Fourier pairs, cross-component error cancellation, and jointly learned scale selection. They require separate designs and evidence before any novelty or accuracy claim.
