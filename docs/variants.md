# Measuring one change at a time

These are **downstream experiments**. A scratch run initializes Olivia, pretrains it and tunes the source model once. Each arm starts again from that same source checkpoint. No arm inherits a parent's fitted weights. “Parent” identifies the matched comparison. It can share the same validation and test windows, optimizer schedule, source digest, downstream training fraction, batches and seed.

## Recommended order

Begin with ETTh2 at 192 steps. Keep all data and selection choices fixed between the parent and child. Compare forecast-only and joint validation selection on the **same** baseline trajectory before changing the training rule. Include epoch zero to measure the benefit of staying at the source model. Also report which trained epoch won without that fallback, since a tie at epoch zero can hide negative transfer.

| Question | Arm | Compare with | Single change |
|---|---|---|---|
| What does the unchanged objective do? | `baseline` | Source zero-shot | Adapt with both losses |
| Is reconstruction overweighted? | `lambda_050`, `lambda_010`, `lambda_001`, `forecast_only` | `baseline` | Set the auxiliary coefficient to 0.50, 0.10, 0.01 or 0 |
| Can gradient-aware weighting help? | `adaptive` | `baseline` | Clip auxiliary weight on conflict |
| Does the conflicting direction matter? | `project` | `baseline` | Remove the opposing auxiliary component |
| Which blocks need adaptation? | `output_only`, `shared_only` | `baseline` | Freeze the complementary block |
| Is the shared step too large? | `shared_lr` | `baseline` | Multiply shared learning rate by 0.1 |
| Does the history transform drift too far? | `anchor_q` | `baseline` | Add normalized transform drift penalty |
| Which frequencies need protection? | `protect_low` | `anchor_q` | Restrict the same penalty to low frequencies |
| Does a history adapter help? | `pool_64` | `baseline` | Add a two-parameter residual from 64-sample averages |
| Does scale diversity help? | `pool_multiscale` | `pool_64` | Average the same adapter across scales 32, 64 and 128 |
| Does a learned query shift help? | `query_shared` | `baseline` | Add one learned vector per layer |
| Do distinct queries help at matched capacity? | `query_distinct` | `query_shared` | Split offsets with fixed signs |
| Is more query freedom useful? | `query_free` | `query_distinct` | Add independent residuals per resonator |

The registry is in [variants.py](../olivia_lab/variants.py). Use the same selection rule for each comparison. Compare both gradient-aware arms with the best *validation-selected* fixed coefficient as a second check. Predefine the candidates, seeds, horizon set and reporting rule before consulting the test scores. If any change requires a new source initialization, repeat the source stage for each seed and pair the downstream runs within each source seed.

## Objective and gradients

For normalized dataset history $x$, target $y$, forecast $p$ and reconstruction $r$, define $F=\operatorname{MSE}(p,y)$ and $R=\operatorname{MSE}(r,x)$. The stock CI objective is $F+R$. The fixed-weight arms use $F+\lambda R$. Zeroing the coefficient still runs the original forward path, preserving dropout draws for matched batches.

The shared block contains RevIN, the history transform and input projection. The output block contains the active horizon head and its Restorer. Inactive heads, patch embedding, positional parameters, encoder, decoder and reconstruction head stay frozen. The query experiments add trainable offsets to the otherwise frozen attention layers. The optimizer uses AdamW with $\beta=(0.9,0.95)$ and $\epsilon=10^{-8}$, excluding biases and LayerNorm parameters from decay. Freezing inactive heads leaves the active gradient unchanged for the supported dedicated horizons.

From **one** stochastic forward pass, let $f=\nabla_s F$, $a=\nabla_s R$ on shared parameters $s$, $d=f^\top a$, $u=\lVert f\rVert^2$.

- `adaptive` uses $g=f+\lambda a$ with $\lambda=\min(1,u/(-2d))$ when $d<0$ and $u>0$. Otherwise $\lambda=1$. Hence $f^\top g\geq u/2$.
- `project` uses $g=f+a-\min(d,0)f/u$ for $u>0$, falling back to $f+a$ when $u=0$. Hence $f^\top g\geq u$. The logged scalar loss is the unprojected sum. The gradient update is a vector rule.

Both leave the output gradient at $\nabla_o F$. The controller exposes the norms, dot product, cosine, negative-dot indicator, chosen weight, projection coefficient and raw slope. These bounds concern a sufficiently small step along $-g$. AdamW moments, decay and finite step size can change the effective direction. Judge performance on chronological validation and held-out predictions. A smaller joint training loss alone cannot identify the mechanism behind the ETTh2 results.

## Spectral and multiscale controls

Let $Q_0$ be the source history transform and $Q$ the adapted transform, with $D=Q-Q_0$ and history length $T$. Penalizing the realized matrix avoids conflating movement of individual reflection vectors with a changed transform.

- `anchor_q` adds $0.1\lVert D\rVert_F^2/T$ to the baseline objective.
- `protect_low` adds $0.1\sum_{k=1}^{8}\lVert(\mathcal F D)_{k,:}\rVert^2/8$, where $\mathcal F$ is the orthonormal Fourier transform along the output dimension. Positive bins and their conjugates contribute equally, so this normalizes over 16 real directions. With 512 samples these frequencies correspond to periods of 64–512 samples. DC is excluded. This is soft protection of the transformed output subspace relative to the source. It cannot guarantee retention after the separate input projection. Both controls rebuild $Q$ once more per update, increasing compute.

The pooling adapter operates on the observed RevIN-normalized history $z$ before $Q$. For each scale $s$, repeat non-overlapping block means back to input length to form $P_s z$. The adapter returns

$$z+\frac{1}{|S|}\sum_{s\in S}\tanh(a+b\sqrt{\operatorname{mean}((P_s z)^2)+10^{-8}})P_s z.$$

Both scalars start at zero, shared across scales. Each window and channel supplies its own strength. The original 64-step FFT patch path remains intact. Because the means are nested, the coarse scales add an inductive bias and can duplicate information. A gain here would motivate separate experiments with true parallel patch tokenizers and matched compute.

## HarmonicAttention controls

The [pinned attention implementation](../upstream/layers/Attention.py) repeats the token mean across $M$ resonators. With attention dropout disabled, identical queries give identical extraction columns. Each head then mixes tokens through a rank-at-most-one matrix before the residual path and output projection. This observation applies within a head.

Each experiment uses the original unscaled logits and interaction orientation. For query $m$ in a layer with feature dimension $D$, set $q_m=\bar z+C_m\odot b+e_m$.

- `query_shared` has all $C_m=1$ and $e_m=0$.
- `query_distinct` fixes one negative sign in every column of $C$ and assigns those signs evenly across rows using a private seeded generator. Each column sums to $M-2$, which allows $b$ to receive a first-step gradient with the stock $M=4$. The codes are buffers retained in checkpoints. Both controls train $D$ scalars per layer.
- `query_free` additionally learns all $M D$ entries of $e$. Any gain can include a capacity effect.

All trainable offsets start at zero, matching the original forecast exactly in real arithmetic. Distinct offsets can still produce redundant extraction directions. To investigate specialization, record the singular values of the effective token operator and responses to sinusoidal perturbations on a training or validation subset before claiming a mechanism. Offsets in this project are introduced during downstream adaptation. Testing different attention during source pretraining is a separate research question.

## Verification

Run `python -m unittest -v tests.test_variants` from the project root. Tests instantiate a reduced, randomly initialized version of the actual upstream network on CPU. They check the parent graph, directional bounds, initial prediction, one-step baseline parity with stock loss and AdamW, trainable scopes, parameter matching, finite gradients and strict checkpoint restoration. These are implementation checks. Benchmark scores require trained checkpoints and real evaluation data.
