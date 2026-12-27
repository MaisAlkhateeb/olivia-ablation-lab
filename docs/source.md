# Rebuilding the shared Olivia checkpoint

Use a fresh experiment directory to train from random initialization. Keep the resulting source checkpoint fixed when comparing downstream experiments. To reuse an existing tuned model, supply its `tune/done.json` to the downstream command and skip these jobs.

## 1. Prepare the 11 source groups

Run from the repository root in the environment described in the README. Use a persistent experiment root and cache, and fast local scratch space for the matrix files. The example uses Bash on Linux. In Colab, put these shell commands in a `%%bash` cell with the project Python environment active.

```bash
ROOT="$HOME/experiments/olivia-original"
CACHE="$HOME/experiments/olivia-cache"
WORK="/tmp/olivia-original"
python -m olivia_lab.source --stage prepare --root "$ROOT" --cache "$CACHE" --work "$WORK"
```

This reconstruction targets the eleven groups in [Olivia, Table 7](https://arxiv.org/html/2605.17340v2). Its inputs are 42 UTSD-1G shards and the full Wind record from UTSD-12G at [THUML revision 7326ff5](https://huggingface.co/datasets/thuml/UTSD/tree/7326ff5f4578da73d843fd675d760c6c6054017f), plus two [PeMS archives](https://github.com/guoshnBJTU/ASTGNN/tree/main/data). The loader verifies all 45 downloaded objects against the SHA-256 values in [source.py](../olivia_lab/source.py). The PeMS files have a second mirror. A Wind server without range support may transfer most of a large shard. Allow several GB for cached downloads, matrices, checkpoints and recovery files. Check each original provider's access and reuse terms.

| Group | Raw values | Values before windowing |
|---|---:|---:|
| PigCVP | 624,000 | 624,000 |
| KDD Cup 2018 | 2,942,364 | 2,942,364 |
| Temperature Rain | 23,252,200 | 23,252,200 |
| Sunspot | 73,924 | 73,924 |
| Saugeen River Flow | 23,741 | 23,741 |
| Beijing PM2.5 | 3,664,656 | 3,664,656 |
| Australian electricity demand | 1,155,264 | 1,155,264 |
| Pedestrian counts | 3,132,346 | 3,132,346 |
| Wind | 7,397,147 | 7,397,147 |
| PeMS04 | 15,649,632 | 5,216,544 |
| PeMS08 | 9,106,560 | 3,035,520 |
| **Total** | **67,021,834** | **50,517,706** |

Independent series of equal length become columns. The script rejects duplicate item IDs and nonfinite values. It stores the resulting file hashes and counts in `ROOT/records/dataset.json`. The pinned [upstream loader](../upstream/data_provider/data_loader_benchmark.py) reads only the first of three PeMS measurements. Matching raw counts cannot establish exact equivalence to the authors’ private training matrices or weights. This is a reconstruction of the earlier experiment.

## 2. Run the two source stages

Use one CUDA GPU and sufficient host RAM. The unmodified launcher builds multiple splits and large shuffled permutations. For an uninterrupted session run the commands below. Each one prepares missing inputs and validates completed stages before running.

```bash
python -m olivia_lab.source --stage pretrain --root "$ROOT" --cache "$CACHE" --work "$WORK"
python -m olivia_lab.source --stage tune --root "$ROOT" --cache "$CACHE" --work "$WORK"
```

| Stage | Objective | Train windows | Updates per epoch at 2,048 | Epochs | Learning rate |
|---|---|---:|---:|---:|---:|
| Pretrain | Reconstruct 512 inputs | 25,288,695 | 12,347 | 10 | 0.001 |
| Tune | Reconstruction plus summed forecast losses for 1, 96, 192, 336 and 720 | 23,133,644 | 11,295 | 2 | 0.0008 |

The two jobs total 146,060 optimizer updates. Short series can supply reconstruction windows even when the 720-step forecast cannot fit. The source split is chronological, with 90% training and approximately 5% each for validation and test. The upstream code shuffles the training and validation loaders and drops incomplete batches. It selects by validation loss. Both use seed 2021 and AdamW with betas 0.9 and 0.95. The original UTSD constructor requires a `module.` prefix on the pretrain keys. The runner writes a separate copy for tuning and checks exact tensor equality.

The default settings use [the original launcher](../upstream/run.py) and batch size 2,048. A different `--batch-size` changes the update count and stores a separate experiment. A completed stage has a verified relative path, weight digest and input manifest digest in its receipt. Training logs, flags and epoch losses stay beside the checkpoint. Native file order can depend on the filesystem. CUDA results can vary.

## 3. Recovery on Colab or preemptible machines

For a fresh run on a machine that may disconnect, use the following command **in place of** the two commands above. Point `ROOT` and `CACHE` at mounted persistent storage. Use a different `WORK` for each experiment. Run only one session per root.

```bash
python -m olivia_lab.source --stage all --root "$ROOT" --cache "$CACHE" --work "$WORK" --recover-every 500
```

This is a documented implementation change. [Recovery](../olivia_lab/recovery.py) patches a temporary copy of the pinned code, preserves the initial file order, generates the shuffled index tensor without materializing the full Python list, and detaches the running loss statistic. It stores the model, AdamW state, best validation weights, early stopping state, random generators and position in the epoch. The pinned step schedule has no changing state. Two slots alternate after the first update, every 500 updates, before validation and after validation.

Rerun the same command after a disconnect. The runner verifies source files, hashes, options, environment and device before resuming. Completed jobs are skipped. The previous slot is tried if the latest one fails verification. To intentionally restart an interrupted stage, keep its prior files and select a new number such as `--attempt 2`. An interrupted **native** run has no minibatch recovery and needs a new attempt. A changed source revision, manifest, architecture or pretraining design deserves a fresh experiment root. Keep old records for comparison.

## 4. Freeze and share the same source across comparisons

Use `ROOT/source_b2048/tune/done.json` as the downstream checkpoint receipt. All horizons and downstream variants can start from this one model. Archive the pretrain and tune directories with `records/dataset.json` outside version control. Treat legacy runs as separate baseline generations when their data or model hashes differ. Do not submit private paths, logs or weight files to Git.
