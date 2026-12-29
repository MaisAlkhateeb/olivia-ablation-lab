# Run Olivia on a Linux GPU server from Windows PowerShell

Open **Windows PowerShell** on the computer where `ssh server2` already works. Keep using the PowerShell window for all commands below. You do not need a GitHub token on the server.

The portable package includes `Olivia.ps1` beside `olivia-server.tar.gz`. Extract the outer ZIP, leaving the inner archive intact. If you downloaded the full GitHub repository instead, change to the extracted project's `server` folder. Its PowerShell launcher builds the archive using Windows tar.

## 1. Check the server and preview the plan

From the directory containing `Olivia.ps1`, run the following.

```powershell
.\Olivia.ps1 Check
.\Olivia.ps1 Plan
```

Check transfers the small source bundle into a separate folder under `~/Mais/Olivia_Server/releases`, verifies its SHA-256 and prints the host, free storage and NVIDIA GPU state. Plan prints the study design. Neither command starts training.

This launcher targets a Linux x86-64 workstation with Bash, Python 3.8+, tar, sha256sum, pip or uv, internet access and an NVIDIA driver compatible with the pinned PyTorch CUDA build. It expects permission to run detached jobs on the selected GPU. Use the allocation procedure for your cluster if jobs require a scheduler. Use the GPU index assigned to you, for example `-Gpu 1`. Without that option, the launcher selects an idle visible card with the most free memory at launch and tries to reuse it in later stages. This check does not reserve a GPU.

## 2. Run the first experiment from scratch

```powershell
.\Olivia.ps1 Start
```

The first run creates an isolated Python 3.11 environment under the Olivia workspace, installs PyTorch 2.1.2 with CUDA 11.8, verifies the original files, runs the tests and checks CUDA on two ETTh2 training windows. The job then reconstructs the eleven source groups, pretrains for ten epochs, tunes for two epochs and fits two ETTh2 models. These share the same tuned source, horizon 192, full training split, seed 2021 and batch size 2,048. The only training change is the reconstruction weight from 1 to 0.1.

The source takes substantial time, network bandwidth and disk space. Run `.\Olivia.ps1 Smoke` first if you want only setup and a small GPU check. Wait for Smoke to finish before starting training. The system uses one active worker per workspace.

## 3. Monitor and reconnect

```powershell
.\Olivia.ps1 Status
.\Olivia.ps1 Log
```

Once the launcher returns a process ID and log location, the worker runs in its own session. You can close PowerShell on servers that permit persistent background processes. Use Ctrl+C to leave the live log. Reopen PowerShell in this folder and run Status again. A process ID means the job launched. Look for **start complete** and inspect the log to verify success.

If an interrupted job is no longer running, repeat the same Start command with matching hardware and options. The source saves recovery states every 500 optimizer updates in a temporary modified copy of the training code. Finished stages and downstream fits are verified and reused. An unfinished downstream arm restarts from its shared tuned source. If the logs identify an unusable partial source attempt, `-Attempt 2` preserves it and starts a fresh attempt. Keep the archive unchanged across the study.

## 4. Inspect validation, then freeze and test

```powershell
.\Olivia.ps1 Download
```

Open `validation.csv` in the downloaded ZIP. Compare the validation results under the same selection rule. The original joint selector combines reconstruction and forecast errors. The primary comparison uses the forecast-only selector for both methods. Run Finish only after deciding the complete list to evaluate.

```powershell
.\Olivia.ps1 Finish
.\Olivia.ps1 Status
```

Finish uses the **last successful Start configuration** for this study. It locks those exact fits, evaluates all test windows, and creates the reports. Wait for **finish complete**, then run the following again.

```powershell
.\Olivia.ps1 Download
```

Each ZIP gets a new name in the current local folder. Open `summary.csv` and filter to `contrast = variant` and `method = forecast`. Negative `mean_delta_mse` means the candidate reduced MSE compared with its matched control. Downloads omit model weights and raw data. Reports and model files stay under `~/Mais/Olivia_Server/runs/original`. Logs and launch receipts stay under `~/Mais/Olivia_Server/jobs/original/pilot192`.

## More options

To expand a study before Finish, specify **all** desired arms on the last Start. The first two completed fits will be reused. Use another study name for a new question after locking.

```powershell
.\Olivia.ps1 Start -Variants baseline,lambda_010,lambda_050,lambda_001,forecast_only
.\Olivia.ps1 Plan -Study confirm01 -Datasets paper -Horizons 96,192,336,720 -Settings few,full -Seeds 2021,2022,2023
```

The six paper panels are selected by `paper`. Use `all` for all seven regular panels. Do not start a large grid before reviewing its job count. Use `-Study confirm01` for later commands on that study. The external benchmarks have separate protocols in the GitHub project’s data guide.

To train a grouped-query architecture from random initialization, keep its outputs in a separate model root. Specify the same model and study when checking or downloading.

```powershell
.\Olivia.ps1 Start -Model grouped -Study grouped192 -Variants baseline
.\Olivia.ps1 Status -Model grouped -Study grouped192
```

To reuse a trusted existing tuned source instead, copy its entire `tune` directory with the receipt and its relative weights into `~/Mais/Olivia_Server/import/tune`, or place a single trusted tuned state dictionary in `~/Mais/Olivia_Server/import/tuned.pth`. Supply only one of these. An example for a local directory named `tune` follows. Use a fresh import directory.

```powershell
ssh server2 'mkdir -p Mais/Olivia_Server/import'
scp -r .\tune server2:Mais/Olivia_Server/import/
.\Olivia.ps1 Start -UseExisting -Study reused192
.\Olivia.ps1 Status -Study reused192
```

The original-architecture source can be shared across horizons. Keep a fresh source for changed pretraining architectures. Never use a downstream checkpoint as a tuned zero-shot reference.

## Direct PowerShell commands if local script execution is unavailable

These commands use only OpenSSH and the portable tarball. Keep this directory separate from any previous installation and use the same revision for later commands. The remote commands execute on the server.

```powershell
scp .\olivia-server.tar.gz server2:olivia-server.tar.gz
ssh server2 'mkdir -p Mais/Olivia_Server && mkdir Mais/Olivia_Server/manual-v1 && tar -xzf olivia-server.tar.gz -C Mais/Olivia_Server/manual-v1'
ssh server2 'python3 Mais/Olivia_Server/manual-v1/server/driver.py check'
ssh server2 'python3 Mais/Olivia_Server/manual-v1/server/driver.py start'
ssh server2 'python3 Mais/Olivia_Server/manual-v1/server/driver.py status'
```

After successful validation, use the following in separate steps. Wait for Finish to complete before downloading.

```powershell
ssh server2 'python3 Mais/Olivia_Server/manual-v1/server/driver.py finish'
ssh server2 'python3 Mais/Olivia_Server/manual-v1/server/driver.py status'
ssh server2 'python3 Mais/Olivia_Server/manual-v1/server/driver.py download'
scp server2:Mais/Olivia_Server/jobs/original/pilot192/results.zip .\Olivia_results.zip
```

## Experiments 18–22

Use this workflow after finishing the original `pilot192`. The [research plan](../docs/plan.md#8-experiments-1822) defines the five methods and evaluation periods. The default commands read the 17 locked fits and reuse the original training environment. They never pretrain, tune or fit a network. They score the later ETTh2 period only. The optional `fit-panels` action explicitly trains new downstream models.

### 1. Install a separate copy and preview the plan

Download the updated main branch with **Code → Download ZIP**. Run the following in **Windows PowerShell** at the local `PS C:\...` prompt. Use the same account and `server2` alias as before. If you are inside Ubuntu, enter `exit` first. Keep the original server folder `manual-v1` intact.

```powershell
$zip = Join-Path $HOME 'Downloads\olivia-ablation-lab-main.zip'
if (-not (Test-Path -LiteralPath $zip -PathType Leaf)) { throw "Cannot find $zip" }
scp $zip server2:Mais/Olivia_Server/frequency-v1.zip
if ($LASTEXITCODE -ne 0) { throw 'Transfer failed' }
ssh server2 'cd ~/Mais/Olivia_Server && mkdir frequency-v1 && python3 -m zipfile -e frequency-v1.zip frequency-v1 && cd frequency-v1/olivia-ablation-lab-main && bash server/test_frequency.sh && ../../env311/bin/python -m unittest tests.test_frequency tests.test_frequency_study && bash server/frequency.sh plan'
```

The setup uses a new folder and stops if it already exists. To repeat the preview after installation, use this command.

```powershell
ssh server2 'cd ~/Mais/Olivia_Server/frequency-v1/olivia-ablation-lab-main && bash server/frequency.sh plan'
```

The expected pilot plan has **17 fits and 153 score rows**. Each match includes zero-shot, the selected forecast, global blending, fixed-band blending and experiments 18–22. Plan checks the old fit receipts and never launches GPU work.

### 2. Calibrate and freeze on validation

```powershell
ssh server2 'cd ~/Mais/Olivia_Server/frequency-v1/olivia-ablation-lab-main && bash server/frequency.sh calibrate pilot192 1'
```

Wait for `Frozen` or `Already calibrated`. The command recomputes the validation forecasts from the saved weights. All methods use the original forecast-selected checkpoint. The runner checks the existing control weights before writing a separate frequency lock. Review `~/Mais/Olivia_Server/runs/original/frequency/pilot192/lock.json` before testing.

### 3. Test once on later observations and retrieve the report

```powershell
ssh server2 'cd ~/Mais/Olivia_Server/frequency-v1/olivia-ablation-lab-main && bash server/frequency.sh test pilot192 1'
if ($LASTEXITCODE -ne 0) { throw 'Test failed. Inspect the error before downloading.' }
scp server2:Mais/Olivia_Server/runs/original/frequency/pilot192/results.zip "$HOME\Downloads\Olivia_Frequency_18_22.zip"
```

Open `paired.csv` and filter to `contrast=primary`. The control is `global_blend`. Positive gains mean lower error. A negative `delta_mse` favors the candidate. The ZIP also contains the calibration lock, all matched scores, and the per-seed summary grouped by panel, horizon, setting and backbone. The percentage formula is 100 × (control − candidate) / control. A zero control has no percentage.

Use `bash server/frequency.sh report pilot192` on the server to rebuild a complete report without GPU inference. A repeated test checks the calibration and reuses matching completed scores. Keep the same Python, Torch, NumPy, model code, GPU type, data and weights throughout the study. Use the server's allocated GPU. The launcher checks availability and takes the same worker lock as the original driver. The commands run in the foreground unless you explicitly use a background shell.

### 4. Replicate on additional datasets

This separate, optional step fits 18 downstream models on ETTh1 and Electricity using the saved tuned source. It can take substantially longer than the pilot evaluation. Confirm those test periods are still unused before committing to the study. This command runs the fits and locks the new study in the background. It does not evaluate any test windows.

```powershell
ssh server2 'cd ~/Mais/Olivia_Server/frequency-v1/olivia-ablation-lab-main && (nohup bash server/frequency.sh fit-panels 1 >panels192.log 2>&1 </dev/null &)'
ssh server2 'cd ~/Mais/Olivia_Server/frequency-v1/olivia-ablation-lab-main && tail -n 15 panels192.log'
```

Wait for the log to show the frozen 18-job study. Run each command separately and check that it succeeds before continuing. Expect 162 matched score rows.

```powershell
ssh server2 'cd ~/Mais/Olivia_Server/frequency-v1/olivia-ablation-lab-main && bash server/frequency.sh plan panels192'
ssh server2 'cd ~/Mais/Olivia_Server/frequency-v1/olivia-ablation-lab-main && bash server/frequency.sh calibrate panels192 1'
ssh server2 'cd ~/Mais/Olivia_Server/frequency-v1/olivia-ablation-lab-main && bash server/frequency.sh test panels192 1'
scp server2:Mais/Olivia_Server/runs/original/frequency/panels192/results.zip "$HOME\Downloads\Olivia_Frequency_Panels192.zip"
```

For custom studies use the ordinary `olivia_lab.experiment fit` and `lock` commands first. Then call `python -m olivia_lab.frequency_study plan --root "$ROOT" --study NAME`, followed by the same command with `calibrate`, `test` and optionally `report`. Do not run the original Finish on those new panels first. Use a single writer per workspace if calling Python directly.
