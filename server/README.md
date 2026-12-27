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
