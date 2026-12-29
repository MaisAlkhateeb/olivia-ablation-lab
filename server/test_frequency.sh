#!/usr/bin/env bash
# Exercise argument handling, worker exclusion and real GPU selection logic
# using simulated nvidia-smi and module launches under an isolated HOME.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
export HOME="$temp/home with spaces" PATH="$temp:$PATH" CALLS="$temp/calls"
unset CUDA_VISIBLE_DEVICES
base="$HOME/Mais/Olivia_Server"
root="$base/runs/original"
mkdir -p "$base/env311/bin" "$root/source_b2048/tune" "$root/studies/panels192"
cat >"$base/env311/bin/python" <<'PY'
#!/usr/bin/env bash
if [[ $1 == -c ]]; then exec python3 -B "$@"; fi
[[ $1 == -m && $4 == --root && $5 == "$HOME/Mais/Olivia_Server/runs/original" && $6 == --study ]] || exit 5
echo "${CUDA_VISIBLE_DEVICES:-none} $2 $3 ${*:7}" >> "$CALLS"
if [[ $3 == fit && -n ${FAIL_FIT:-} ]]; then exit 2; fi
PY
cat >"$temp/nvidia-smi" <<'GPU'
#!/usr/bin/env bash
case "$1" in
    --query-compute-apps=*) echo GPU-0 ;;
    --query-gpu=*) printf '%s\n' '0, GPU-0, Test, 9999, 0' '1, GPU-1, Test, 3210, 0' '2, GPU-2, Test, 9999, 0' ;;
    *) exit 1 ;;
esac
GPU
chmod +x "$base/env311/bin/python" "$temp/nvidia-smi"
run() { bash server/frequency.sh "$@"; }
reject() { if "$@" 2>/dev/null; then echo "Unexpected success: $*" >&2; exit 1; fi; }
run plan
run report panels192
reject run fit-panels
reject run calibrate
reject run start
reject run test ../pilot
reject run fit-panels pilot192
touch "$root/source_b2048/tune/done.json"
reject run test pilot192 0
reject flock "$base/worker.lock" bash server/frequency.sh calibrate
CUDA_VISIBLE_DEVICES=2 reject run calibrate pilot192 1
run calibrate
run test panels192 2
FAIL_FIT=1 reject run fit-panels
run fit-panels
touch "$root/studies/panels192/lock.json"
reject run fit-panels
grid='panels192 --datasets ETTh1 Electricity --horizons 192 --settings full --variants baseline forecast_only shared_lr --seeds 2021 2022 2023 --batch 2048 --eval-batch 512'
diff -u - "$CALLS" <<EOF
none olivia_lab.frequency_study plan pilot192
none olivia_lab.frequency_study report panels192
GPU-1 olivia_lab.frequency_study calibrate pilot192
GPU-2 olivia_lab.frequency_study test panels192
GPU-1 olivia_lab.experiment fit $grid
GPU-1 olivia_lab.experiment fit $grid
GPU-1 olivia_lab.experiment lock $grid
EOF
echo 'Frequency launcher tests passed.'
