#!/usr/bin/env bash
# Foreground launcher for the existing Linux server install. Run with Bash.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
base="$HOME/Mais/Olivia_Server"
root="$base/runs/original"
python="$base/env311/bin/python"

fail() { printf '%s\n' "$*" >&2; exit 1; }
usage() {
    fail "Usage: bash server/frequency.sh {plan|calibrate|test|report} [STUDY [GPU]]
       bash server/frequency.sh fit-panels [GPU]"
}
action=${1:-}
case "$action" in
    fit-panels) (( $# <= 2 )) || usage; study=panels192; gpu=${2:-1} ;;
    plan|calibrate|test|report)
        (( $# <= 3 )) || usage
        study=${2:-pilot192}
        gpu=${3:-1} ;;
    *) usage ;;
esac
[[ $study =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ && $gpu =~ ^[0-9]+$ ]] || usage
[[ -x "$python" && -d "$root" ]] || fail "Existing env311 and runs/original required under $base"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV RANK WORLD_SIZE LOCAL_RANK
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID MPLBACKEND=Agg

if [[ $action != plan ]]; then
    exec 9>>"$base/worker.lock"
    flock -n 9 || fail "Olivia worker busy. Retry after the other job finishes."
fi
if [[ $action == fit-panels && -e "$root/studies/panels192/lock.json" ]]; then
    fail "panels192 is already locked. Use calibrate panels192."
fi
if [[ $action != plan && $action != report ]]; then
    [[ -f "$root/source_b2048/tune/done.json" ]] || fail "Missing tuned source. No training started."
    # Respect the allocation inherited from the server, then isolate one physical card.
    uuid=$("$python" -c '
import sys
from server.driver import inventory, choose
print(choose(inventory(), sys.argv[1])["uuid"])' "$gpu")
    [[ $uuid == GPU-?* ]] || fail "Could not identify physical GPU $gpu"
    export CUDA_VISIBLE_DEVICES="$uuid"
    printf 'Physical GPU %s selected for %s\n' "$gpu" "$study"
fi

args=(--root "$root" --study "$study")
if [[ $action == fit-panels ]]; then
    # Explicit opt-in to downstream fitting. The experiment CLI checks and reuses
    # the tuned checkpoint and any matching completed fits. Never call source.
    args+=(--datasets ETTh1 Electricity --horizons 192 --settings full
           --variants baseline forecast_only shared_lr --seeds 2021 2022 2023
           --batch 2048 --eval-batch 512)
    "$python" -m olivia_lab.experiment fit "${args[@]}"
    exec "$python" -m olivia_lab.experiment lock "${args[@]}"
fi
exec "$python" -m olivia_lab.frequency_study "$action" "${args[@]}"
