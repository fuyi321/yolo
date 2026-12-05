#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ./config.sh || exit 1
export RUNS="$WORK/runs/${DS_TAG}_smoke"
mode="${1:-all}"
case "$mode" in all|--t-only) ;; *) echo "Usage: bash smoke.sh [--t-only]" >&2; exit 2;; esac
mkdir -p "$RUNS/logs" || exit 1
run() {
  local group="$1" batch="$2"; shift 2
  python batch_retry.py --publish --script train_one.py --group "$group" --batch "$batch" \
     --epochs 3 --fraction 0.1 --cache False --workers "$WORKERS" "$@" 2>&1 | tee -a "$RUNS/logs/$group.log"
}
failed=0
if [[ "$mode" == all ]]; then
  run SMOKE_B "$BATCH_640" --experiment SMOKE_B_base_640:B:640:yolo11s.pt || failed=1
fi
run SMOKE_T "$BATCH_1280" --experiment SMOKE_T_p2_1280:T:1280:cfg/yolo11s-p2.yaml || failed=1
if (( failed )); then echo "Smoke failed; inspect group logs and attempt manifests." >&2; exit 1; fi
if [[ "$mode" == --t-only ]]; then
  python eval_image_level.py SMOKE_T_p2_1280 || exit 1
else
  python eval_image_level.py SMOKE_B_base_640 SMOKE_T_p2_1280 || exit 1
fi
python collect_metrics.py || exit 1
for name in SMOKE_B_base_640 SMOKE_T_p2_1280; do
  [[ "$mode" == --t-only && "$name" == SMOKE_B_base_640 ]] && continue
  for output in results.csv results.png BoxPR_curve.png metrics.json image_level.json; do
    if [[ ! -s "$RUNS/$name/$output" ]]; then echo "Missing $RUNS/$name/$output" >&2; exit 1; fi
  done
  compgen -G "$RUNS/$name/confusion_matrix*.png" >/dev/null || exit 1
done
echo "Smoke artifacts verified. Use the GPU sampling log for peak memory; a final nvidia-smi reading is not a peak."
