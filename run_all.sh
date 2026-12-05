#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
source ./config.sh || exit 1
mkdir -p "$RUNS/logs" || exit 1
failed=0
run() {
  local group="$1" batch="$2"; shift 2
  if ! python batch_retry.py --publish --script train_one.py --group "$group" --batch "$batch" \
       --epochs "$EPOCHS" --patience "$PATIENCE" --workers "$WORKERS" "$@" 2>&1 | tee -a "$RUNS/logs/$group.log"; then
    echo "FAILED: $group; continuing independent runs" >&2
    failed=1
  fi
}
run B_base_640 "$BATCH_640" --experiment B_base_640:B:640:yolo11s.pt
run F_base_640 "$BATCH_640" --experiment F_base_640:F:640:yolo11s.pt
run T_1280_pair "$BATCH_1280" --experiment T_base_1280:T:1280:yolo11s.pt \
    --experiment T_p2_1280:T:1280:cfg/yolo11s-p2.yaml
run T_base_640 "$BATCH_640" --experiment T_base_640:T:640:yolo11s.pt
run T_p2_640 "$BATCH_640" --experiment T_p2_640:T:640:cfg/yolo11s-p2.yaml
if [[ "${RUN_OPTIONAL:-0}" == 1 ]]; then
  run B_p2_640 "$BATCH_640" --experiment B_p2_640:B:640:cfg/yolo11s-p2.yaml
  run F_p2_640 "$BATCH_640" --experiment F_p2_640:F:640:cfg/yolo11s-p2.yaml
fi
if (( failed )); then
  echo "Queue incomplete; not generating an official summary from mixed or stale runs." >&2
  exit 1
fi
python eval_image_level.py || exit 1
if [[ -d "$WORK/old_weights" ]]; then python eval_old_weights.py || exit 1; fi
python collect_metrics.py || exit 1
echo "ALL DONE: $RUNS/summary.csv"
