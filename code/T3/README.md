# T3 distillation controls

Use the pinned T1/T2 environment (Ultralytics 8.3.200), the official v1_final T split, the accepted T1 P2-1280 teacher and the T2 **pre-fine-tuning** student. The two methods reload the same checkpoints independently. The teacher is frozen, in eval mode, and FP16. T2's fine-tune-only run is the comparison if the batch and recipe match.

```bash
source config.sh
export RUNS="$WORK/runs/T3"
export YOLO_CONFIG_DIR="$WORK/ultralytics_cfg"
teacher="$WORK/runs/v1_final/T_p2_1280/weights/best.pt"
student="$WORK/runs/T2/T_p2_1280_prune50/weights/best.pt"
for method in cwd dakd; do
  python code/T3/train_distill.py --method "$method" --teacher "$teacher" \
    --student "$student" --data "$DS/chip_T.yaml" --project "$RUNS" \
    --batch "$BATCH_1280" --workers "$WORKERS" || exit 1
  name="T_p2_1280_prune50_$method"
  test -f "$RUNS/$name/TRAIN_DONE" || exit 1
  touch "$RUNS/$name/DONE"
  python train_one.py --view T --model "$RUNS/$name/weights/best.pt" \
    --imgsz 1280 --batch "$BATCH_1280" --epochs 80 --patience 30 --name "$name" || exit 1
  python eval_image_level.py "$name" || exit 1
done
```

CWD applies temperature-4 spatial KL per channel on the four Detect input features. DAKD uses normalized inverse-area foreground masks, background MSE at 0.05, and teacher-logit BCE on samples with zero GT boxes. The anchor weight doubles if an anchor's highest student class probability exceeds 0.10. The first 50 batches update the student with the detector loss while measuring the unweighted KD terms. The subsequent KD coefficient is fixed. If there are no usable good-image contributions in those 50 batches, DAKD records that fact and retains the specified nominal beta of 1. The training report records the measured coefficients and good-image counts.

Adapters enter the optimizer after the student-only EMA is created. The finished best checkpoint contains the stock student module, with no teacher or feature adapter. For interrupted training, the separate private distillation state must match the last checkpoint before passing `--resume`. The final student checkpoint is checked against the original pruned topology. Use `--smoke` in a separate project directory to exercise the losses and checkpoint on a short subset. Smoke metrics are not formal results.

The image-level evaluator's three fixed test thresholds are for comparison. In particular report both miss rate and false alarm at 0.25. T5 is responsible for choosing a threshold on validation data and evaluating it on test data. Keep training curves, private inputs and weights on AutoDL.
