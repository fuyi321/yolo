# T2 structured-pruning control

Use the project environment from T1 with Python 3.12, PyTorch with CUDA, Ultralytics 8.3.200 and Torch-Pruning 1.6.1. Install only Torch-Pruning into the existing environment with `python -m pip install --no-deps torch-pruning==1.6.1` if needed.

Run from the project root. Set `YOLO_CONFIG_DIR` to a writable directory and start with an idle GPU. The same official T-view data split and batch 8 are used for both T2 checkpoints. The teacher stays in the T1 tree. T2 writes to its own run tree.

```bash
source ./config.sh
export RUNS="$WORK/runs/T2"
teacher="$WORK/runs/v1_final/T_p2_1280/weights/best.pt"
baseline="$WORK/runs/v1_final/T_base_1280/weights/best.pt"
pre=T_p2_1280_prune50
ft=T_p2_1280_prune50_ft

python code/T2/prune_yolo11.py prune --teacher "$teacher" \
  --output "$RUNS/$pre/weights/best.pt" --report "$RUNS/pruning.json"
printf 'batch: %s\n' "$BATCH_1280" > "$RUNS/$pre/args.yaml"

python code/T2/prune_yolo11.py finetune --student "$RUNS/$pre/weights/best.pt" \
  --data "$DS/chip_T.yaml" --project "$RUNS" --batch "$BATCH_1280" --workers "$WORKERS"

test -f "$RUNS/$ft/TRAIN_DONE" || exit 1
for name in "$pre" "$ft"; do
  touch "$RUNS/$name/DONE"
  python train_one.py --view T --model "$RUNS/$name/weights/best.pt" \
    --imgsz 1280 --batch "$BATCH_1280" --name "$name" || exit 1
done

# Use the bounded file-loader evaluator from PR #10.
python eval_image_level.py "$pre" "$ft" || exit 1
python code/T2/bench_latency.py --teacher "$teacher" --baseline "$baseline" \
  --pruned "$RUNS/$pre/weights/best.pt" --finetuned "$RUNS/$ft/weights/best.pt" \
  --output "$RUNS/latency.csv"
```

The magnitude pruner uses a global 50% target over five passes. It excludes Detect, C2PSA and C2f/C3k2 split projections from output-channel pruning. The report records output and input channels before and after, and measures GFLOPs as twice Torch-Pruning's MAC count from a full 1280 input. The command checks detector output after every pass and reloads the standard Ultralytics student checkpoint before publishing it.

Fine-tuning passes the stored module directly to the trainer. The original YAML still describes the wider teacher and would reconstruct it if used to build a model. For an interrupted run with a resumable last checkpoint, repeat the fine-tune command with `--resume`. Checkpoint files and datasets stay on the instance. The public reporting files contain scalar metrics and plots only.

The latency benchmark uses batch 1 with fused FP16 forward passes, 50 warm-up iterations, 300 synchronized CUDA-event measurements, and reports median and p90 without preprocessing or NMS.
