# T4 TensorRT deployment comparison

Run in the T1 Ultralytics 8.3.200 environment on one idle CUDA GPU with ONNX 1.19.1 and TensorRT CUDA 12 (verified with 10.13.3.9). Install those dependencies separately from the training environment when needed. The INT8 path uses TensorRT min-max PTQ and keeps independent calibration caches per model and cohort. INT8 ONNX exports enable dynamic dimensions. The inference profile still has batch 1, and a separate explicit calibration profile consumes eight images per callback. TensorRT requires the explicit-shape calibrator to report a batch-size callback of 1; its calibration profile supplies the actual tensor shape. The final incomplete group repeats its last image so no original image is dropped. The result records the original image count, physical batches, and padding repeats. All engines use TensorRT builder optimization level 2 and a 2 GiB workspace cap. CPU normalization during export uses a two-thread Torch pool to avoid oversubscription; the previous pool is restored before evaluation.

```bash
source ./config.sh
export RUNS="$WORK/runs/T4"
export YOLO_CONFIG_DIR="$WORK/ultralytics_cfg"
python code/T4/prepare_calibration.py --dataset "$DS" --output "$RUNS/calib"
for model in T_p2_1280_prune50_dakd T_base_1280 T_p2_1280 \
  T_p2_1280_prune50_ft B_base_640 F_base_640; do
  for variant in pt_fp32 pt_fp16 trt_fp16 trt_int8_val trt_int8_train_balanced; do
    python code/T4/deploy.py --work "$WORK" --dataset "$DS" --output "$RUNS" \
      --model "$model" --variant "$variant" || exit 1
  done
done
python code/T4/deploy.py --output "$RUNS" --collect
```

Balanced calibration selects 300 NG and 300 OK images per view from train using seed 0. Ordinary calibration directly uses each official validation split. The prep script rejects overlaps between the canonical train, val, and test paths. It stages symlinks to the selected images and labels in the T4 tree, with the split lists, counts and basename-list hashes in `calib/`. Both INT8 rows are evaluated against the untouched test split. B/F defect classes use the project’s provisional IDs 1 and 3. T classes are A/Z/H/B/D/M with M marked non-defect. W is combined with K in D in v1_final.

All measurements use batch 1, square input at 1280 for T or 640 for B/F, and CUDA device 0. End-to-end latency uses Ultralytics predict on one fixed synthetic image, 50 warmups, 300 measurements, and CUDA synchronization each time. It includes preprocessing and NMS/packaging. The test validator's network inference milliseconds are recorded separately. The PT-FP32 and PT-FP16 rows measure different runtime precision using the same stored PT file, so their file sizes are identical.

Each case records the checkpoint and engine content hashes, test detection metrics, image-level TP/FP/TN/FN at 0.10/0.25/0.40, and timing. Completed cases can be reused only if the requested source and saved artifact match. Collect produces `deploy_table.csv` and `per_class.csv`; the latter contains AP deltas against the same model's TensorRT FP16 row. Test thresholds are fixed for format comparison. T5 owns threshold selection on val.

Keep weights, engines, caches, raw images, and full calibration paths on AutoDL. Publish code and the approved scalar report tables.
