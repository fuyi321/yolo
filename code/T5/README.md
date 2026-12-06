# T5 enterprise threshold audit

Run with the official v1_final YAMLs, the six accepted PT checkpoints, and the DAKD TensorRT FP16 engine from T4. Use the same Ultralytics/ONNX/TensorRT environment as T4. If time allows, include the DAKD train-balanced INT8 engine as an appendix.

```bash
source ./config.sh
export RUNS="$WORK/runs/T5"
python code/T5/enterprise_eval.py --work "$WORK" --dataset "$DS" \
  --output "$RUNS" --include-int8
```

The command scores val first at conf 0.001, then writes an immutable threshold lock with per-backend weight and validation-cache hashes, before scoring test. Existing compatible score caches can be reused. Choose the same options when resuming a run. To alter the model set, source inputs or defect mapping, use a new output directory.

Scheme A uses the best uniform threshold on the 0.01–0.90 grid. Scheme B starts there and uses at most five coordinate-descent passes across the defect classes on the same grid. Both minimize OK-among-predicted-NG subject to NG-among-predicted-OK being below 0.5% on val. If there is no feasible candidate, the smallest available NG-among-predicted-OK is reported and the row is labelled infeasible on val. An empty decision group leaves its rate and interval undefined. T uses defect IDs 0–4. B and F provisionally use IDs 1,3 and can be configured through `--defect-b` and `--defect-f`.

The locked val thresholds and the fixed 0.25 comparison are applied to every test image. The two chip combinations use the same face-level test decisions and threshold settings, OR across all captures for a face and across B/F/T, then report only chips with all three faces. No chip-level fitting is performed. Counts, denominators and Wilson 95% intervals accompany all four rates. The CSV point-pass flags use the stated point thresholds and leave the confidence intervals available for assessing uncertainty.

Publish only `thresholds.json`, `enterprise_image_level.csv`, and `enterprise_chip_level.csv`. The private per-image score caches, images, weights and engines remain on the AutoDL instance.
