# Offline T4/T5 building blocks (draft)

These are dataset- and model-free utilities, not a complete TensorRT/evaluation
pipeline. No private images, weights, manifests, or score CSVs belong in the repo.

- T4: run python code/T4/select_calibration.py --help. Input CSV fields:
  image (absolute Linux path), split=train, gt_ng=0 or 1. Output is a seeded,
  balanced sample (default 300 per cohort) and calibration-only data YAML
  referencing it. Derive gt_ng using the view's approved defect IDs; the
  manifest must be generated from the official train split. Never pass this
  YAML to the evaluation stage.
- T5: run python code/T5/enterprise_thresholds.py --help. Provide separate
  scored val/test CSVs per run with stable image_id, gt_ng=0 or 1, and
  score_<class ID> (max confidence for the class, 0 if no detections). The
  IDs must be consistent across splits so overlap checking works. Fits on
  val only, applies fixed thresholds to test and reports Wilson 95% intervals.
  B/F defaults are provisional and can be overridden. Undefined denominators
  and infeasible val constraints are explicit; chip-level fitting is not done.
- Remaining: connect T4 to TensorRT export, benchmark and test scoring; connect
  T5 to actual .pt/.engine inference and test-only three-view chip summaries.

Tests from the repo root:
    python -B -m unittest discover -s code/T4 -v
    python -B -m unittest discover -s code/T5 -v
