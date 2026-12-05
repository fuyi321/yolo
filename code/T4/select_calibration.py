"""Build a reproducible balanced INT8 calibration list from a train-only manifest.

CSV fields: image (absolute Linux image path), split (must be train), gt_ng
(0 or 1, computed using the view's defect IDs). Does not load models or images.
"""
import argparse
import csv
from pathlib import Path
import random


def sample(rows, size=600, seed=0):
    if size < 2 or size % 2:
        raise ValueError("Calibration size must be positive and even")
    seen = set()
    cohorts = {0: [], 1: []}
    for row in rows:
        name = row["image"].strip()
        split = row["split"].strip()
        gt = row["gt_ng"].strip()
        if split != "train" or gt not in ("0", "1") or not name.startswith("/") or "\n" in name:
            raise ValueError("Expected a train-only manifest with absolute image paths and binary gt_ng")
        if name in seen:
            raise ValueError("Duplicate image: "+name)
        seen.add(name)
        cohorts[int(gt)].append(name)
    half = size//2
    if any(len(members) < half for members in cohorts.values()):
        raise ValueError("Need at least {} distinct train examples in both cohorts (OK={}, NG={})"
                         .format(half, len(cohorts[0]), len(cohorts[1])))
    rng = random.Random(seed)
    picked = rng.sample(sorted(cohorts[0]), half) + rng.sample(sorted(cohorts[1]), half)
    rng.shuffle(picked)
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New calibration output directory")
    parser.add_argument("--size", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    import yaml
    with a.manifest.open(encoding="utf-8-sig", newline="") as src:
        paths = sample(csv.DictReader(src), a.size, a.seed)
    cfg = yaml.safe_load(a.dataset_yaml.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "names" not in cfg:
        parser.error("Dataset YAML must include class names")
    a.output.mkdir(parents=True, exist_ok=False)
    picked = a.output.resolve()/"calib_images.txt"
    picked.write_text("\n".join(paths)+"\n", encoding="utf-8")
    # Each split points to the same TRAIN sample because the artifact is a
    # calibration-only config. Never use this YAML for model evaluation.
    cfg = {"train": str(picked), "val": str(picked), "names": cfg["names"]}
    (a.output/"calib.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("Calibration manifest written; evaluate against the original test config, not calib.yaml.")


if __name__ == "__main__":
    main()
