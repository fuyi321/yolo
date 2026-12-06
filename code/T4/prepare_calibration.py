#!/usr/bin/env python3
"""Prepare per-view train-only INT8 calibration and audit the source split."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from select_calibration import sample


DEFECT_IDS = {"B": {1, 3}, "F": {1, 3}, "T": {0, 1, 2, 3, 4}}
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def images(root):
    return sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def defect(label, ids):
    return label.is_file() and any(
        int(line.split()[0]) in ids for line in label.read_text().splitlines() if line.strip()
    )


def build(data, side, destination):
    config = yaml.safe_load(data.read_text())
    root = Path(config["path"])
    train_images = images(root / config["train"])
    val_images = images(root / config["val"])
    test_images = images(root / config["test"])
    train_set, val_set, test_set = ({p.resolve() for p in split} for split in (train_images, val_images, test_images))
    if len(train_set) != len(train_images) or train_set & (val_set | test_set) or val_set & test_set:
        raise RuntimeError(f"Calibration inputs for {side} overlap across canonical split paths")
    ids = DEFECT_IDS[side]
    train_labels = root / "labels/train"
    manifest = {
        str(image): defect(train_labels / (image.stem + ".txt"), ids)
        for image in train_images
    }
    chosen = sample(
        {"image": name, "split": "train", "gt_ng": str(int(ng))}
        for name, ng in manifest.items()
    )
    if len(set(chosen)) != 600 or sum(manifest[name] for name in chosen) != 300:
        raise RuntimeError(f"Invalid balanced selection for {side}")
    destination = destination.resolve()
    image_dir = destination / "images"
    label_dir = destination / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir()
    picked = []
    for name in chosen:
        source = Path(name)
        image = image_dir / source.name
        image.symlink_to(source)
        label = train_labels / (source.stem + ".txt")
        if label.is_file():
            (label_dir / label.name).symlink_to(label)
        picked.append(str(image))
    listing = destination / "calib_images.txt"
    listing.write_text("\n".join(picked) + "\n", encoding="utf-8")
    (destination / "calib.yaml").write_text(yaml.safe_dump(
        {"train": str(listing), "val": str(listing), "names": config["names"]},
        sort_keys=False, allow_unicode=True,
    ), encoding="utf-8")
    names = "\n".join(Path(name).name for name in chosen) + "\n"
    (destination / "calib_filenames.txt").write_text(names, encoding="utf-8")
    stats = {
        "view": side,
        "source": "train",
        "seed": 0,
        "selected": 600,
        "ng": 300,
        "ok": 300,
        "val": len(val_images),
        "test": len(test_images),
        "filename_list_sha256": hashlib.sha256(names.encode()).hexdigest(),
    }
    (destination / "audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    for side in DEFECT_IDS:
        build(args.dataset / f"chip_{side}.yaml", side, args.output / side)


if __name__ == "__main__":
    main()
