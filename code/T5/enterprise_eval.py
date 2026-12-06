#!/usr/bin/env python3
"""Run or resume the official T5 image-level and matched-chip audit."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import yaml

from enterprise_thresholds import counts, metrics, optimize, read_csv


BASE = "T_base_1280"
DAKD = "T_p2_1280_prune50_dakd"
DEPLOY = DAKD + "_trt_fp16"
OPTIONAL = DAKD + "_trt_int8_train_balanced"
MODELS = {
    BASE: ("T", "v1_final"),
    "T_p2_1280": ("T", "v1_final"),
    "T_p2_1280_prune50_ft": ("T", "T2"),
    DAKD: ("T", "T3"),
    "B_base_640": ("B", "v1_final"),
    "F_base_640": ("F", "v1_final"),
    DEPLOY: ("T", "trt_fp16"),
    OPTIONAL: ("T", "trt_int8_train_balanced"),
}
LIMIT = 0.005
SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
COMBOS = {
    "baseline_pt": ("B_base_640", "F_base_640", BASE),
    "compressed_trt_fp16": ("B_base_640", "F_base_640", DEPLOY),
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def chip_id(name):
    # Same grouping contract as prepare_data.py's pure chip_id helper.
    stem = name.rsplit(".", 1)[0]
    match = re.match(r"(.+?)_([BFT])_\d", stem)
    key = match.group(1) if match else "_".join(stem.split("_")[:2])
    parts = key.split("_")
    parts[0] = re.sub(r"-\d+$", "", parts[0])
    return "_".join(parts[:2])


def inputs(args, model, split):
    side, family = MODELS[model]
    config_path = args.dataset / f"chip_{side}.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path(config["path"])
    image_dir = root / config[split]
    label_dir = root / f"labels/{split}"
    paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    ids = args.defect_ids[side]
    truth = {}
    source = hashlib.sha256()
    canonical = set()
    for path in paths:
        label = label_dir / (path.stem + ".txt")
        text = label.read_text(encoding="utf-8") if label.is_file() else ""
        canonical.add(str(path.resolve()))
        source.update(f"{path.name}\0{path.resolve()}\0{text}\0".encode())
        truth[path.name] = any(int(line.split()[0]) in ids for line in text.splitlines() if line.strip())
    if len(paths) != len(canonical) or not paths:
        raise RuntimeError(f"Missing or duplicate source images for {model} {split}")
    if family.startswith("trt_"):
        artifact = args.work / "runs/T4/cases" / DAKD / family / "checkpoint.engine"
    else:
        artifact = args.work / "runs" / family / model / "weights/best.pt"
    spec = {
        "model": model, "view": side, "format": family if family.startswith("trt_") else "pt_fp32", "split": split,
        "defect_ids": list(ids), "imgsz": 1280 if side == "T" else 640,
        "batch": 1, "rect": False, "conf": 0.001,
        "artifact_sha256": digest(artifact), "dataset_sha256": source.hexdigest(),
        "n_images": len(truth), "n_gt_ng": sum(truth.values()),
    }
    return image_dir, artifact, truth, spec


def score_path(args, model, split):
    return args.output / "private_scores" / model / f"{split}.csv"


def checked_scores(args, model, split):
    _, _, truth, spec = inputs(args, model, split)
    path = score_path(args, model, split)
    if load(path.with_suffix(".json")) != {**spec, "score_sha256": digest(path)}:
        raise RuntimeError(f"Score cache changed or does not match {model} {split}")
    data = read_csv(path, spec["defect_ids"])
    if {item.image_id: item.gt_ng for item in data} != truth:
        raise RuntimeError(f"Score cache does not cover the exact {split} split for {model}")
    return data, spec, digest(path)


def score(args, model, split):
    import torch
    from ultralytics import YOLO

    path = score_path(args, model, split)
    if path.with_suffix(".json").exists():
        checked_scores(args, model, split)
        print("SCORES_REUSE", model, split, flush=True)
        return
    directory, artifact, truth, spec = inputs(args, model, split)
    ids = spec["defect_ids"]
    detector = YOLO(str(artifact), task="detect")
    score_by_image = {}
    for pred in detector.predict(
        source=str(directory), stream=True, device=0, batch=1, imgsz=spec["imgsz"], rect=False,
        half=spec["format"] == "trt_fp16", conf=.001, save=False, verbose=False,
    ):
        name = Path(pred.path).name
        if name in score_by_image:
            raise RuntimeError("Duplicate inference output")
        best = dict.fromkeys(ids, 0.0)
        for cls, confidence in zip(pred.boxes.cls.tolist(), pred.boxes.conf.tolist(), strict=True):
            cls = int(cls)
            if cls in best:
                best[cls] = max(best[cls], confidence)
        score_by_image[name] = best
    if score_by_image.keys() != truth.keys():
        raise RuntimeError(f"Inference did not cover the exact {split} split for {model}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(path, [
        {"image_id": name, "gt_ng": int(truth[name]), **{f"score_{c}": best[c] for c in ids}}
        for name, best in sorted(score_by_image.items())
    ])
    save(path.with_suffix(".json"), {**spec, "score_sha256": digest(path)})
    del detector
    torch.cuda.empty_cache()
    print("SCORES_DONE", model, split, "n", len(truth), "NG", sum(truth.values()), flush=True)


def fit(args, models):
    deadline = args.output / "thresholds.json"
    output = {}
    for model in models:
        data, spec, cache_hash = checked_scores(args, model, "val")
        methods = optimize(data, len(spec["defect_ids"]), LIMIT)
        methods["default"] = ((.25,) * len(spec["defect_ids"]), None)
        output[model] = {
            "view": spec["view"], "format": spec["format"], "defect_ids": spec["defect_ids"],
            "artifact_sha256": spec["artifact_sha256"], "val_score_sha256": cache_hash,
            "methods": {
                key: {"values": list(values), "feasible_on_val": feasible}
                for key, (values, feasible) in methods.items()
            },
        }
    policy = {"fit_split": "val", "constraint": "NG_in_pred_OK < 0.005",
              "grid": {"min": .01, "max": .90, "step": .01}, "models": output}
    if deadline.exists() and load(deadline) != policy:
        raise RuntimeError("Refusing to overwrite an existing threshold lock")
    if not deadline.exists():
        save(deadline, policy)
    return digest(deadline)


def detailed(c):
    result = metrics(c)
    tp, fn, fp, tn = c
    result.update(n=tp + fn + fp + tn, n_true_NG=tp + fn, n_true_OK=fp + tn,
                  n_pred_OK=fn + tn, n_pred_NG=tp + fp)
    ng = result["NG_in_pred_OK"]
    overkill = result["OK_in_pred_NG"]
    result["stage1_point_pass"] = ng is not None and overkill is not None and ng < LIMIT and overkill < .15
    result["final_point_pass"] = ng is not None and overkill is not None and ng < LIMIT and overkill < .05
    return result


def chip_predictions(data, thresholds):
    outcomes = defaultdict(lambda: (False, False))
    for item in data:
        key = chip_id(item.image_id)
        before_ng, before_truth = outcomes[key]
        pred_ng = any(s >= t for s, t in zip(item.scores, thresholds, strict=True))
        outcomes[key] = before_ng or pred_ng, before_truth or item.gt_ng
    return outcomes


def chip_counts(faces):
    complete = set.intersection(*(set(view) for view in faces))
    tp = fn = fp = tn = 0
    for key in complete:
        predicted = any(face[key][0] for face in faces)
        truth = any(face[key][1] for face in faces)
        tp += truth and predicted
        fn += truth and not predicted
        fp += not truth and predicted
        tn += not truth and not predicted
    if not complete:
        raise RuntimeError("No full three-view test chips")
    return tp, fn, fp, tn


def report(args, models, lock_sha):
    lock = args.output / "thresholds.json"
    if lock_sha != digest(lock):
        raise RuntimeError("Threshold lock changed after scoring")
    threshold = load(lock)
    output = []
    cached = {}
    for model in models:
        fixed = threshold["models"][model]
        val, val_spec, val_hash = checked_scores(args, model, "val")
        test, test_spec, _ = checked_scores(args, model, "test")
        if {item.image_id for item in val} & {item.image_id for item in test}:
            raise RuntimeError(f"Validation and test filenames overlap for {model}")
        if val_hash != fixed["val_score_sha256"] or not val_spec["artifact_sha256"] == test_spec["artifact_sha256"] == fixed["artifact_sha256"]:
            raise RuntimeError(f"Threshold lock does not match evaluated scores for {model}")
        cached[model] = test
        for method, setting in fixed["methods"].items():
            for split, items in (("val", val), ("test", test)):
                feasible = setting["feasible_on_val"]
                output.append({
                    "run": model, "view": fixed["view"], "format": fixed["format"],
                    "appendix": model == OPTIONAL, "method": method, "split": split,
                    "val_status": "default" if feasible is None else ("feasible" if feasible else "infeasible"),
                    **detailed(counts(items, setting["values"])),
                })
    chip_rows = []
    for combo, cases in COMBOS.items():
        for method in ("uniform", "per_class", "default"):
            settings = [threshold["models"][case]["methods"][method] for case in cases]
            faces = [chip_predictions(cached[case], setting["values"]) for case, setting in zip(cases, settings, strict=True)]
            chip_rows.append({
                "combination": combo, "B": cases[0], "F": cases[1], "T": cases[2], "method": method,
                "split": "test", "appendix": True,
                "all_faces_feasible_on_val": None if method == "default" else all(s["feasible_on_val"] for s in settings),
                **detailed(chip_counts(faces)),
            })
    write_rows(args.output / "enterprise_image_level.csv", output)
    write_rows(args.output / "enterprise_chip_level.csv", chip_rows)
    print("T5_REPORT_DONE", len(output), len(chip_rows), lock_sha, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--defect-b", nargs="+", type=int, default=[1, 3])
    cli.add_argument("--defect-f", nargs="+", type=int, default=[1, 3])
    cli.add_argument("--include-int8", action="store_true")
    args = cli.parse_args()
    args.defect_ids = {"B": tuple(args.defect_b), "F": tuple(args.defect_f), "T": tuple(range(5))}
    if any(len(set(ids)) != len(ids) or min(ids) < 0 for ids in args.defect_ids.values()):
        cli.error("Defect IDs must be unique nonnegative integers for each view")
    models = [model for model in MODELS if model != OPTIONAL or args.include_int8]
    args.output.mkdir(parents=True, exist_ok=True)
    for model in models:
        score(args, model, "val")
    lock_sha = fit(args, models)
    print("T5_THRESHOLDS_LOCKED", lock_sha, flush=True)
    for model in models:
        score(args, model, "test")
    report(args, models, lock_sha)


if __name__ == "__main__":
    main()
