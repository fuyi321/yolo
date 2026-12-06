#!/usr/bin/env python3
"""Image-level NG/OK evaluation (ties to the enterprise criterion in 13BS芯片检测说明):
  GT NG  = label file contains a defect class;  Pred NG = any predicted defect box with conf >= thr.
  Defect classes: T = A,Z,H,B,D (ids 0-4); M (id 5) is a non-defect class and does not cancel other defects.
  B/F = classes 1 and 3 (Hou-/H-, Qian-/Q-), following main_3.py's mapping
  ("-" classes -> X / 7 / 8 defects).  ** Confirm this class meaning with the team before reporting. **
Outputs per run/thr: miss_rate (NG judged OK / all GT NG), false_alarm (OK judged NG / all GT OK),
  NG_in_pred_OK  (= 良品中有NG: among images judged OK, share that are NG; target < 0.5%),
  OK_in_pred_NG  (= NG中有良品: among images judged NG, share that are OK; target < 15% stage-1, < 5% final).
Single view only (one image), not whole-chip (the 3 views are mostly different chips in data_all).
Usage: python eval_image_level.py [run_name ...]   (default: all runs with weights/best.pt)
"""
import json, os, sys, glob
from pathlib import Path
from ultralytics import YOLO

DS, RUNS = os.environ["DS"], os.environ["RUNS"]
DEFECT = {"T": {0, 1, 2, 3, 4}, "B": {1, 3}, "F": {1, 3}}
THRS = [0.10, 0.25, 0.40]

def is_defect(view, c):
    return DEFECT[view] is None or c in DEFECT[view]

runs = sys.argv[1:] or sorted(Path(p).parts[-3] for p in glob.glob(f"{RUNS}/*/weights/best.pt"))
for name in runs:
    rd = Path(RUNS) / name
    if not (rd / "weights" / "best.pt").exists():
        print("skip (no weights/best.pt):", name); continue
    meta = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}
    view = meta.get("view") or name.replace("SMOKE_", "").replace("OLD_", "")[0]
    imgsz = meta.get("imgsz", 640)
    img_dir = Path(DS) / f"chip_{view}" / "images" / "test"
    lab_dir = Path(DS) / f"chip_{view}" / "labels" / "test"
    imgs = sorted(p for p in img_dir.iterdir())
    gt = {}
    for p in imgs:
        lf = lab_dir / (p.stem + ".txt")
        cls = [int(l.split()[0]) for l in lf.read_text().splitlines() if l.strip()] if lf.exists() else []
        gt[p.name] = any(is_defect(view, c) for c in cls)
    model = YOLO(str(rd / "weights" / "best.pt"))
    batch = meta.get("batch", 1)
    maxconf = {}
    for r in model.predict(
        str(img_dir), imgsz=imgsz, conf=min(THRS), stream=True, verbose=False, batch=batch,
    ):
        confs = [float(cf) for c, cf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()) if is_defect(view, int(c))]
        maxconf[Path(r.path).name] = max(confs) if confs else 0.0
    if maxconf.keys() != gt.keys():
        raise RuntimeError(f"Inference did not cover the exact test split for {name}")
    res = {"name": name, "view": view, "n_test_images": len(imgs), "n_gt_NG": sum(gt.values()), "thresholds": {}}
    for t in THRS:
        TP = sum(1 for k in gt if gt[k] and maxconf[k] >= t); FN = sum(1 for k in gt if gt[k] and maxconf[k] < t)
        FP = sum(1 for k in gt if not gt[k] and maxconf[k] >= t); TN = sum(1 for k in gt if not gt[k] and maxconf[k] < t)
        res["thresholds"][str(t)] = {"TP": TP, "FN": FN, "FP": FP, "TN": TN,
            "miss_rate": FN / max(TP + FN, 1), "false_alarm": FP / max(FP + TN, 1),
            "NG_in_pred_OK": FN / max(FN + TN, 1), "OK_in_pred_NG": FP / max(FP + TP, 1)}
    (rd / "image_level.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(name, json.dumps(res["thresholds"]["0.25"]))
