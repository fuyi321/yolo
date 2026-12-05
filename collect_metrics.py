#!/usr/bin/env python3
"""Collect all runs into $RUNS/summary.csv (+ per-class CSV + image-level CSV).  Numbers come only from files
written by Ultralytics / our eval scripts: results.csv (best epoch by fitness = 0.1*mAP50 + 0.9*mAP50-95, same
rule as Ultralytics 8.3), metrics.json (re-evaluated best.pt on val/test) and image_level.json."""
import csv, json, os, glob
from pathlib import Path
RUNS = os.environ["RUNS"]
rows, pcs, ils = [], [], []
for rd in sorted(Path(RUNS).iterdir()):
    if not rd.is_dir() or rd.name == "logs":
        continue
    row = {"run": rd.name}
    rc = rd / "results.csv"
    if rc.exists():
        with open(rc) as f:
            rr = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
        if rr:
            fit = lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"])
            b = max(rr, key=fit)
            row.update(epochs_run=len(rr), best_epoch=int(float(b["epoch"])),
                       train_time_h=round(float(rr[-1].get("time", 0) or 0) / 3600, 2))
    mj = rd / "metrics.json"
    if mj.exists():
        m = json.loads(mj.read_text())
        row.update(view=m.get("view"), model=m.get("model"), imgsz=m.get("imgsz"), params_M=round(m.get("params", 0) / 1e6, 3),
                   GFLOPs=m.get("gflops_at_imgsz"))
        for s in ("val", "test"):
            if s in m:
                for k in ("P", "R", "mAP50", "mAP50-95"):
                    row[f"{s}_{k}"] = round(m[s][k], 4)
                row[f"{s}_infer_ms"] = round(m[s]["speed_ms"].get("inference", 0), 2)
                for c, d in m[s].get("per_class", {}).items():
                    pcs.append({"run": rd.name, "split": s, "class": c, **{k: round(v, 4) for k, v in d.items()}})
    il = rd / "image_level.json"
    if il.exists():
        j = json.loads(il.read_text())
        for t, d in j["thresholds"].items():
            ils.append({"run": rd.name, "view": j["view"], "conf": t, "n_test": j["n_test_images"], "n_gt_NG": j["n_gt_NG"],
                        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}})
    rows.append(row)

def dump(name, data):
    if not data:
        return
    keys = []
    for r in data:
        keys += [k for k in r if k not in keys]
    with open(Path(RUNS) / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(data)
    print("wrote", Path(RUNS) / name)
dump("summary.csv", rows); dump("per_class.csv", pcs); dump("image_level.csv", ils)
for r in rows:
    print(r)
