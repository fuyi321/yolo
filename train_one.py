#!/usr/bin/env python3
"""Train one run, then evaluate best.pt on the val and test splits and save JSON metrics.
Example: python train_one.py --view T --model yolo11s.pt --imgsz 1280 --name T_base_1280
"""
import argparse, json, os, re, time
from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--view", required=True, choices=list("BFT"))
ap.add_argument("--model", default="yolo11s.pt", help="yolo11s.pt (baseline) or cfg/yolo11s-p2.yaml (P2 head)")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--patience", type=int, default=50)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--cache", default="ram", help="ram / disk / False")
ap.add_argument("--fraction", type=float, default=1.0, help="<1 for smoke test")
ap.add_argument("--name", required=True)
a = ap.parse_args()

DS, RUNS, WORK = os.environ["DS"], os.environ["RUNS"], os.environ["WORK"]
data = f"{DS}/chip_{a.view}.yaml"
run_dir = Path(RUNS) / a.name
best = run_dir / "weights" / "best.pt"
last = run_dir / "weights" / "last.pt"
cache = False if a.cache in ("False", "false", "0", "") else a.cache

args_file = run_dir / "args.yaml"

def recorded_batch():
    if not args_file.is_file():
        raise RuntimeError(f"Missing trainer arguments: {args_file}")
    match = re.search(r"(?m)^batch:\s*(\d+)\s*(?:#.*)?$", args_file.read_text(encoding="utf-8"))
    if not match:
        raise RuntimeError(f"Cannot verify actual trainer batch from {args_file}")
    return int(match.group(1))

t0 = time.time()
if (run_dir / "DONE").exists() and best.exists():
    print("already finished, only re-evaluating:", run_dir)
elif last.exists():
    if recorded_batch() != a.batch:
        raise RuntimeError("Refusing to resume checkpoint recorded at a different batch")
    print("resuming", last)
    YOLO(str(last)).train(resume=True)
else:
    m = a.model
    if m.endswith(".yaml"):
        m = str(HERE / m) if not os.path.isabs(m) else m
        model = YOLO(m).load(f"{WORK}/yolo11s.pt")  # transfer matching COCO weights into the P2 model
    else:
        model = YOLO(f"{WORK}/{m}" if os.path.exists(f"{WORK}/{m}") else m)
    model.train(data=data, imgsz=a.imgsz, epochs=a.epochs, patience=a.patience, batch=a.batch,
                workers=a.workers, cache=cache, optimizer="SGD", lr0=0.01, seed=0, deterministic=True,
                fraction=a.fraction, project=RUNS, name=a.name, exist_ok=True, plots=True, amp=True)
if not best.is_file():
    raise RuntimeError(f"Training did not produce {best}")
actual_batch = recorded_batch()
if actual_batch != a.batch:
    raise RuntimeError(f"Trainer used batch {actual_batch}, expected {a.batch}")
train_hours = (time.time() - t0) / 3600

out = {"name": a.name, "view": a.view, "model": a.model, "imgsz": a.imgsz, "epochs_cfg": a.epochs,
       "batch": actual_batch, "data": data, "train_wall_hours_this_session": round(train_hours, 3)}
m = YOLO(str(best))
out["params"] = sum(p.numel() for p in m.model.parameters())
try:
    from ultralytics.utils.torch_utils import get_flops
    out["gflops_at_imgsz"] = round(get_flops(m.model, a.imgsz), 2)
except Exception as e:
    out["gflops_at_imgsz"] = None
for split in ("val", "test"):
    r = m.val(data=data, split=split, imgsz=a.imgsz, batch=actual_batch, project=str(run_dir), name=f"eval_{split}",
              exist_ok=True, plots=True, verbose=True)
    names = r.names
    out[split] = {
        "P": float(r.box.mp), "R": float(r.box.mr), "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
        "speed_ms": r.speed,
        "per_class": {names[int(c)]: {"P": float(r.box.p[i]), "R": float(r.box.r[i]),
                                      "mAP50": float(r.box.ap50[i]), "mAP50-95": float(r.box.ap[i])}
                      for i, c in enumerate(r.box.ap_class_index)},
    }
metrics_tmp = run_dir / "metrics.json.tmp"
metrics_tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
metrics_tmp.replace(run_dir / "metrics.json")
(run_dir / "DONE").write_text(time.strftime("%F %T"), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("name", "params")}, ensure_ascii=False),
      {s: {k: round(out[s][k], 4) for k in ("P", "R", "mAP50", "mAP50-95")} for s in ("val", "test")})
