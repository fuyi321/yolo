#!/usr/bin/env python3
"""Evaluate the team's existing best_B/F/T.pt (trained Oct 2025, ultralytics 8.3.200, yolo11s, imgsz 640) on the
current val/test split.  CAVEAT: the split used to train them is unknown, so test images may have been in their
training set -> treat as a reference only, not a fair baseline.  Put the three .pt files in $WORK/old_weights/.
"""
import json, os
from pathlib import Path
from ultralytics import YOLO
DS, RUNS, WORK = os.environ["DS"], os.environ["RUNS"], os.environ["WORK"]
for v in "BFT":
    w = Path(WORK) / "old_weights" / f"best_{v}.pt"
    if not w.exists():
        print("skip, missing", w); continue
    rd = Path(RUNS) / f"OLD_{v}_s640"; rd.mkdir(parents=True, exist_ok=True)
    m = YOLO(str(w)); out = {"name": rd.name, "view": v, "model": "old best_%s.pt" % v, "imgsz": 640,
                             "params": sum(p.numel() for p in m.model.parameters())}
    for split in ("val", "test"):
        r = m.val(data=f"{DS}/chip_{v}.yaml", split=split, imgsz=640, batch=16, project=str(rd), name=f"eval_{split}", exist_ok=True)
        out[split] = {"P": float(r.box.mp), "R": float(r.box.mr), "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map), "speed_ms": r.speed}
    (rd / "metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(v, out["test"])
