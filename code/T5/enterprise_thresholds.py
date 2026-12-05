"""T5: fit image-level NG thresholds on a scored val CSV, apply unchanged to test.

Both inputs use columns image_id,gt_ng,score_<class_id> (max confidence per
configured defect class; absent boxes use zero). No model or images required.
"""
import argparse
import csv
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
import json


@dataclass(frozen=True)
class Example:
    image_id: str
    gt_ng: bool
    scores: tuple


def read_csv(path, ids):
    items = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["image_id"].strip()
            truth = row["gt_ng"].strip()
            scores = tuple(float(row["score_" + str(c)]) for c in ids)
            if not key or key in seen or truth not in ("0", "1"):
                raise ValueError("Nonunique image ID or invalid gt_ng in " + str(path))
            if any(not isfinite(s) or s < 0 or s > 1 for s in scores):
                raise ValueError("Invalid score for " + key)
            seen.add(key)
            items.append(Example(key, truth == "1", scores))
    if not items:
        raise ValueError("Empty split: " + str(path))
    return items


def counts(data, thresholds):
    tp = fn = fp = tn = 0
    for row in data:
        ng = any(s >= t for s, t in zip(row.scores, thresholds))
        if row.gt_ng:
            tp += ng
            fn += not ng
        else:
            fp += ng
            tn += not ng
    return tp, fn, fp, tn


def wilson(x, n, z=1.959963984540054):
    if not n:
        return None, None, None
    phat = x / n
    den = 1 + z*z/n
    centre = (phat + z*z/(2*n))/den
    err = z/den*sqrt(phat*(1-phat)/n + z*z/(4*n*n))
    return phat, max(0., centre-err), min(1., centre+err)


def metrics(c):
    tp, fn, fp, tn = c
    out = dict(zip(("TP", "FN", "FP", "TN"), c))
    for key, ratio in {
        "NG_in_pred_OK": (fn, fn+tn),
        "OK_in_pred_NG": (fp, fp+tp),
        "miss_rate": (fn, tp+fn),
        "false_alarm": (fp, fp+tn),
    }.items():
        out[key], out[key+"_lo"], out[key+"_hi"] = wilson(*ratio)
    return out


def optimize(val, num_classes, limit, grid=tuple(k/100 for k in range(1, 91))):
    if not 0 < limit < 1:
        raise ValueError("Limit must be between zero and one")
    if {x.gt_ng for x in val} != {False, True}:
        raise ValueError("Validation needs both ground-truth NG and OK")
    def rank(ts):
        tp, fn, fp, tn = counts(val, ts)
        # A threshold that predicts no OK or no NG has an undefined rate,
        # not a usable zero. Require both decision groups for feasibility.
        ng = fn/(fn+tn) if fn+tn else float("inf")
        ok = fp/(fp+tp) if fp+tp else float("inf")
        return (0, ok, ng, fp, fn) if ng < limit and isfinite(ok) else (1, ng, ok, fp, fn)
    a = min(((t,)*num_classes for t in grid), key=rank)
    b = a
    for _ in range(5):
        old = b
        for j in range(num_classes):
            b = min([b] + [b[:j]+(t,)+b[j+1:] for t in grid], key=rank)
        if b == old:
            break
    return {"uniform": (a, rank(a)[0] == 0), "per_class": (b, rank(b)[0] == 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--view", required=True, choices=list("BFT"))
    ap.add_argument("--defect-ids", type=int, nargs="+")
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=float, default=.005)
    ap.add_argument("--output", type=Path, required=True,
                    help="A dedicated output directory for this model/view")
    a = ap.parse_args()
    ids = a.defect_ids if a.defect_ids is not None else ([0,1,2,3,4] if a.view == "T" else [1,3])
    if len(set(ids)) != len(ids) or min(ids) < 0:
        ap.error("Defect IDs must be unique nonnegative integers")
    val, test = read_csv(a.val, ids), read_csv(a.test, ids)
    if {x.image_id for x in val} & {x.image_id for x in test}:
        ap.error("Validation and test image IDs overlap")
    methods = optimize(val, len(ids), a.limit)
    methods["default"] = ((.25,)*len(ids), None)
    out = []
    for method, (ts, feasible) in methods.items():
        for split, data in (("val", val), ("test", test)):
            out.append(dict(run=a.run, view=a.view, method=method, split=split,
                            feasible_on_val=feasible, **metrics(counts(data, ts))))
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.output/"enterprise_image_level.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, out[0].keys())
        writer.writeheader()
        writer.writerows(out)
    meta = {k: {"thresholds": dict(zip(ids, ts)), "feasible_on_val": ok}
            for k, (ts, ok) in methods.items()}
    (a.output/"thresholds.json").write_text(
        json.dumps({"run": a.run, "view": a.view, "fit_split": "val", "limit": a.limit,
                    "methods": meta}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
