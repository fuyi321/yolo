#!/usr/bin/env python3
"""DO NOT RUN on the official r4 package (BFT_all_classes_r4_*). That package is already
split 70/15/15 and T has six classes A/Z/H/B/D/M. Use 01_data.sh instead, which only
unzips and writes chip_{B,F,T}.yaml. This script is kept only for old unsplit data_X
folders (T five-class A/Z/H/B/W).

Build YOLO train/val/test splits for views B/F/T from the raw data_X/{images,labels} folders.

Split rule (deterministic, no randomness): group by chip ID (e.g. "25DPKB037DM000_DM1A2"; a trailing "-02" on
the lot is ignored), md5(chip_id) % 100 -> <70 train, 70-84 val, >=85 test. The same chip therefore lands in the
same split in every view, and duplicate shots of one chip never straddle splits.
Images whose label file is missing are excluded (listed in excluded.txt). Empty label files = background images (kept).
Files are hard-linked (no extra disk space); falls back to copy.
Usage: python prepare_data.py --raw /root/autodl-tmp/raw --out /root/autodl-tmp/datasets
"""
import argparse, hashlib, os, re, shutil, json
from collections import Counter

NAMES = {
    "B": ["Hou+", "Hou-", "H+", "H-"],
    "F": ["Qian+", "Qian-", "Q+", "Q-"],
    "T": ["A", "Z", "H", "B", "W"],
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def chip_id(name: str) -> str:
    stem = os.path.splitext(name)[0]
    m = re.match(r"(.+?)_([BFT])_\d", stem)
    key = m.group(1) if m else "_".join(stem.split("_")[:2])
    parts = key.split("_")
    parts[0] = re.sub(r"-\d+$", "", parts[0])
    return "_".join(parts[:2])


def split_of(name: str) -> str:
    h = int(hashlib.md5(chip_id(name).encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/root/autodl-tmp/raw", help="folder containing data_B, data_F, data_T")
    ap.add_argument("--out", default="/root/autodl-tmp/datasets")
    ap.add_argument("--views", default="BFT")
    a = ap.parse_args()
    summary = {}
    for v in a.views:
        src = os.path.join(a.raw, f"data_{v}")
        dst = os.path.join(a.out, f"chip_{v}")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        for s in ("train", "val", "test"):
            os.makedirs(os.path.join(dst, "images", s))
            os.makedirs(os.path.join(dst, "labels", s))
        imgs = sorted(f for f in os.listdir(os.path.join(src, "images")) if os.path.splitext(f)[1].lower() in IMG_EXT)
        n_img, n_inst, excluded = Counter(), {s: Counter() for s in ("train", "val", "test")}, []
        bg = Counter()
        for f in imgs:
            stem = os.path.splitext(f)[0]
            lab = os.path.join(src, "labels", stem + ".txt")
            if not os.path.exists(lab):
                excluded.append(f)
                continue
            s = split_of(f)
            link(os.path.join(src, "images", f), os.path.join(dst, "images", s, f))
            link(lab, os.path.join(dst, "labels", s, stem + ".txt"))
            n_img[s] += 1
            lines = [l.split() for l in open(lab, encoding="utf-8", errors="ignore") if l.strip()]
            if not lines:
                bg[s] += 1
            for p in lines:
                n_inst[s][NAMES[v][int(p[0])]] += 1
        with open(os.path.join(dst, "excluded.txt"), "w") as fh:
            fh.write("\n".join(excluded))
        yaml = os.path.join(a.out, f"chip_{v}.yaml")
        with open(yaml, "w", encoding="utf-8") as fh:
            fh.write(f"path: {dst}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
            for i, n in enumerate(NAMES[v]):
                fh.write(f"  {i}: '{n}'\n")
        summary[v] = {"images": dict(n_img), "background_images": dict(bg),
                      "instances": {s: dict(c) for s, c in n_inst.items()}, "excluded_no_label": excluded}
        print(v, json.dumps(summary[v], ensure_ascii=False))
    with open(os.path.join(a.out, "split_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
