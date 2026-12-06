#!/usr/bin/env python3
"""Benchmark batch-1 fused FP16 network forward passes under the T2 protocol."""
import argparse
import csv
import math
from pathlib import Path
import statistics

import torch
from ultralytics import YOLO

WARMUP = 50
MEASUREMENTS = 300


@torch.inference_mode()
def benchmark(path, example):
    model = YOLO(str(path)).model.to(example.device).eval().float()
    model.fuse(verbose=False)
    model.half()
    for _ in range(WARMUP):
        model(example)
        torch.cuda.synchronize(example.device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(MEASUREMENTS):
        start.record()
        model(example)
        end.record()
        torch.cuda.synchronize(example.device)
        samples.append(start.elapsed_time(end))
    p90 = sorted(samples)[math.ceil(0.9 * len(samples)) - 1]
    return statistics.median(samples), p90


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--pruned", required=True, type=Path)
    parser.add_argument("--finetuned", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    inputs = {
        "T_p2_1280": args.teacher,
        "T_base_1280": args.baseline,
        "T_p2_1280_prune50": args.pruned,
        "T_p2_1280_prune50_ft": args.finetuned,
    }
    example = torch.randn(1, 3, 1280, 1280, dtype=torch.float16, device=args.device)
    rows = []
    for name, path in inputs.items():
        median, p90 = benchmark(path, example)
        print(f"{name}: median {median:.3f} ms, p90 {p90:.3f} ms", flush=True)
        rows.append((name, round(median, 3), round(p90, 3)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("run", "median_ms", "p90_ms"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
