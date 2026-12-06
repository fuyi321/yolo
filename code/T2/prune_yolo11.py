#!/usr/bin/env python3
"""Build or fine-tune the YOLO11s-P2 structured-pruning control for T2."""
import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import torch
from torch import nn
import torch_pruning as tp
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import C2f, C2PSA, Detect
from ultralytics.nn.tasks import load_checkpoint

IMAGE_SIZE = 1280
PRUNING_RATIO = 0.5
MIN_REDUCTION = 0.4


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def model_size(model, example):
    model.eval()
    macs, _ = tp.utils.count_ops_and_params(model, example)
    return {"parameters": sum(p.numel() for p in model.parameters()), "gflops": 2 * macs / 1e9}


def conv_shapes(model):
    return {
        name: [module.in_channels, module.out_channels]
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
    }


def prune(args):
    if args.output.exists() or args.report.exists():
        raise FileExistsError("Choose unused student and report paths")
    teacher_digest = sha256(args.teacher)
    model = YOLO(str(args.teacher)).model.to(args.device).float().eval()
    example = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=args.device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    before = model_size(model, example)
    before_shapes = conv_shapes(model)
    with torch.no_grad():
        teacher_output = model(example)[0].shape

    # Protect split widths in stock C2f/C3k2 and the attention widths in C2PSA.
    # This keeps the student's checkpoint loadable with stock Ultralytics.
    ignored = [module for module in model.modules() if isinstance(module, (Detect, C2PSA))]
    ignored += [module.cv1 for module in model.modules() if isinstance(module, C2f)]
    ignored_names = [name for name, module in model.named_modules() if module in ignored]
    pruner = tp.pruner.MetaPruner(
        model,
        example,
        importance=tp.importance.GroupMagnitudeImportance(p=2),
        pruning_ratio=PRUNING_RATIO,
        iterative_steps=5,
        global_pruning=True,
        ignored_layers=ignored,
    )
    for step in range(5):
        pruner.step()
        with torch.no_grad():
            prediction = model(example)[0]
            if prediction.shape != teacher_output or not torch.isfinite(prediction).all():
                raise RuntimeError(f"Invalid detector output after pruning step {step + 1}")
        print(f"Pruning step {step + 1}/5", flush=True)

    after = model_size(model, example)
    report = {
        "teacher_sha256": teacher_digest,
        "ultralytics": version("ultralytics"),
        "torch_pruning": version("torch-pruning"),
        "image_size": IMAGE_SIZE,
        "pruning_ratio": PRUNING_RATIO,
        "flop_method": "2 * Torch-Pruning MACs on a 1x3x1280x1280 input",
        "before": before,
        "after": after,
        "reduction": {metric: 1 - after[metric] / before[metric] for metric in before},
        "ignored_layers": ignored_names,
        "conv_channels_before": before_shapes,
        "conv_channels_after": conv_shapes(model),
    }
    print(json.dumps({key: report[key] for key in ("before", "after", "reduction")}), flush=True)
    if any(value < MIN_REDUCTION for value in report["reduction"].values()):
        raise RuntimeError("Parameter and GFLOP reductions must each reach 40%")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model": deepcopy(model).cpu().half(), "train_args": {"task": "detect"}}
    temporary = args.output.with_suffix(".tmp.pt")
    torch.save(checkpoint, temporary)
    restored = YOLO(str(temporary)).model.to(args.device).eval()
    if conv_shapes(restored) != report["conv_channels_after"]:
        raise RuntimeError("Reloaded checkpoint lost the pruned topology")
    with torch.no_grad():
        prediction = restored(example)[0]
        if prediction.shape != teacher_output or not torch.isfinite(prediction).all():
            raise RuntimeError("Reloaded student failed the 1280 forward check")
    if sha256(args.teacher) != teacher_digest:
        raise RuntimeError("Teacher checkpoint changed")
    temporary.replace(args.output)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


class PrunedDetectionTrainer(DetectionTrainer):
    def setup_model(self):
        # The checkpoint contains the full student module. Its YAML describes the original widths.
        self.model, checkpoint = load_checkpoint(self.model)
        return checkpoint if self.resume else None


def finetune(args):
    overrides = {
        "model": str(args.student.resolve()),
        "data": str(args.data.resolve()),
        "project": str(args.project.resolve()),
        "name": "T_p2_1280_prune50_ft",
        "device": str(args.device),
        "imgsz": IMAGE_SIZE,
        "batch": args.batch,
        "workers": args.workers,
        "epochs": 80,
        "patience": 30,
        "cache": "ram",
        "optimizer": "SGD",
        "lr0": 0.01,
        "seed": 0,
        "deterministic": True,
        "amp": True,
        "plots": True,
    }
    run = args.project / overrides["name"]
    if args.resume:
        overrides["resume"] = str((run / "weights/last.pt").resolve())
        if not Path(overrides["resume"]).is_file():
            raise FileNotFoundError(overrides["resume"])
    elif run.exists():
        raise FileExistsError(f"Fine-tuning directory is already present: {run}")
    trainer = PrunedDetectionTrainer(overrides=overrides)
    trainer.train()
    if conv_shapes(YOLO(str(trainer.best)).model) != conv_shapes(YOLO(str(args.student)).model):
        raise RuntimeError("Fine-tuning changed or reconstructed the student topology")
    (trainer.save_dir / "TRAIN_DONE").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pruning = commands.add_parser("prune")
    pruning.add_argument("--teacher", required=True, type=Path)
    pruning.add_argument("--output", required=True, type=Path)
    pruning.add_argument("--report", required=True, type=Path)
    pruning.add_argument("--device", default="cuda:0")
    tuning = commands.add_parser("finetune")
    tuning.add_argument("--student", required=True, type=Path)
    tuning.add_argument("--data", required=True, type=Path)
    tuning.add_argument("--project", required=True, type=Path)
    tuning.add_argument("--batch", type=int, default=8)
    tuning.add_argument("--workers", type=int, default=8)
    tuning.add_argument("--device", default="0")
    tuning.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "prune":
        prune(args)
    else:
        finetune(args)


if __name__ == "__main__":
    main()
