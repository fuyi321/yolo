#!/usr/bin/env python3
"""Train a pruned YOLO11s-P2 student with CWD or defect-aware distillation."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import load_checkpoint

from distillation import DistillationCriterion, LAYERS, write_json


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class DistillationTrainer(DetectionTrainer):
    def __init__(self, overrides, options):
        self.options = options
        self.criterion = None
        self.resume_state = None
        self.gradient_layers = set()
        super().__init__(overrides=overrides)

    @property
    def state_file(self):
        return self.wdir / "distillation-state.pt"

    def setup_model(self):
        self.model, checkpoint = load_checkpoint(self.model)
        if not self.resume:
            return None
        self.resume_state = torch.load(self.state_file, map_location="cpu", weights_only=True)
        if self.resume_state["epoch"] != checkpoint["epoch"]:
            raise RuntimeError("Last training checkpoint and distillation state are from different epochs")
        return checkpoint

    def build_optimizer(self, model, *args, **kwargs):
        teacher = YOLO(str(self.options.teacher)).model.to(self.device).eval().half()
        teacher.requires_grad_(False)
        if model.names != teacher.names:
            raise RuntimeError("Student and teacher do not share class ordering")
        if hasattr(self.ema.ema, "kd_adapters"):
            raise RuntimeError("EMA must be created before attaching training-only modules")
        model.kd_adapters = nn.ModuleDict({
            str(i): nn.Conv2d(
                model.model[i].cv2.conv.out_channels,
                teacher.model[i].cv2.conv.out_channels,
                kernel_size=1,
                bias=False,
            )
            for i in LAYERS
        }).to(self.device)
        self.criterion = DistillationCriterion(
            model,
            teacher,
            self.options.method,
            4 if self.options.smoke else 50,
            self.save_dir / "distillation.json",
        )
        model.criterion = self.criterion
        if self.resume_state is not None:
            model.kd_adapters.load_state_dict(self.resume_state["adapters"])
            checkpoint = self.resume_state
            self.criterion.coefficients = checkpoint["coefficients"]
            self.criterion.good_images.copy_(checkpoint["good_images"])
            self.criterion.good_batches.copy_(checkpoint["good_batches"])
            self.gradient_layers.update(checkpoint["gradient_layers"])
        for name, adapter in model.kd_adapters.items():
            self.watch_gradient(name, adapter.weight)
        optimizer = super().build_optimizer(model, *args, **kwargs)
        optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        if not all(id(parameter) in optimized for parameter in model.kd_adapters.parameters()):
            raise RuntimeError("An adapter is missing from the optimizer")
        return optimizer

    def watch_gradient(self, name, parameter):
        if name in self.gradient_layers:
            return

        def check(gradient):
            if torch.isfinite(gradient).all() and gradient.abs().max() > 0:
                self.gradient_layers.add(name)
                handle.remove()

        handle = parameter.register_hook(check)

    def save_model(self):
        super().save_model()
        if self.criterion.coefficients is None:
            return
        state = {
            "epoch": self.epoch,
            "adapters": self.model.kd_adapters.state_dict(),
            "coefficients": self.criterion.coefficients,
            "good_images": int(self.criterion.good_images),
            "good_batches": int(self.criterion.good_batches),
            "gradient_layers": sorted(self.gradient_layers),
        }
        temporary = self.state_file.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(self.state_file)

    def finish(self, student):
        if set(self.gradient_layers) != set(map(str, LAYERS)):
            raise RuntimeError("At least one adapter did not receive a finite nonzero gradient")
        if self.criterion.coefficients is None:
            raise RuntimeError("Did not finish distillation coefficient calibration")
        self.criterion.close()
        checkpoint_model = YOLO(str(self.best)).model
        original = YOLO(str(student)).model
        if {key: value.shape for key, value in checkpoint_model.state_dict().items()} != {
            key: value.shape for key, value in original.state_dict().items()
        }:
            raise RuntimeError("Export checkpoint has a different topology or training-only weights")
        if hasattr(checkpoint_model, "kd_adapters") or isinstance(getattr(checkpoint_model, "criterion", None), DistillationCriterion):
            raise RuntimeError("Training-only objects leaked into the checkpoint")
        report = {
            **self.criterion.coefficients,
            "adapter_gradient_layers": sorted(self.gradient_layers),
            "good_images_during_training": int(self.criterion.good_images),
            "batches_with_good_images": int(self.criterion.good_batches),
            "teacher_sha256": sha256(self.options.teacher),
            "student_start_sha256": sha256(student),
            "best_sha256": sha256(self.best),
        }
        write_json(self.save_dir / "distillation.json", report)
        (self.save_dir / "TRAIN_DONE").touch()
        print("KD_CHECKPOINT_VERIFIED", self.save_dir.name, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--method", required=True, choices=("cwd", "dakd"))
    cli.add_argument("--teacher", required=True, type=Path)
    cli.add_argument("--student", required=True, type=Path)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--project", required=True, type=Path)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--resume", action="store_true")
    options = cli.parse_args()
    name = f"T_p2_1280_prune50_{options.method}"
    run = options.project / name
    if run.exists() and not options.resume:
        raise FileExistsError(run)
    model = options.student.resolve()
    overrides = {
        "model": str(model),
        "data": str(options.data.resolve()),
        "project": str(options.project.resolve()),
        "name": name,
        "device": "0",
        "imgsz": 1280,
        "batch": options.batch,
        "workers": options.workers if not options.smoke else 2,
        "epochs": 80 if not options.smoke else 1,
        "patience": 30,
        "cache": "ram" if not options.smoke else False,
        "optimizer": "SGD",
        "lr0": 0.01,
        "seed": 0,
        "deterministic": True,
        "amp": True,
        "plots": not options.smoke,
        "fraction": 1.0 if not options.smoke else 0.035,
    }
    if options.resume:
        last = run / "weights/last.pt"
        if not last.is_file() or not (run / "weights/distillation-state.pt").is_file():
            raise FileNotFoundError("Need both the last checkpoint and matching distillation state")
        overrides["resume"] = str(last.resolve())
    trainer = DistillationTrainer(overrides, options)
    trainer.train()
    trainer.finish(model)


if __name__ == "__main__":
    main()
