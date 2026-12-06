"""Losses for channel-wise and defect-aware YOLO feature distillation."""
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


LAYERS = (19, 22, 25, 28)


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def channel_loss(student, teacher):
    temperature = 4.0
    log_student = F.log_softmax(student.float().flatten(2) / temperature, dim=-1)
    log_teacher = F.log_softmax(teacher.float().flatten(2) / temperature, dim=-1)
    return F.kl_div(log_student, log_teacher, reduction="sum", log_target=True) * (
        temperature**2 / (student.shape[0] * student.shape[1])
    )


@torch.no_grad()
def foreground_mask(boxes, indices, batch_size, height, width):
    """Build normalized per-image masks from the batch's normalized xywh boxes."""
    scale = boxes.new_tensor([width, height])
    x = torch.arange(width, device=boxes.device).view(1, 1, width)
    y = torch.arange(height, device=boxes.device).view(1, height, 1)
    masks = boxes.new_zeros((batch_size, height, width))
    for index in range(batch_size):
        image_boxes = boxes[indices == index]
        if not image_boxes.numel():
            continue
        center = image_boxes[..., :2] * scale
        extent = image_boxes[..., 2:] * scale
        lower = (center - 0.5 * extent).floor()
        upper = (center + 0.5 * extent).ceil()
        center = center.floor().clamp_min(0)
        center = torch.minimum(center, scale - 1)
        tiny = extent.prod(dim=1, keepdim=True) < 1
        lower = torch.where(tiny, center, lower)
        upper = torch.where(tiny, center + 1, upper)
        grid = (
            (x >= lower[:, 0, None, None]) & (x < upper[:, 0, None, None])
            & (y >= lower[:, 1, None, None]) & (y < upper[:, 1, None, None])
        )
        coverage = grid.sum(dim=(1, 2)).clamp_min(1)
        overlaps = (grid / coverage[:, None, None]).amax(dim=0)
        masks[index] = overlaps / overlaps.sum().clamp_min(1e-12)
    return masks


def feature_losses(student, teacher, boxes, indices):
    error = (student.float() - teacher.float()).square().mean(dim=1)
    foreground = foreground_mask(boxes, indices, student.shape[0], *student.shape[-2:])
    background = foreground.eq(0)
    fg_loss = (error * foreground).sum(dim=(1, 2)).mean()
    bg_loss = ((error * background).sum(dim=(1, 2)) / background.sum(dim=(1, 2)).clamp_min(1)).mean()
    return fg_loss, 0.05 * bg_loss


def raw_scales(predictions):
    return predictions[1] if isinstance(predictions, tuple) else predictions


def good_loss(student, teacher, good, class_start):
    numerator = student[0].new_zeros((), dtype=torch.float32)
    anchor_count = 0
    for student_scale, teacher_scale in zip(student, teacher, strict=True):
        logits = student_scale[good, class_start:].float()
        targets = teacher_scale[good, class_start:].float().sigmoid()
        anchor_weight = 1 + (logits.detach().sigmoid().amax(dim=1, keepdim=True) > 0.1).float()
        numerator = numerator + (F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * anchor_weight).sum()
        anchor_count += logits.numel()
    return numerator / max(anchor_count, 1)


class DistillationCriterion:
    """Live training criterion. The teacher and hook handles never enter model weights."""

    def __init__(self, model, teacher, method, calibration_steps, output):
        self.detector = model.init_criterion()
        self.teacher = teacher
        self.method = method
        self.adapters = model.kd_adapters
        self.class_start = 4 * model.model[-1].reg_max
        self.calibration_steps = calibration_steps
        self.output = output
        self.student_features = {}
        self.teacher_features = {}
        self.coefficients = None
        self.totals = torch.zeros(4, device=next(model.parameters()).device)
        self.calibration_count = 0
        self.good_images = self.totals.new_zeros((), dtype=torch.int64)
        self.good_batches = self.totals.new_zeros((), dtype=torch.int64)
        self.handles = []
        for network, features in ((model, self.student_features), (teacher, self.teacher_features)):
            for index in LAYERS:
                def save_feature(_module, _inputs, result, index=index, features=features):
                    features[index] = result

                self.handles.append(network.model[index].register_forward_hook(save_feature))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.student_features.clear()
        self.teacher_features.clear()

    def calibrate(self, detection, foreground, background, good):
        self.totals += torch.stack((detection.detach(), foreground.detach(), background.detach(), good.detach())).float()
        self.calibration_count += 1
        if self.calibration_count != self.calibration_steps:
            return
        detection, foreground, background, good = (self.totals / self.calibration_count).tolist()
        beta = None
        if self.method == "dakd":
            beta = 0.5 * foreground / good if good > 0 else 1.0
        distill = foreground + background + (beta or 0) * good
        if not all(math.isfinite(x) for x in (detection, foreground, background, good, distill)) or min(detection, distill) <= 0:
            raise RuntimeError("Distillation calibration has zero or non-finite loss")
        self.coefficients = {
            "method": self.method,
            "iterations": self.calibration_count,
            "lambda": 0.5 * detection / distill,
            "beta": beta,
            "mean_detection_per_image": detection,
            "mean_feature_or_foreground": foreground,
            "mean_background_weighted": background,
            "mean_good": good,
            "good_images_during_calibration": int(self.good_images),
            "beta_calibrated": self.method == "dakd" and good > 0,
        }
        write_json(self.output, self.coefficients)
        print("KD_CALIBRATION", json.dumps(self.coefficients), flush=True)

    def distill(self, predictions, batch):
        with torch.no_grad():
            teacher_predictions = self.teacher(batch["img"].half())
        try:
            adapted = [self.adapters[str(i)](self.student_features[i]) for i in LAYERS]
            target = [self.teacher_features[i] for i in LAYERS]
            zero = adapted[0].new_zeros((), dtype=torch.float32)
            if self.method == "cwd":
                return sum(channel_loss(s, t) for s, t in zip(adapted, target, strict=True)) / len(LAYERS), zero, zero
            indices = batch["batch_idx"].long().view(-1)
            size = batch["img"].shape[0]
            good = torch.ones(size, dtype=torch.bool, device=indices.device)
            good[indices] = False
            self.good_images += good.sum()
            self.good_batches += good.any()
            pairs = [
                feature_losses(s, t, batch["bboxes"].float(), indices)
                for s, t in zip(adapted, target, strict=True)
            ]
            fg = sum(pair[0] for pair in pairs) / len(pairs)
            bg = sum(pair[1] for pair in pairs) / len(pairs)
            clean = good_loss(raw_scales(predictions), raw_scales(teacher_predictions), good, self.class_start)
            return fg, bg, clean
        finally:
            self.student_features.clear()
            self.teacher_features.clear()

    def __call__(self, predictions, batch):
        loss, items = self.detector(predictions, batch)
        size = batch["img"].shape[0]
        if self.coefficients is None:
            with torch.no_grad():
                fg, bg, clean = self.distill(predictions, batch)
                self.calibrate(loss.sum() / size, fg, bg, clean)
            return loss, items
        fg, bg, clean = self.distill(predictions, batch)
        weight = self.coefficients
        kd = fg + bg + (weight["beta"] or 0) * clean
        return torch.cat((loss, (size * weight["lambda"] * kd).reshape(1))), items
