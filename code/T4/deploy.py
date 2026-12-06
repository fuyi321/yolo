#!/usr/bin/env python3
"""Export and evaluate one TensorRT deployment case, or collect finished cases."""
import argparse
import csv
from contextlib import contextmanager
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import time

import yaml

from prepare_calibration import DEFECT_IDS, defect, images


MODELS = {
    "T_p2_1280_prune50_dakd": ("T", "T3"),
    "T_base_1280": ("T", "v1_final"),
    "T_p2_1280": ("T", "v1_final"),
    "T_p2_1280_prune50_ft": ("T", "T2"),
    "B_base_640": ("B", "v1_final"),
    "F_base_640": ("F", "v1_final"),
}
BUILDER_LEVEL = 2
CALIBRATION_BATCH = 8
VARIANTS = ("pt_fp32", "pt_fp16", "trt_fp16", "trt_int8_val", "trt_int8_train_balanced")


def save(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def engine_metadata(path):
    with path.open("rb") as handle:
        length = int.from_bytes(handle.read(4), "little", signed=True)
        if not 1 <= length <= 1024 * 1024:
            raise RuntimeError("Invalid Ultralytics engine metadata")
        return json.loads(handle.read(length))


def stack_images(examples):
    import torch

    return torch.stack([example["img"] for example in examples])


@contextmanager
def builder_policy(size, directory, int8):
    """Use batch 1 for runtime and a separate, batched INT8 calibration profile."""
    import tensorrt as trt
    import torch
    from ultralytics.engine.exporter import Exporter

    original = trt.Builder
    stock_loader = Exporter.get_int8_calibration_dataloader
    previous_threads = torch.get_num_threads()
    audit = {}
    dataset = None

    def capture_dataset(exporter, prefix=""):
        nonlocal dataset
        loader = stock_loader(exporter, prefix)
        dataset = loader.dataset
        return loader

    class BatchedMinMaxCalibrator(trt.IInt8Calibrator):
        def __init__(self):
            super().__init__()
            self.loader = iter(torch.utils.data.DataLoader(
                dataset, batch_size=CALIBRATION_BATCH, shuffle=False, num_workers=4,
                prefetch_factor=1, pin_memory=True, collate_fn=stack_images,
            ))
            self.images = 0
            self.batches = 0
            self.padded = 0
            self.buffer = None

        def get_algorithm(self):
            return trt.CalibrationAlgoType.MINMAX_CALIBRATION

        def get_batch_size(self):
            # The SDK requires 1 here for explicit dynamic shapes. The
            # separate calibration profile sets the actual input tensor shape.
            return 1

        def get_batch(self, names):
            images = next(self.loader, None)
            if images is None:
                return None
            self.images += images.shape[0]
            self.batches += 1
            images = images.to("cuda", non_blocking=True)
            remainder = CALIBRATION_BATCH - images.shape[0]
            if remainder:
                self.padded += remainder
                images = torch.cat((images, images[-1:].expand(remainder, -1, -1, -1)))
            self.buffer = images.float().div_(255.0).contiguous()
            torch.cuda.current_stream().synchronize()
            return [int(self.buffer.data_ptr())]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, cache):
            (directory / "checkpoint.cache").write_bytes(cache)

    class ConfiguredBuilder:
        def __init__(self, logger):
            self.builder = original(logger)

        def create_builder_config(self):
            config = self.builder.create_builder_config()
            config.builder_optimization_level = BUILDER_LEVEL
            print("TRT_BUILDER_LEVEL", config.builder_optimization_level, flush=True)
            return config

        def build_serialized_network(self, network, config):
            if not int8:
                return self.builder.build_serialized_network(network, config)
            profile = self.builder.create_optimization_profile()
            shape = (CALIBRATION_BATCH, 3, size, size)
            if network.num_inputs != 1 or network.get_input(0).shape[0] != -1:
                raise RuntimeError("INT8 calibration requires one dynamic-batch network input")
            name = network.get_input(0).name
            profile.set_shape(name, min=shape, opt=shape, max=shape)
            if not profile or tuple(profile.get_shape(name)[1]) != shape:
                raise RuntimeError("Failed to configure the separate INT8 calibration input")
            if not config.set_calibration_profile(profile):
                raise RuntimeError("TensorRT rejected the separate INT8 calibration profile")
            calibrator = BatchedMinMaxCalibrator()
            config.int8_calibrator = calibrator
            engine = self.builder.build_serialized_network(network, config)
            if engine is None or calibrator.images != len(dataset):
                raise RuntimeError(f"INT8 calibration covered {calibrator.images} of {len(dataset)} images")
            audit.update(
                images=calibrator.images, profile_batch=CALIBRATION_BATCH,
                batches=calibrator.batches, padding_repeats=calibrator.padded,
            )
            print("TRT_CALIBRATION_AUDIT", json.dumps(audit), flush=True)
            return engine

        def __getattr__(self, name):
            return getattr(self.builder, name)

    trt.Builder = ConfiguredBuilder
    Exporter.get_int8_calibration_dataloader = capture_dataset
    torch.set_num_threads(2)
    try:
        yield audit
    finally:
        trt.Builder = original
        Exporter.get_int8_calibration_dataloader = stock_loader
        torch.set_num_threads(previous_threads)


def artifact_for(source, variant, calibration, size, directory, expected):
    from ultralytics import YOLO

    if variant.startswith("pt_"):
        return source
    staging = directory / "checkpoint.pt"
    output = directory / "checkpoint.engine"
    build_record = directory / "build.json"
    if build_record.exists():
        previous = json.loads(build_record.read_text())
        if previous["spec"] != expected or previous["engine_sha256"] != digest(output):
            raise RuntimeError("Build record does not match the requested engine and source")
        return output

    if output.exists():
        output.rename(directory / f"interrupted-{time.time_ns()}.engine")
    if staging.exists() and digest(staging) != expected["checkpoint_sha256"]:
        raise RuntimeError("Staged PT file does not match the source")
    if not staging.exists():
        shutil.copyfile(source, staging)
    int8 = variant.startswith("trt_int8")
    options = {
        "format": "engine", "half": not int8, "int8": int8, "imgsz": size,
        "batch": 1, "device": 0, "workspace": 2, "simplify": False,
        "nms": False, "verbose": False,
    }
    if int8:
        options.update(data=str(calibration), fraction=1.0, dynamic=True)
    start = time.monotonic()
    with builder_policy(size, directory, int8) as calibration_audit:
        generated = Path(YOLO(str(staging)).export(**options))
    if generated.resolve() != output.resolve() or not output.is_file():
        raise RuntimeError("Export did not create the expected engine")
    metadata = engine_metadata(output)
    if metadata.get("batch") != 1 or metadata.get("imgsz") != [size, size]:
        raise RuntimeError(f"Wrong batch or input shape in engine metadata: {metadata}")
    export_args = metadata.get("args", {})
    if export_args.get("int8") != int8 or export_args.get("half") != (not int8):
        raise RuntimeError(f"Wrong engine precision in metadata: {export_args}")
    save(build_record, {
        "spec": expected,
        "engine_sha256": digest(output),
        "engine_metadata": metadata,
        "calibration_audit": calibration_audit,
        "build_seconds": round(time.monotonic() - start, 2),
    })
    return output


def detection_metrics(path, data, size, half, directory):
    from ultralytics import YOLO

    detector = YOLO(str(path), task="detect")
    result = detector.val(
        data=str(data), split="test", imgsz=size, batch=1, half=half, device=0,
        workers=2, plots=False, verbose=False, rect=False, project=str(directory), name="test", exist_ok=True,
    )
    return {
        "P": float(result.box.mp), "R": float(result.box.mr),
        "mAP50": float(result.box.map50), "mAP50-95": float(result.box.map),
        "val_inference_ms": float(result.speed["inference"]),
        "per_class": {
            result.names[int(c)]: {
                "AP50": float(result.box.ap50[i]), "AP50-95": float(result.box.ap[i]),
            }
            for i, c in enumerate(result.box.ap_class_index)
        },
    }


def image_metrics(detector, data, side, options):
    config = yaml.safe_load(data.read_text())
    root = Path(config["path"])
    image_dir = root / config["test"]
    label_dir = root / "labels/test"
    ids = DEFECT_IDS[side]
    truth = {p.name: defect(label_dir / (p.stem + ".txt"), ids) for p in images(image_dir)}
    scores = {}
    for output in detector.predict(source=str(image_dir), stream=True, conf=0.1, **options):
        name = Path(output.path).name
        if name in scores:
            raise RuntimeError(f"Duplicate prediction in {side} test split")
        scores[name] = max(
            (score for cls, score in zip(output.boxes.cls.tolist(), output.boxes.conf.tolist()) if int(cls) in ids),
            default=0.0,
        )
    if scores.keys() != truth.keys():
        raise RuntimeError("Image-level inference did not cover the exact test split")

    counts = {}
    for threshold in (0.10, 0.25, 0.40):
        tp = sum(truth[name] and scores[name] >= threshold for name in truth)
        fp = sum(not truth[name] and scores[name] >= threshold for name in truth)
        fn = sum(truth.values()) - tp
        tn = len(truth) - sum(truth.values()) - fp
        counts[str(threshold)] = {
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "miss_rate": fn / (fn + tp) if fn + tp else None,
            "false_alarm": fp / (fp + tn) if fp + tn else None,
            "NG_in_pred_OK": fn / (fn + tn) if fn + tn else None,
            "OK_in_pred_NG": fp / (fp + tp) if fp + tp else None,
        }
    return {"n_test": len(truth), "n_gt_ng": sum(truth.values()), "thresholds": counts}


def latency(detector, size, options):
    import numpy as np
    import torch

    image = np.zeros((size, size, 3), dtype=np.uint8)
    for _ in range(50):
        detector.predict(source=image, **options)
        torch.cuda.synchronize()
    samples = []
    for _ in range(300):
        start = time.perf_counter_ns()
        detector.predict(source=image, **options)
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "latency_median_ms": statistics.median(samples),
        "latency_p90_ms": sorted(samples)[math.ceil(0.90 * len(samples)) - 1],
    }


def run(args):
    import torch
    from ultralytics import YOLO

    side, phase = MODELS[args.model]
    size = 1280 if side == "T" else 640
    source = (args.work / "runs" / phase / args.model / "weights/best.pt").resolve()
    data = (args.dataset / f"chip_{side}.yaml").resolve()
    calibration = data
    if args.variant == "trt_int8_train_balanced":
        calibration = args.output / "calib" / side / "calib.yaml"
    fingerprint = {
        "model": args.model, "variant": args.variant, "imgsz": size, "batch": 1,
        "builder_level": BUILDER_LEVEL if args.variant.startswith("trt_") else None,
        "checkpoint_sha256": digest(source),
        "dataset_yaml_sha256": digest(data),
        "calibration_yaml_sha256": digest(calibration) if args.variant.startswith("trt_int8") else None,
    }
    if args.variant.startswith("trt_int8"):
        fingerprint["calibration_batch"] = CALIBRATION_BATCH
    if args.variant == "trt_int8_train_balanced":
        fingerprint["calibration_list_sha256"] = digest(calibration.with_name("calib_images.txt"))
    directory = args.output / "cases" / args.model / args.variant
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "record.json"
    if record.exists():
        previous = json.loads(record.read_text())
        if previous["spec"] != fingerprint or previous["artifact_sha256"] != digest(Path(previous["artifact"])):
            raise RuntimeError("Finished case does not match the inputs or artifact")
        print("REUSE", args.model, args.variant, flush=True)
        return
    tick = time.monotonic()
    artifact = artifact_for(source, args.variant, calibration, size, directory, fingerprint)
    half = args.variant in ("pt_fp16", "trt_fp16")
    metrics = detection_metrics(artifact, data, size, half, directory)
    gc.collect()
    torch.cuda.empty_cache()
    model = YOLO(str(artifact), task="detect")
    options = {"imgsz": size, "half": half, "device": 0, "batch": 1, "verbose": False, "save": False, "rect": False}
    image = image_metrics(model, data, side, options)
    speed = latency(model, size, options)
    result = {
        "spec": fingerprint, "artifact": str(artifact), "artifact_sha256": digest(artifact),
        "size_bytes": artifact.stat().st_size, "elapsed_seconds": round(time.monotonic() - tick, 2),
        "detection": metrics, "image_level": image, **speed,
    }
    save(record, result)
    print("CASE_DONE", args.model, args.variant, "seconds", result["elapsed_seconds"], flush=True)


def collect(output):
    rows = []
    classes = []
    for model in MODELS:
        f16 = json.loads((output / "cases" / model / "trt_fp16" / "record.json").read_text())
        reference = f16["detection"]["per_class"]
        for variant in VARIANTS:
            payload = json.loads((output / "cases" / model / variant / "record.json").read_text())
            detection = payload["detection"]
            image = payload["image_level"]
            baseline = image["thresholds"]["0.25"]
            if payload["spec"]["model"] != model or payload["spec"]["variant"] != variant:
                raise RuntimeError("Case artifact is not the requested row")
            row = {
                "model": model, "view": MODELS[model][0], "format": variant,
                "imgsz": payload["spec"]["imgsz"], "batch": 1,
                "size_bytes": payload["size_bytes"], "size_MB": round(payload["size_bytes"] / 1e6, 6),
                "latency_median_ms": round(payload["latency_median_ms"], 4),
                "latency_p90_ms": round(payload["latency_p90_ms"], 4),
                "val_inference_ms": detection["val_inference_ms"],
                "test_mAP50": detection["mAP50"], "test_mAP50-95": detection["mAP50-95"],
                "test_P": detection["P"], "test_R": detection["R"],
                "n_test": image["n_test"],
                **{f"{k}@0.25": v for k, v in baseline.items()},
            }
            for label, values in detection["per_class"].items():
                row[f"test_AP50-95_{label}"] = values["AP50-95"]
                classes.append({
                    "model": model, "format": variant, "class": label,
                    **values,
                    "delta_AP50_vs_TRT_FP16": values["AP50"] - reference[label]["AP50"],
                    "delta_AP50-95_vs_TRT_FP16": values["AP50-95"] - reference[label]["AP50-95"],
                })
            rows.append(row)
    for filename, records in (("deploy_table.csv", rows), ("per_class.csv", classes)):
        fields = list(dict.fromkeys(key for row in records for key in row))
        with (output / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    print("T4_TABLES", len(rows), len(classes), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.output.resolve())
    elif not all((args.work, args.dataset, args.model, args.variant)):
        parser.error("--work, --dataset, --model and --variant are needed for an individual case")
    else:
        args.output = args.output.resolve()
        run(args)


if __name__ == "__main__":
    main()
