"""Run named experiments in isolated attempts; retry a group at the same batch.

Run from the Linux checkout after sourcing the checked-out config.sh.
Only CUDA allocation failures trigger a lower batch. Requires train_one.py
to let exceptions produce a nonzero exit and to write normal run artifacts.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone

OOM = re.compile(r"CUDA out of memory|torch\.cuda\.OutOfMemoryError|CUDA error:\s*out of memory", re.I)
NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def completed(root, name, batch):
    path = root / name
    for fname in ("DONE", "weights/best.pt", "results.csv", "metrics.json"):
        p = path / fname
        if not p.is_file() or p.stat().st_size == 0:
            return False
    with (path / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        if not list(csv.DictReader(f)):
            return False
    payload = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    # No auto-batch or resume into a differently configured attempt.
    if payload.get("batch") != batch:
        return False
    # Check the trainer's actual recorded batch too, without importing PyYAML.
    args_file = path / "args.yaml"
    if not args_file.is_file():
        return False
    args = re.search(r"(?m)^batch:\s*(\d+)\s*(?:#.*)?$", args_file.read_text(encoding="utf-8"))
    return bool(args and int(args.group(1)) == batch)


def execute(root, script, spec, batch, extras):
    name, view, imgsz, model = spec.split(":", 3)
    if not NAME.fullmatch(name) or view not in ("B", "F", "T") or int(imgsz) < 1:
        raise ValueError("Invalid experiment: " + spec)
    argv = [sys.executable, "-u", str(script), "--name", name, "--view", view,
            "--imgsz", imgsz, "--model", model, "--batch", str(batch)]
    argv += extras
    env = dict(os.environ, RUNS=str(root), PYTHONIOENCODING="utf-8")
    oom = False
    with (root / (name + ".log")).open("w", encoding="utf-8") as log:
        with subprocess.Popen(argv, cwd=script.parent, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
                oom = oom or bool(OOM.search(line))
            rc = process.wait()
    if oom:
        return name, "oom", rc
    if rc:
        return name, "failed", rc
    try:
        valid = completed(root, name, batch)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print("Artifact verification failed:", exc, file=sys.stderr)
        valid = False
    return name, "ok" if valid else "missing_or_inconsistent_artifacts", rc


def save(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def publish(root, trial, names):
    backup = trial.parent / "previous_outputs"
    backup.mkdir(exist_ok=True)
    moved = []
    archived = []
    try:
        for name in names:
            target = root / name
            if target.exists() or target.is_symlink():
                target.rename(backup / name)
                archived.append(name)
            (trial / name).rename(target)
            moved.append(name)
    except OSError:
        for name in reversed(moved):
            (root / name).rename(trial / name)
        for name in reversed(archived):
            (backup / name).rename(root / name)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Promote only a fully successful group")
    parser.add_argument("--runs", type=Path, default=os.environ.get("RUNS"))
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--batch", type=int, default=8, choices=(4, 8, 16))
    parser.add_argument("--experiment", action="append", required=True,
                        metavar="NAME:VIEW:IMGSZ:MODEL")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--cache", default="ram")
    args = parser.parse_args()
    if not args.runs or not NAME.fullmatch(args.group):
        parser.error("Set RUNS (or --runs) and a safe --group")
    names = [e.split(":", 1)[0] for e in args.experiment]
    if len(names) != len(set(names)):
        parser.error("Experiment names must be unique")
    script = args.script.resolve(strict=True)
    root = args.runs.resolve()
    candidates = [n for n in (16, 8, 4) if n <= args.batch]
    if args.publish:
        for batch in candidates:
            try:
                if all(completed(root, n, batch) for n in names):
                    print("Already completed at common batch", batch, flush=True)
                    return 0
            except (OSError, ValueError, TypeError, AttributeError):
                pass
    runid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    group_dir = args.runs.resolve() / "_attempts" / args.group / runid
    group_dir.mkdir(parents=True, exist_ok=False)
    print("ATTEMPTS:", group_dir, flush=True)
    options = [(k, getattr(args, k)) for k in ("epochs", "patience", "workers", "fraction", "cache")]
    extras = tuple(s for k, v in options for s in ("--" + k, str(v)))
    manifest = {"group": args.group, "requested_batch": args.batch, "attempts": [], "status": "running"}
    manifest_path = group_dir / "manifest.json"
    for batch in candidates:
        trial = group_dir / ("batch_" + str(batch))
        trial.mkdir()
        current = {"batch": batch, "path": str(trial), "experiments": []}
        manifest["attempts"].append(current)
        save(manifest_path, manifest)
        for spec in args.experiment:
            name, status, rc = execute(trial, script, spec, batch, extras)
            current["experiments"].append({"name": name, "status": status, "exit_code": rc})
            save(manifest_path, manifest)
            if status != "ok":
                break
        if status == "ok":
            if args.publish:
                publish(root, trial, names)
            manifest.update(status="ok", actual_batch=batch, successful_root=str(root if args.publish else trial))
            save(manifest_path, manifest)
            print("SUCCESS:", manifest_path, flush=True)
            return 0
        if status != "oom":
            break
    manifest["status"] = status
    save(manifest_path, manifest)
    return 75 if status == "oom" else 1


if __name__ == "__main__":
    raise SystemExit(main())
