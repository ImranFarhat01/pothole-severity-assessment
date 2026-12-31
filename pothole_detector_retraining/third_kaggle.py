"""Training of the third round on a free Kaggle GPU. Rules: README_THIRD.md.

Runs as a Kaggle script with one private dataset: set/ (images and labels, train and val),
starts/ (the three halves-india models of the second round) and code/pothole_trainer.py.
Everything needed later is written to /kaggle/working.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.254"], check=True)

import torch
from ultralytics import YOLO

EPOCHS, HOURS = 40, 11.0
SEEDS = {"third": 0, "third-2": 1, "third-3": 2}
STARTS = {"third": "halves-india", "third-2": "halves-india-2", "third-3": "halves-india-3"}
started = time.time()


def main():
    root = next(p.parent for p in Path("/kaggle/input").rglob("starts") if p.is_dir())
    sys.path.insert(0, str(root / "code"))
    from pothole_trainer import PotholeTrainer
    data, out = Path("/kaggle/temp/set"), Path("/kaggle/working")
    shutil.copytree(root / "set", data)
    yaml = data / "data.yaml"
    yaml.write_text(f"path: {data}\ntrain: images/train\nval: images/val\nnames:\n  0: pothole\n  1: patch\n")
    print(torch.__version__, torch.cuda.get_device_name(0), {s: len(list((data / 'images' / s).glob('*.jpg'))) for s in ("train", "val")})
    for name in sys.argv[1:] or SEEDS:
        YOLO(str(root / "starts" / f"{STARTS[name]}.pt")).train(
            trainer=PotholeTrainer, data=str(yaml), device=0, epochs=EPOCHS, patience=12, deterministic=True, workers=4,
            project="/kaggle/temp/runs", name=name, exist_ok=True, cos_lr=True, close_mosaic=10, plots=False,
            imgsz=640, batch=16, optimizer="AdamW", lr0=0.0002, warmup_bias_lr=0.0, seed=SEEDS[name])
        shutil.copy(f"/kaggle/temp/runs/{name}/weights/best.pt", out / f"{name}.pt")
        shutil.copy(f"/kaggle/temp/runs/{name}/results.csv", out / f"{name}.csv")
        print(name, "is trained after", round((time.time() - started) / 3600, 2), "hours", flush=True)


main()
