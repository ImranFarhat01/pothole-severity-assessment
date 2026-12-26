"""Retrain and honestly test the pothole detector. See README.md for the steps.

  python run.py check                     GPU and software check
  python run.py prepare --data "B:\\..."   build the training folder
  python run.py time --model small        measure speed and memory in a few minutes
  python run.py train --model small       train (repeat with another model name)
  python run.py add-cracks --data "B:\\..."  add the crack labels, for --model cracks
  python run.py add-abroad                fetch the Japanese and Czech photos, for --model abroad-start
  python run.py diagnose --model small    show what limits a trained model (validation only)
  python run.py choose                    pick model and threshold on validation images
  python run.py test                      score the locked choice on the test images, once
  python run.py check-indian-roads        after the test: why Indian Roads scored so low
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATASET = REPO / "data" / "pothole_retraining_v2"
CRACKS = REPO / "data" / "pothole_retraining_v2_cracks"  # same split, crack labels added
ABROAD = REPO / "data" / "pothole_retraining_v2_abroad"  # Japan and Czechia, see abroad.py
RUNS = HERE / "runs"
RESULTS = HERE / "results"
OLD_MODEL = REPO / "pothole_detection_pipeline" / "checkpoints" / "best_pothole_model.pt"
OLD_THRESHOLD = 0.15

# small matches the old detector's size, so the comparison shows what better data does.
# batch is for GPUs with 7 GB or more, batch_4gb for smaller ones. Gradients are summed
# to about 64 images per update either way, so the two train alike.
MODELS = {"small": dict(weights="yolov8s.pt", imgsz=640, batch=16, batch_4gb=8),
          "large": dict(weights="yolo11m.pt", imgsz=640, batch=8, batch_4gb=4),
          # Same network as small, but potholes cover 2.25 times as many pixels.
          "sharp": dict(weights="yolov8s.pt", imgsz=960, batch=8, batch_4gb=4),
          # Never sees Indian Roads, so it can be tested on that whole dataset.
          "rdd-only": dict(weights="yolov8s.pt", imgsz=640, batch=16, batch_4gb=8)}
# The automatic setting picks a learning rate of 0.002 for one class, which wiped out much of
# the pretrained start (see README). These are small and rdd-only with a rate ten times lower.
GENTLE = dict(optimizer="AdamW", lr0=0.0002, warmup_bias_lr=0.0)
MODELS["gentle"] = {**MODELS["small"], **GENTLE}
MODELS["rdd-gentle"] = {**MODELS["rdd-only"], **GENTLE}
# The gentle recipe, also taught the cracks labelled in RDD2022. Only its potholes are scored.
MODELS["cracks"] = dict(MODELS["gentle"])
MODELS["rdd-cracks"] = dict(MODELS["rdd-gentle"])
WITH_CRACKS = ("cracks", "rdd-cracks")
# The last recipe: learn potholes on Japanese and Czech photos first, then train like gentle.
MODELS["abroad-start"] = dict(MODELS["gentle"])
START = str(RUNS / "abroad-start" / "weights" / "best.pt")
MODELS["abroad"] = {**MODELS["gentle"], "weights": START}
MODELS["rdd-abroad"] = {**MODELS["rdd-gentle"], "weights": START}
RDD_ONLY = ("rdd-only", "rdd-gentle", "rdd-cracks", "rdd-abroad")
# Repeats with other random starts. They show how much a score moves by luck.
for n in (2, 3):
    MODELS[f"gentle-{n}"] = {**MODELS["gentle"], "seed": n - 1}
    MODELS[f"abroad-{n}"] = {**MODELS["abroad"], "seed": n - 1}
REPEATS = {"gentle": ("gentle-2", "gentle-3"), "abroad": ("abroad-2", "abroad-3")}
PARTNER = {"gentle": "rdd-gentle", "cracks": "rdd-cracks", "abroad": "rdd-abroad"}  # same recipe without Indian Roads


# Fixed on 2026-12-24, before the test was run. small is the default because it is the lightest to
# run; another model replaces it only if validation AP50 rises by at least this much. Models are
# compared in the order of MODELS, so cracks, the last one tried, must beat gentle by that much.
DEFAULT, MIN_GAIN = "small", 0.03
OVERLAPS = (0.6, 0.45, 0.3)  # tried on validation: how much two boxes may overlap


def device():
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def cmd_check(a):
    import sys
    import torch
    import ultralytics
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, ultralytics {ultralytics.__version__}")
    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.ones(8, device=0).sum().item()
        print(f"GPU ready: {torch.cuda.get_device_name(0)}, {gb:.1f} GB")
    else:
        raise SystemExit("No GPU found by torch. Repeat the torch install line in README.md, step 1.")
    print(f"Free disk space: {shutil.disk_usage(REPO).free / 1e9:.0f} GB (about 15 GB is plenty)")


def cmd_prepare(a):
    from prepare import prepare
    prepare(a.data, DATASET, RESULTS, device(), a.ir_class)


def cmd_add_cracks(a):
    from cracks import add_cracks
    add_cracks(a.data, DATASET, CRACKS)


def cmd_add_abroad(a):
    from abroad import add_abroad
    add_abroad(DATASET, ABROAD, device())


def folder(model):
    return CRACKS if model in WITH_CRACKS else ABROAD if model == "abroad-start" else DATASET


def trainer(model):
    if model not in WITH_CRACKS:
        return None  # the standard one
    from pothole_trainer import PotholeTrainer
    return PotholeTrainer


def settings(a):
    """Model settings with a batch size that fits this GPU."""
    import torch
    cfg = dict(MODELS[a.model])
    small_batch = cfg.pop("batch_4gb")
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 7e9:
        cfg["batch"] = small_batch
    if a.batch:
        cfg["batch"] = a.batch
    cfg.setdefault("seed", 0)
    return cfg


def need_data(model):
    if not (DATASET / "manifest.json").exists():
        raise SystemExit("Run the prepare step first.")
    if model in WITH_CRACKS and not (CRACKS / "data.yaml").exists():
        raise SystemExit("Run the add-cracks step first.")
    if model == "abroad-start" and not (ABROAD / "data.yaml").exists():
        raise SystemExit("Run the add-abroad step first.")
    if MODELS[model]["weights"] == START and not (RUNS / "abroad-start" / "FINISHED").exists():
        raise SystemExit("Train abroad-start first.")


def photos(model, split):
    """The photos this model uses, relative to its folder."""
    root = folder(model)
    return sorted(p.relative_to(root).as_posix() for p in (root / "images" / split).glob("*.jpg")
                  if split == "val" or model not in RDD_ONLY or p.name.startswith("rdd_"))


def data_file(model):
    """The training list for this model. The RDD-only models leave the Indian Roads photos out."""
    root = folder(model)
    if model not in RDD_ONLY:
        return str(root / "data.yaml")
    names = photos(model, "train") if model in WITH_CRACKS else [m["image"] for m in items("train", "rdd")]
    (root / "train_rdd.txt").write_text("".join(f"./{n}\n" for n in names))
    path = root / "data_rdd.yaml"
    path.write_text((root / "data.yaml").read_text().replace("train: images/train", "train: train_rdd.txt"))
    return str(path)


class Measured(Exception):
    pass


def cmd_time(a):
    """Train for a few batches, then report speed and memory. Leaves the real run untouched."""
    import tempfile
    import time
    import torch
    from ultralytics import YOLO
    need_data(a.model)
    cfg = settings(a)
    skip, count, marks = 15, 75, []

    def tick(trainer):
        marks.append(time.time())
        if len(marks) == skip + count:
            raise Measured(trainer.batch_size)

    model = YOLO(cfg.pop("weights"))
    model.add_callback("on_train_batch_end", tick)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try:
            model.train(data=data_file(a.model), device=device(), epochs=a.epochs, plots=False,
                        workers=a.workers, project=tmp, name="time", **cfg)
        except Measured as m:
            batch = m.args[0]
        else:
            raise SystemExit("Too few images to measure.")
    speed = count * batch / (marks[-1] - marks[skip - 1])
    n = {s: len(photos(a.model, s)) for s in ("train", "val")}
    # Validation has no backward pass; count each of its images as half a training image.
    epoch = (n["train"] + n["val"] / 2) / speed
    print(f"\nModel {a.model}, batch {batch}, {speed:.1f} images per second")
    print(f"About {epoch / 60:.1f} minutes per epoch, so up to {epoch * a.epochs / 3600:.1f} hours for {a.epochs} epochs.")
    print("It stops earlier if 20 epochs pass without improvement.")
    if torch.cuda.is_available():
        used, total = torch.cuda.max_memory_reserved() / 1e9, torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU memory: {used:.1f} of {total:.1f} GB")
        if used > 0.9 * total:
            print(f"That is too close to the limit. Add --batch {max(1, batch // 2)} to both time and train.")


def used_up():
    """The test of this round was run, so its models are final. second.py has its own test."""
    return (RESULTS / "final_test.json").exists()


def cmd_train(a):
    from ultralytics import YOLO
    need_data(a.model)
    if used_up():
        raise SystemExit("The test has already been used. Ask Claude before training again, "
                         "because tuning after seeing test results makes them unreliable.")
    cfg = settings(a)
    last = RUNS / a.model / "weights" / "last.pt"
    if (RUNS / a.model / "FINISHED").exists():
        raise SystemExit(f"{a.model} is already trained. Delete {RUNS / a.model} to train it again.")
    if last.exists():
        print(f"Continuing the unfinished {a.model} run")
        try:
            YOLO(str(last)).train(resume=True, trainer=trainer(a.model))
        except AssertionError as e:
            if "nothing to resume" not in str(e):
                raise
            print("That run had already reached its last epoch.")
    else:
        YOLO(cfg.pop("weights")).train(
            trainer=trainer(a.model),
            data=data_file(a.model), device=device(), epochs=a.epochs, patience=20,
            deterministic=True, workers=a.workers, project=str(RUNS), name=a.model, exist_ok=True,
            cos_lr=True, close_mosaic=10, plots=True, **cfg)
    (RUNS / a.model / "FINISHED").touch()
    print(f"\n{a.model} is trained.")


def predict(weights, items, imgsz):
    """Run a detector. Every confident or weak box is kept, thresholds are applied later."""
    import numpy as np
    from ultralytics import YOLO

    def xyxy(boxes):
        b = np.array(boxes, float).reshape(-1, 4)
        return np.hstack([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2])

    model, out = YOLO(str(weights)), []
    for i in range(0, len(items), 16):
        chunk = items[i:i + 16]
        res = model.predict([str(DATASET / m["image"]) for m in chunk], imgsz=imgsz, conf=0.001, iou=0.6,
                            classes=[0],  # potholes, also for the models that know cracks
                            max_det=100, device=device(), verbose=False)
        for m, r in zip(chunk, res):
            out.append(dict(image=m["image"], kind=m["kind"], cluster=m["cluster"], truth=xyxy(m["boxes"]),
                            pred=r.boxes.xyxyn.cpu().numpy().astype(float).reshape(-1, 4),
                            conf=r.boxes.conf.cpu().numpy().astype(float)))
        print(f"\r  {Path(weights).name}: {min(i + 16, len(items))}/{len(items)} images", end="", flush=True)
    print()
    return out


def items(split, source):
    return [m for m in json.loads((DATASET / "manifest.json").read_text())
            if m["split"] == split and m["source"] == source]


def save_sheets(pred, th, name):
    """Pictures of the strongest false alarms (red) and the photos with a pothole missed (green)."""
    from prepare import contact_sheet
    red, green = (0, 0, 255), (0, 200, 0)

    def tile(im):
        both = [(im["truth"], green), (im["pred"][im["conf"] >= th], red)]
        boxes = [([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]], col)
                 for group, col in both for b in group]
        return DATASET / im["image"], boxes, Path(im["image"]).stem

    alarms = sorted((im for im in pred if not len(im["truth"]) and (im["conf"] >= th).any()),
                    key=lambda im: -im["conf"].max())
    missed = [im for im in pred if len(im["truth"]) and not (im["conf"] >= th).any()]
    contact_sheet([tile(im) for im in alarms[:30]], RESULTS / name.format("false_alarms"))
    contact_sheet([tile(im) for im in missed[:30]], RESULTS / name.format("missed"))


def cmd_diagnose(a):
    """Separate the possible reasons for a low score. Uses training and validation photos only."""
    import random
    import metrics as M
    cfg = MODELS[a.model]
    if not (RUNS / a.model / "FINISHED").exists():
        raise SystemExit(f"{a.model} is not trained yet.")
    weights = RUNS / a.model / "weights" / "best.pt"
    val = items("val", "rdd")
    pred = predict(weights, val, cfg["imgsz"])
    th = M.choose_thresholds(pred)["balanced"]
    main_ = M.evaluate(pred, th)
    only = [im for im in pred if len(im["truth"])]

    # Same mix of photos from training and validation, so the two scores can be compared.
    rng = random.Random(0)
    train = items("train", "rdd")
    pick = lambda pool, has, n: rng.sample([m for m in pool if bool(m["boxes"]) == has], n)
    n_pos = min(sum(bool(m["boxes"]) for m in p) for p in (val, train))
    n_neg = min(2 * n_pos, *(sum(not m["boxes"] for m in p) for p in (val, train)))
    seen = predict(weights, pick(train, True, n_pos) + pick(train, False, n_neg), cfg["imgsz"])
    chosen = {m["image"] for m in pick(val, True, n_pos) + pick(val, False, n_neg)}
    ap = lambda ims, iou=0.5: M.evaluate(ims, th, iou, resamples=1)["ap"]

    out = dict(model=a.model, imgsz=cfg["imgsz"], threshold=th, validation=main_,
               ap50_seen_training_photos=ap(seen), ap50_validation_same_mix=ap([m for m in pred if m["image"] in chosen]),
               ap50_pothole_photos_only=ap(only), ap_at_loose_match_iou_30=ap(pred, 0.3),
               recall_by_size=M.recall_by_size(pred, th), false_alarms=M.false_alarms_by_kind(pred, th),
               ap50_by_test_size={str(cfg["imgsz"]): main_["ap"]})
    for size in (640, 800, 960):
        if size != cfg["imgsz"]:
            out["ap50_by_test_size"][str(size)] = ap(predict(weights, val, size))
    save(RESULTS / f"diagnose_{a.model}.json", out)
    save_sheets(pred, th, f"val_{{}}_{a.model}.jpg")

    lo, hi = main_["ci95"]["ap"]
    print(f"\nModel {a.model}, {len(val)} RDD2022 validation photos, threshold {th}")
    print(f"  AP50 {main_['ap']} (95% interval {lo} to {hi}), precision {main_['precision']}, "
          f"recall {main_['recall']}, F1 {main_['f1']}")
    print(f"  AP50 on photos it trained on: {out['ap50_seen_training_photos']}, "
          f"on the same mix of new photos: {out['ap50_validation_same_mix']}")
    print(f"  AP50 on pothole photos only: {out['ap50_pothole_photos_only']}")
    print(f"  AP with a loose match (IoU 0.3): {out['ap_at_loose_match_iou_30']}")
    print("  Recall by pothole size:", ", ".join(f"{k}: {v['recall']} ({v['potholes']} potholes)" for k, v in out["recall_by_size"].items()))
    print("  Photos with a false alarm:", ", ".join(f"{k}: {v['with_false_alarm']} of {v['images']}" for k, v in out["false_alarms"].items()))
    print("  AP50 when shown larger photos:", ", ".join(f"{k}: {v}" for k, v in out["ap50_by_test_size"].items()))
    print(f"\nPlease send Claude this text and val_missed_{a.model}.jpg and val_false_alarms_{a.model}.jpg from {RESULTS}")


def pick_model(ap):
    """ap: validation AP50 of the finished models, in the order they were tried."""
    best = DEFAULT if DEFAULT in ap else next(iter(ap))
    for name in ap:
        if round(ap[name] - ap[best], 4) >= MIN_GAIN:
            best = name
    return best


def average(runs, scores, key="ap"):
    return round(sum(scores[r]["validation"][key] for r in runs) / len(runs), 4)


def judge_abroad(best, scores):
    """The rule for the last recipe: compare averages of three runs. Returns (chosen, note)."""
    ours, theirs = [(m, *REPEATS.get(m, ())) for m in ("abroad", best)]
    if not any(r in scores for r in ours):
        return best, None
    missing = [r for r in (*theirs, *ours) if r not in scores]
    if missing:
        raise SystemExit(f"\nNo choice yet. These runs are still missing: {', '.join(missing)}")
    new, old = average(ours, scores), average(theirs, scores)
    note = f"Average validation AP50 over three runs: {best} {old}, abroad {new}. abroad needs at least {old + MIN_GAIN:.4f}."
    return ("abroad" if round(new - old, 4) >= MIN_GAIN else best), note


def cmd_choose(a):
    from metrics import choose_thresholds, evaluate, merge_doubles
    if (RESULTS / "final_test.json").exists():
        raise SystemExit("The test has already been used, so the choice is locked.")
    val, scores = items("val", "rdd"), {}
    for name, cfg in MODELS.items():
        if name == "abroad-start" or not (RUNS / name / "FINISHED").exists():
            continue
        weights = RUNS / name / "weights" / "best.pt"
        raw = predict(weights, val, cfg["imgsz"])
        overlap = max(OVERLAPS, key=lambda o: evaluate(merge_doubles(raw, o), 0.5, resamples=1)["ap"])
        pred = merge_doubles(raw, overlap)
        th = choose_thresholds(pred)
        scores[name] = dict(overlap=overlap, weights=str(weights.relative_to(HERE)), sha256=sha(weights), imgsz=cfg["imgsz"],
                            thresholds=th, validation=evaluate(pred, th["balanced"]))
        v = scores[name]["validation"]
        print(f"  {name}: AP50 {v['ap']} (95% interval {v['ci95']['ap'][0]} to {v['ci95']['ap'][1]}), best F1 {v['f1']} at threshold {th['balanced']}, overlap {overlap}")
    if not scores:
        raise SystemExit("No finished training run found.")
    # The RDD-only models are there for the Indian Roads test, not for the main result.
    # Repeats are never candidates themselves, or the luckiest run would win.
    repeats = {r for rs in REPEATS.values() for r in rs}
    ap = {n: s["validation"]["ap"] for n, s in scores.items() if n not in RDD_ONLY and n not in repeats and n != "abroad"}
    if not ap:
        raise SystemExit("Train the small model first.")
    best, note = judge_abroad(pick_model(ap), scores)
    if note:
        print(f"\n{note}")
    rule = f"start from {DEFAULT}; each later model replaces the current one only if its validation AP50 is at least {MIN_GAIN} higher. abroad is compared by the average of three runs"
    save(RESULTS / "choice.json", dict(chosen=best, rule=rule, note=note, candidates=scores))
    partner = PARTNER.get(best, "rdd-only")
    step = "test" if partner in scores else f"train --model {partner}, then choose again"
    print(f"\nChosen: {best}. Next: python run.py {step}")


def cmd_test(a):
    import metrics as M
    from lookalikes import embed
    from places import related
    final = RESULTS / "final_test.json"
    if final.exists():
        raise SystemExit(f"The test was already run. The results are in {final}")
    choice = json.loads((RESULTS / "choice.json").read_text())
    c = choice["candidates"][choice["chosen"]]
    report = dict(model=choice["chosen"], sha256=c["sha256"], thresholds=c["thresholds"],
                  threshold_source="chosen on RDD2022 validation images", when=datetime.now().isoformat("T", "minutes"))
    sheets = {}
    runs = (choice["chosen"], *REPEATS.get(choice["chosen"], ()))
    missing = [r for r in runs if r not in choice["candidates"]]
    if missing:
        raise SystemExit(f"Train {' and '.join(missing)} and run choose again first. The test reports the average of the runs.")
    # Indian Roads bursts could not be separated cleanly, so its own test part is not used.
    # The rdd-only model has seen none of that dataset, which makes all of it a fair test.
    partner = PARTNER.get(choice["chosen"], "rdd-only")  # same training recipe
    jobs = [("rdd", c, items("test", "rdd"))]
    if partner in choice["candidates"]:
        jobs.append(("ir", choice["candidates"][partner], items("train", "ir") + items("test", "ir")))
    else:
        raise SystemExit(f"Train the {partner} model and run choose again first. "
                         "It is needed for the Indian Roads test.")
    for source, c, todo in jobs:
        weights = HERE / c["weights"]
        if sha(weights) != c["sha256"]:
            raise SystemExit("A model file changed after choose. Run choose again.")
        pred = M.merge_doubles(predict(weights, todo, c["imgsz"]), c["overlap"])
        paths = [DATASET / m["image"] for m in todo]
        for im, g in zip(pred, related(paths, embed(paths, "yolov8s.pt", device()))):
            im["cluster"] = g
        th = c["thresholds"]["balanced"]
        report[source] = dict(model=choice["chosen"] if source == "rdd" else partner, threshold=th, balanced=M.evaluate(pred, th), low_alarm=M.evaluate(pred, c["thresholds"]["low_alarm"]),
                              ap50_95=M.ap50_95(pred), ap30=M.evaluate(pred, th, 0.3, resamples=1)["ap"], false_alarms=M.false_alarms_by_kind(pred, th),
                              recall_by_size=M.recall_by_size(pred, th))
        report[source]["independent_places"] = len({im["cluster"] for im in pred})
        sheets[source] = pred
        if source == "rdd":
            report["rdd_runs"] = {runs[0]: report["rdd"]["balanced"]}
            for name in runs[1:]:
                r = choice["candidates"][name]
                if sha(HERE / r["weights"]) != r["sha256"]:
                    raise SystemExit("A model file changed after choose. Run choose again.")
                again = M.merge_doubles(predict(HERE / r["weights"], todo, r["imgsz"]), r["overlap"])
                for im, first in zip(again, pred):
                    im["cluster"] = first["cluster"]
                report["rdd_runs"][name] = M.evaluate(again, r["thresholds"]["balanced"])
        if source == "rdd" and OLD_MODEL.exists():
            old = predict(OLD_MODEL, todo, 640)
            for im, new in zip(old, pred):
                im["cluster"] = new["cluster"]
            report["old_model_on_rdd"] = dict(
                warning="The old model's training list is lost, so it probably trained on some of these images. "
                        "Its scores here are likely too high. Do not present this as a fair comparison.",
                at_its_own_threshold=M.evaluate(old, OLD_THRESHOLD))
    save(final, report)

    for source, pred in sheets.items():
        save_sheets(pred, report[source]["threshold"], f"test_{{}}_{source}.jpg")
    write_summary(report)
    print((RESULTS / "final_test.md").read_text())


def cmd_check_indian_roads(a):
    import sys
    from indian_roads_check import check
    if not (RESULTS / "final_test.json").exists():
        raise SystemExit("This check is for after the final test.")
    check(sys.modules[__name__])


def run_table(runs, names):
    """The same recipe trained with different random starts, on the RDD2022 test photos."""
    if len(runs) < 2:
        return []
    lines = ["RDD2022 test, one column per random start:", "",
             "| Metric | " + " | ".join(runs) + " | Average (lowest to highest) |", "|---" * (len(runs) + 2) + "|"]
    for k, label in names.items():
        v = [m[k] for m in runs.values()]
        if None not in v:
            lines.append(f"| {label} | " + " | ".join(f"{x:.3f}" for x in v)
                         + f" | {sum(v) / len(v):.3f} ({min(v):.3f} to {max(v):.3f}) |")
    return lines + [""]


def write_summary(r):
    names = dict(precision="Precision", recall="Recall", f1="F1", ap="AP50", image_accuracy="Image accuracy",
                 image_balanced_accuracy="Image balanced accuracy", image_recall="Pothole images caught",
                 false_alarm_rate="False alarm rate on pothole-free images")
    cols = [(f"{r['rdd']['model']} model, RDD2022 India test", r["rdd"]["balanced"]),
            (f"{r['ir']['model']} model, Indian Roads (unseen dataset)", r["ir"]["balanced"])]
    if "old_model_on_rdd" in r:
        cols.append(("Old, RDD2022 India (likely too high)", r["old_model_on_rdd"]["at_its_own_threshold"]))

    def cell(m, k):
        return "n/a" if m[k] is None else f"{m[k]:.3f} ({m['ci95'][k][0]:.3f} to {m['ci95'][k][1]:.3f})"

    lines = [f"# Test results: {r['model']} model", "",
             f"Thresholds {r['rdd']['threshold']} (RDD2022) and {r['ir']['threshold']} (Indian Roads), "
             f"{r['threshold_source']}. Boxes match at IoU 0.5. "
             "Brackets are 95% bootstrap intervals.", "",
             "| Metric | " + " | ".join(n for n, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    lines += [f"| {label} | " + " | ".join(cell(m, k) for _, m in cols) + " |" for k, label in names.items()]
    lines += [f"| Test images | " + " | ".join(str(m["images"]) for _, m in cols) + " |",
              f"| True potholes | " + " | ".join(str(m["true_potholes"]) for _, m in cols) + " |", "",
              *run_table(r["rdd_runs"], names),
              f"AP with a loose match (IoU 0.3): {r['rdd']['ap30']} (RDD2022), {r['ir']['ap30']} (Indian Roads). "
              f"AP50-95: {r['rdd']['ap50_95']} and {r['ir']['ap50_95']}.", "", "False alarms by image type:", ""]
    for src in ("rdd", "ir"):
        lines += [f"- {src}, {k}: {v['with_false_alarm']} of {v['images']}" for k, v in r[src]["false_alarms"].items()]
    (RESULTS / "final_test.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("check")
    q = s.add_parser("prepare")
    q.add_argument("--data", required=True, help="the folder that holds dashcam_data")
    q.add_argument("--ir-class", type=int, help="Indian Roads pothole class, only if the script asks for it")
    q = s.add_parser("add-cracks")
    q.add_argument("--data", required=True, help="the same folder as for prepare")
    s.add_parser("add-abroad")
    for name in ("time", "train"):
        q = s.add_parser(name)
        q.add_argument("--model", choices=MODELS, required=True)
        q.add_argument("--epochs", type=int, default=80)
        q.add_argument("--batch", type=int, help="use a smaller number if the GPU runs out of memory")
        q.add_argument("--workers", type=int, default=2, help="use 0 if Windows reports a paging file error")
    q = s.add_parser("diagnose")
    q.add_argument("--model", choices=MODELS, required=True)
    s.add_parser("choose")
    s.add_parser("test")
    s.add_parser("check-indian-roads")
    a = p.parse_args()
    globals()["cmd_" + a.cmd.replace("-", "_")](a)


if __name__ == "__main__":
    main()
