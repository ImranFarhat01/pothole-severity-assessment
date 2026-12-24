"""Detection metrics written out in full, so every number in the paper can be traced.

Each image is a dict: truth (n x 4 boxes, xyxy), pred (m x 4), conf (m), kind, cluster.
"""
import numpy as np


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-12)


def match(image, iou):
    """Most confident first, each prediction takes the best free true box. True where it is a hit."""
    order = np.argsort(-image["conf"], kind="stable")
    hits = np.zeros(len(order), bool)
    if len(image["truth"]) and len(order):
        m = iou_matrix(image["pred"], image["truth"])
        for i in order:
            j = int(np.argmax(m[i]))
            if m[i, j] >= iou:
                hits[i] = True
                m[:, j] = -1
    return hits


def merge_doubles(images, iou):
    """Drop a box that overlaps a more confident one by more than iou (non-maximum suppression)."""
    out = []
    for im in images:
        m, keep = iou_matrix(im["pred"], im["pred"]), []
        for i in np.argsort(-im["conf"], kind="stable"):
            if all(m[i, j] <= iou for j in keep):
                keep.append(i)
        out.append({**im, "pred": im["pred"][keep], "conf": im["conf"][keep]})
    return out


def average_precision(conf, hit, n_truth, weight=None):
    """Area under the precision-recall curve (all points, precision made non-increasing)."""
    if n_truth == 0:
        return float("nan")
    order = np.argsort(-conf, kind="stable")
    w = np.ones(len(conf)) if weight is None else weight[order]
    tp = np.cumsum(w * hit[order])
    fp = np.cumsum(w * ~hit[order])
    recall = np.concatenate([[0], tp / n_truth])
    precision = np.concatenate([[1], tp / np.maximum(tp + fp, 1e-12)])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision[1:]))


def ratio(a, b):
    return float(a / b) if b else float("nan")


def prf(tp, fp, fn):
    return dict(precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn))


def table(images, iou=0.5):
    """Flatten all predictions into arrays for fast threshold sweeps."""
    hits = [match(im, iou) for im in images]
    return dict(conf=np.concatenate([im["conf"] for im in images] or [np.zeros(0)]),
                hit=np.concatenate(hits or [np.zeros(0, bool)]),
                owner=np.concatenate([np.full(len(im["conf"]), i) for i, im in enumerate(images)]
                                     or [np.zeros(0, int)]).astype(int),
                n_truth=np.array([len(im["truth"]) for im in images]))


def choose_thresholds(images, iou=0.5, max_false_alarm=0.05):
    """Pick operating points. Call this with validation images only.

    balanced: best F1.
    low_alarm: lowest threshold that keeps false alarms on pothole-free images at or
    under max_false_alarm.
    """
    t = table(images, iou)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    n = t["n_truth"].sum()
    f1 = []
    for g in grid:
        k = t["conf"] >= g
        tp = t["hit"][k].sum()
        f1.append(prf(tp, k.sum() - tp, n - tp)["f1"])
    free = np.array([len(im["truth"]) == 0 for im in images])
    top = np.array([im["conf"].max() if len(im["conf"]) else 0 for im in images])[free]
    quiet = [g for g in grid if len(top) and (top >= g).mean() <= max_false_alarm]
    return dict(balanced=float(grid[int(np.nanargmax(f1))]),
                low_alarm=float(quiet[0]) if quiet else float(grid[-1]))


def evaluate(images, threshold, iou=0.5, resamples=1000, seed=0):
    """All metrics at one fixed threshold, with 95% bootstrap intervals over clusters."""
    t = table(images, iou)
    n = len(images)
    k = t["conf"] >= threshold
    tp = np.bincount(t["owner"][k & t["hit"]], minlength=n)
    fp = np.bincount(t["owner"][k & ~t["hit"]], minlength=n)
    truth = t["n_truth"]
    has = truth > 0
    fired = (tp + fp) > 0

    def summary(w, with_ap=True):
        TP, FP, N = (w * tp).sum(), (w * fp).sum(), (w * truth).sum()
        sens, spec = ratio(w[has & fired].sum(), w[has].sum()), ratio(w[~has & ~fired].sum(), w[~has].sum())
        out = prf(TP, FP, N - TP)
        if with_ap:
            out["ap"] = average_precision(t["conf"], t["hit"], N, w[t["owner"]])
        out.update(image_recall=sens, false_alarm_rate=1 - spec,
                   image_accuracy=ratio(w[has == fired].sum(), w.sum()), image_balanced_accuracy=(sens + spec) / 2)
        return out

    point = summary(np.ones(n))
    ids, member = np.unique([im["cluster"] for im in images], return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = [summary(np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[member].astype(float))
             for _ in range(resamples)]
    ci = {}
    for key in point:
        vals = np.array([d[key] for d in draws])
        vals = vals[~np.isnan(vals)]
        ci[key] = [round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])] if len(vals) else None
    return dict(images=n, images_with_potholes=int(has.sum()), true_potholes=int(truth.sum()),
                threshold=threshold, match_iou=iou, true_positives=int(tp.sum()), false_positives=int(fp.sum()),
                missed=int(truth.sum() - tp.sum()),
                **{key: None if np.isnan(v) else round(v, 4) for key, v in point.items()}, ci95=ci)


def false_alarms_by_kind(images, threshold):
    out = {}
    for kind in sorted({im["kind"] for im in images if not len(im["truth"])}):
        fired = [bool((im["conf"] >= threshold).any()) for im in images if im["kind"] == kind]
        out[kind] = dict(images=len(fired), with_false_alarm=sum(fired), rate=round(sum(fired) / len(fired), 4))
    return out


def ap50_95(images):
    vals = []
    for iou in np.arange(0.5, 0.96, 0.05):
        t = table(images, iou)
        vals.append(average_precision(t["conf"], t["hit"], t["n_truth"].sum()))
    return round(float(np.mean(vals)), 4)


def recall_by_size(images, threshold, iou=0.5):
    """Recall for small, medium and large potholes, by share of the image area."""
    bins = {"under 0.5% of image": (0, 0.005), "0.5% to 2%": (0.005, 0.02), "over 2%": (0.02, 1.01)}
    found = {b: [0, 0] for b in bins}
    for im in images:
        if not len(im["truth"]):
            continue
        k = im["conf"] >= threshold
        sub = dict(truth=im["truth"], pred=im["pred"][k], conf=im["conf"][k])
        m = iou_matrix(sub["pred"], sub["truth"])
        taken = np.zeros(len(sub["truth"]), bool)
        for i in np.argsort(-sub["conf"], kind="stable"):
            free = np.where(taken, -1, m[i])
            j = int(np.argmax(free))
            taken[j] |= free[j] >= iou
        area = np.prod(im["truth"][:, 2:] - im["truth"][:, :2], axis=1)
        for a, hit in zip(area, taken):
            b = next(b for b, (lo, hi) in bins.items() if lo <= a < hi)
            found[b][0] += hit
            found[b][1] += 1
    return {b: dict(potholes=n, recall=round(h / n, 4) if n else None) for b, (h, n) in found.items()}
