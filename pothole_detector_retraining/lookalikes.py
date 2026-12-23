"""Find photos of the same place, so they cannot sit in both train and test.

1. A YOLO backbone lists the most similar images for each held-out image.
2. ORB keypoints confirm a pair only if many points line up under one geometric
   transform. Points that stay at the same pixel are ignored, since a dashboard
   or a watermark matches between unrelated photos.
A small thumbnail comparison catches exact and re-saved copies.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

NEIGHBOURS = 20
MIN_INLIERS = 25
COPY_CORRELATION = 0.98
SIZE = 640


def _load(path):
    data = np.fromfile(str(path), dtype=np.uint8)  # works with any Windows path
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    scale = SIZE / max(img.shape)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def describe(path):
    """Return (thumbnail vector, keypoint positions, ORB descriptors)."""
    img = _load(path)
    t = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    t /= np.linalg.norm(t) + 1e-6
    kp, des = cv2.ORB_create(nfeatures=1000, fastThreshold=10).detectAndCompute(img, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return t, pts, des


def same_place(a, b):
    if float(a[0] @ b[0]) >= COPY_CORRELATION:
        return True
    if a[2] is None or b[2] is None or len(a[1]) < 10 or len(b[1]) < 10:
        return False
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a[2], b[2], k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_INLIERS:
        return False
    pa = np.float32([a[1][m.queryIdx] for m in good])
    pb = np.float32([b[1][m.trainIdx] for m in good])
    moved = np.linalg.norm(pa - pb, axis=1) > 3
    if moved.sum() < MIN_INLIERS:
        return False
    cv2.setRNGSeed(0)
    H, inliers = cv2.findHomography(pa[moved], pb[moved], cv2.RANSAC, 5.0)
    return H is not None and int(inliers.sum()) >= MIN_INLIERS


def embed(paths, weights, device, batch=64):
    import torch
    from ultralytics import YOLO

    model, out = YOLO(weights), []
    for i in range(0, len(paths), batch):
        chunk = [str(p) for p in paths[i:i + batch]]
        out += [v.float().cpu() for v in model.embed(chunk, imgsz=320, device=device, verbose=False)]
        print(f"\r  comparing images: {min(i + batch, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    v = torch.stack(out).numpy()
    v -= v.mean(0)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


def find_leaks(paths, splits, vectors, threads=8):
    """Return {index to drop: index it duplicates}. Test images are never dropped.

    Train images are checked against val and test; val images against test.
    """
    splits = np.array(splits)
    with ThreadPoolExecutor(threads) as pool:
        desc = list(pool.map(describe, paths))
        thumbs = np.stack([d[0] for d in desc])
        candidates = set()
        for held, others in (("test", ("train", "val")), ("val", ("train",))):
            q, pool_idx = np.where(splits == held)[0], np.where(np.isin(splits, others))[0]
            if not len(q) or not len(pool_idx):
                continue
            k = min(NEIGHBOURS, len(pool_idx))
            for feats in (vectors, thumbs):
                sim = feats[q] @ feats[pool_idx].T
                near = np.argpartition(-sim, k - 1, axis=1)[:, :k]
                candidates |= {(int(pool_idx[j]), int(q[i])) for i, row in enumerate(near) for j in row}
        candidates = sorted(candidates)
        print(f"  checking {len(candidates)} similar pairs for the same place")
        hits = pool.map(lambda c: same_place(desc[c[0]], desc[c[1]]), candidates)
        leaks = {}
        for (drop, keep), hit in zip(candidates, hits):
            if hit:
                leaks.setdefault(drop, keep)
    return leaks
