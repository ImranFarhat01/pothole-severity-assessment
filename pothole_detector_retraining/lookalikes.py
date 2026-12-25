"""Tell whether two photos show the same place.

1. A YOLO backbone lists the most similar images for each image (see places.py).
2. ORB keypoints confirm a pair only if many points line up under one geometric
   transform. Points that stay at the same pixel are ignored, since a dashboard
   or a watermark matches between unrelated photos.
A small thumbnail comparison catches exact and re-saved copies.
"""
import cv2
import numpy as np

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


def compare(a, b):
    """Evidence that two described images show the same place.

    corr: thumbnail correlation. inliers: keypoints that agree on one homography and
    changed position. The homography must be plausible for a camera that moved a little:
    no mirror image, no extreme zoom, and support from more than one tiny patch.
    """
    out = dict(corr=round(float(a[0] @ b[0]), 4), inliers=0)
    if a[2] is None or b[2] is None or len(a[1]) < 10 or len(b[1]) < 10:
        return out
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a[2], b[2], k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_INLIERS:
        return out
    pa = np.float32([a[1][m.queryIdx] for m in good])
    pb = np.float32([b[1][m.trainIdx] for m in good])
    moved = np.linalg.norm(pa - pb, axis=1) > 3
    if moved.sum() < MIN_INLIERS:
        return out
    cv2.setRNGSeed(0)
    H, mask = cv2.findHomography(pa[moved], pb[moved], cv2.RANSAC, 5.0, maxIters=1000)
    if H is None:
        return out
    pts = pa[moved][mask.ravel() == 1]
    zoom = float(np.linalg.det(H[:2, :2]))
    if len(pts) >= 3 and 0.1 < zoom < 10 and cv2.contourArea(cv2.convexHull(pts)) > 0.01 * SIZE ** 2:
        out["inliers"] = len(pts)
    return out


def matches(e, strength=MIN_INLIERS):
    return e["corr"] >= COPY_CORRELATION or e["inliers"] >= strength


def same_place(a, b):
    return matches(compare(a, b))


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
