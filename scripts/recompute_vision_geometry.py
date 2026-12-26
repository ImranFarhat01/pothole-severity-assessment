"""
Recompute pothole geometry for every labelled box with the corrected camera model.

Reads  data/processed/features/vision_engineered_geometry.csv (kept unchanged,
       because the published fusion models were trained on it)
Writes data/processed/features/vision_geometry_corrected.csv

The images are not in the repository, so the image shape cannot be read back.
The RDD2022 India labels (92% of boxes) fit a 720 x 720 pixel grid. The other
boxes are treated as square too, which their label grid is consistent with but
does not prove. The `image_shape_known` column marks the difference.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from road_geometry import box_geometry, depth_prior_cm, severity_tier

FEATURES = ROOT / "data" / "processed" / "features"
COLUMNS = ["dist_z_m", "phys_width_m", "phys_length_m", "est_depth_cm", "severity_tier"]


def recompute(old):
    rows, dropped = [], 0
    for r in old.itertuples(index=False):
        g = box_geometry(r.norm_cy, r.norm_w, r.norm_h, 1, 1)
        if g is None:
            dropped += 1
            continue
        depth = depth_prior_cm(g.width_m, g.length_m)
        area = g.width_m * g.length_m * np.pi / 4 * 1e4
        rows.append({
            "source_file": r.source_file, "class_id": r.class_id,
            "norm_cx": r.norm_cx, "norm_cy": r.norm_cy,
            "norm_w": r.norm_w, "norm_h": r.norm_h,
            "dist_z_m": g.distance_m,
            "phys_width_m": g.width_m, "phys_length_m": g.length_m,
            "slenderness": g.width_m / g.length_m,
            "area_cm2": area,
            "est_depth_cm": depth,
            "volume_cm3": 0.5 * area * depth,
            "severity_tier": severity_tier(depth),
            "geometry_reliable": g.reliable,
            "image_shape_known": r.source_file.startswith("India"),
        })
    return pd.DataFrame(rows), dropped


def main():
    old = pd.read_csv(FEATURES / "vision_engineered_geometry.csv")
    new, dropped = recompute(old)
    out = FEATURES / "vision_geometry_corrected.csv"
    new.to_csv(out, index=False, float_format="%.6g")

    print(f"{len(old)} boxes in, {dropped} above the horizon, {len(new)} written to {out}")
    print(f"{(~new.geometry_reliable).sum()} boxes have a far edge beyond the usable range")
    print(pd.DataFrame({"old": old[COLUMNS[:-1]].median(), "new": new[COLUMNS[:-1]].median()}).round(2))
    print("old tiers", old.severity_tier.value_counts().sort_index().to_dict())
    print("new tiers", new.severity_tier.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
