"""
Does the car move more over deeper potholes?

    python depth_validation/card_motion_check.py

Uses the car positions that download_card.py already fetched and the potholes in
results/card_potholes.csv. The positions come 300 times a second, but they are
smoothed, so only movement below about 10 Hz is real. That covers the body of the
car, not the sharp hit at the wheel.

A pothole counts as hit when its laser outline overlaps the path of a tyre by 5 cm
or more. This rule was set before looking at the movement.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import mannwhitneyu, rankdata, spearmanr

from card_data import DATA_DIR, REGION, pose_matrix

RESULTS = Path(__file__).resolve().parent / "results"
CENTRE_M = 0.083                 # Car centre line, left of the position sensor
TYRE_M = (0.68, 0.95)            # Assumed tyre path from the centre line
FRONT_M, REAR_M = 1.6, -1.26     # Axles ahead of the position sensor
MIN_OVERLAP_M = 0.05
BAND_HZ = (1, 10)


def rms(signal, start, stop):
    return float(np.sqrt(np.mean(signal[max(0, int(start)):int(stop)] ** 2)))


def tyre_overlap(offset, width):
    """Metres of the pothole's width that lie in a tyre's path. Negative for a miss."""
    return min(abs(offset) + width / 2, TYRE_M[1]) - max(abs(offset) - width / 2, TYRE_M[0])


class Drive:
    """Position, speed and body movement of the car on one road."""

    def __init__(self, path):
        poses = json.loads(Path(path).read_text(encoding="utf-8"))["trajectory_poses"]
        time = np.array([p[0] for p in poses], dtype=float) / 1e6
        self.matrices = np.array([pose_matrix(p[1]) for p in poses])
        self.position = self.matrices[:, :3, 3]
        self.rate = 1 / np.median(np.diff(time))
        velocity = np.gradient(self.position, time, axis=0)
        self.speed = np.linalg.norm(velocity[:, :2], axis=1)
        band = butter(2, np.array(BAND_HZ) / (self.rate / 2), "band")
        self.bounce = filtfilt(*band, np.gradient(velocity[:, 2], time))
        side_tilt = np.arcsin(np.clip(self.matrices[:, 2, 0], -1, 1))
        self.roll = filtfilt(*band, np.gradient(side_tilt, time))
        step = int(0.4 * self.rate)
        starts = [i for i in range(step, len(time) - 2 * step, step) if self.speed[i] > 1.5]
        self.usual = np.array([(self.speed[i], *self.movement(i, 0.6)) for i in starts])

    def movement(self, i, seconds):
        start, stop = i - 0.2 * self.rate, i + seconds * self.rate
        return rms(self.bounce, start, stop), rms(self.roll, start, stop)

    def pass_over(self, pothole):
        """One row about driving past a pothole, or None if the car never reached it."""
        offset = pothole[["world_x", "world_y", "world_z"]].to_numpy(dtype=float) - self.position
        near = np.where(np.linalg.norm(offset[:, :2], axis=1) < 6)[0]
        if len(near) == 0:
            return None
        local = np.einsum("nji,nj->ni", self.matrices[near, :3, :3], offset[near])   # x left, y backwards
        front, rear = (int(np.argmin(np.abs(-local[:, 1] - axle))) for axle in (FRONT_M, REAR_M))
        if abs(-local[front, 1] - FRONT_M) > 0.1:
            return None
        i, speed = near[front], self.speed[near[front]]
        bounce, roll = self.movement(i, 0.5 + (FRONT_M - REAR_M) / max(speed, 1.5))
        similar = self.usual[np.abs(self.usual[:, 0] - speed) < max(1, 0.25 * speed)]
        short_bounce, short_roll = self.movement(i, 0.6)
        return {
            "road": pothole["road"], "pothole": int(pothole["pothole"]),
            "depth_laser_cm": pothole["depth_laser_cm"], "speed_kmh": speed * 3.6,
            "overlap_m": max(tyre_overlap(local[k, 0] - CENTRE_M, pothole["width_laser_m"]) for k in (front, rear)),
            "bounce": bounce, "roll": roll,
            "bounce_rank": np.mean(similar[:, 1] < short_bounce), "roll_rank": np.mean(similar[:, 2] < short_roll),
        }


def follows_depth(hits, column):
    """Rank correlation with depth, plain and with speed taken out."""
    move, depth, speed = (rankdata(hits[c]) for c in (column, "depth_laser_cm", "speed_kmh"))
    rest = [v - np.polyval(np.polyfit(speed, v, 1), speed) for v in (move, depth)]
    test = spearmanr(hits[column], hits["depth_laser_cm"])
    return {"rank_correlation": round(float(test[0]), 2), "p": round(float(test[1]), 2),
            "speed_removed": round(float(np.corrcoef(*rest)[0, 1]), 2)}


def main():
    parser = argparse.ArgumentParser(description="Compare the car's movement with measured pothole depth.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    rows = []
    for road, potholes in pd.read_csv(RESULTS / "card_potholes.csv").groupby("road"):
        drive = Drive(next((args.data_dir / REGION / road / "export").glob("*trajectory*.json")))
        rows += [drive.pass_over(p) for _, p in potholes.iterrows()]
    table = pd.DataFrame([r for r in rows if r is not None])
    hits, misses = table[table["overlap_m"] >= MIN_OVERLAP_M], table[table["overlap_m"] < 0]
    street = hits[hits["road"] != "germany_5_sw"]
    summary = {"potholes": len(rows), "hit_by_a_wheel": len(hits), "clear_misses": len(misses)}
    for column in ("bounce", "roll"):
        rank = f"{column}_rank"
        summary[column] = {
            "stronger_than_usual_road_hit": round(float(hits[rank].median()), 2),
            "stronger_than_usual_road_missed": round(float(misses[rank].median()), 2),
            "p_hit_against_missed": round(float(mannwhitneyu(hits[rank], misses[rank]).pvalue), 4),
            "with_depth": follows_depth(hits, column),
            "with_depth_without_car_park": {"potholes": len(street), **follows_depth(street, column)},
        }
    table.round(4).to_csv(RESULTS / "card_motion.csv", index=False)
    text = json.dumps(summary, indent=2)
    (RESULTS / "card_motion_check.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
