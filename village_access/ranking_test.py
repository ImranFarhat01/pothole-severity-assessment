"""Do camera errors change which village road is repaired first? Rules: PLAN.md.

Potholes are SIMULATED on real roads. Their size errors are real (CARD, laser against camera).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
CARD = HERE.parent / "depth_validation" / "results" / "card_potholes.csv"
TOP = 5
RECALL, PRECISION, RECALL_HIGH = 0.378, 0.463, 0.771
HEIGHT_ERROR = 0.10
CASES = [(mean, shape) for mean in (1, 5, 20) for shape in (0.5, 2.0)]
METHODS = ["size error", "size and height error", "camera (primary)", "camera, fewer misses",
           "wrong map only", "people only", "damage only", "count x people"]


def load():
    roads = pd.read_csv(HERE / "results" / "candidate_roads.csv")
    card = pd.read_csv(CARD)
    size = np.column_stack([card.width_laser_m * card.length_laser_m,
                            card.width_measured_m * card.length_measured_m])
    return roads, size, pd.factorize(card.road)[0]


def blocks_as_grid(block):
    """Row per block, column per road, padded with -1."""
    code = pd.factorize(block)[0]
    place = pd.Series(code).groupby(code).cumcount().to_numpy()
    grid = np.full((code.max() + 1, place.max() + 1), -1)
    grid[code, place] = np.arange(len(code))
    return grid


def pick(score, grid, rng):
    """The TOP roads of each block. Equal scores are split at random."""
    padded = np.where(grid >= 0, score[grid], -np.inf)
    order = np.lexsort((rng.random(grid.shape), -padded), axis=1)[:, :TOP]
    return np.take_along_axis(grid, order, axis=1)


def compare(need, score, grid, rng):
    """Same top 5 and need missed, per block. NaN where no road in the block needs repair."""
    best, chosen = pick(need, grid, rng), pick(score, grid, rng)
    same = (best[:, :, None] == chosen[:, None, :]).any(2).mean(1)
    total = need[best].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        missed = 1 - need[chosen].sum(1) / total
    return np.where(total > 0, same, np.nan), np.where(total > 0, missed, np.nan)


def per_road(road, value, n):
    return np.bincount(road, weights=value, minlength=n)


def simulate(roads, size, mean, shape, rng):
    """Damage on each road as the laser and each camera case would see it."""
    n, km = len(roads), roads.km.to_numpy()
    rate = rng.gamma(shape, mean / shape, n)
    road = np.repeat(np.arange(n), rng.poisson(rate * km))
    row = rng.integers(len(size), size=len(road))
    true, seen = size[row, 0], size[row, 1]
    height = np.maximum(1 + HEIGHT_ERROR * rng.standard_normal(n), 0.5) ** 2
    out = {"laser": per_road(road, true, n), "size": per_road(road, seen, n), "count": per_road(road, None, n)}
    luck = rng.random(len(road))
    for name, recall in (("camera", RECALL), ("camera_high", RECALL_HIGH)):
        found = luck < recall
        false_road = np.repeat(np.arange(n), rng.poisson(mean * recall * (1 - PRECISION) / PRECISION * km))
        false_size = size[rng.integers(len(size), size=len(false_road)), 1]
        out[name] = (per_road(road[found], seen[found], n) + per_road(false_road, false_size, n)) * height
    out["height"] = out["size"] * height
    return out


def scores(damage, roads):
    people = roads.people_cut_off.to_numpy(float)
    return {"size error": damage["size"] * people, "size and height error": damage["height"] * people,
            "camera (primary)": damage["camera"] * people, "camera, fewer misses": damage["camera_high"] * people,
            "wrong map only": damage["laser"] * roads.people_cut_off_open_map.to_numpy(float),
            "people only": people, "damage only": damage["laser"], "count x people": damage["count"] * people}


def redraw(size, card_road, rng):
    """CARD rows for one repeat: whole roads drawn with replacement."""
    drawn = rng.integers(card_road.max() + 1, size=card_road.max() + 1)
    return size[np.concatenate([np.flatnonzero(card_road == r) for r in drawn])]


def summary(values):
    return [round(float(v), 3) for v in (np.mean(values), *np.percentile(values, [2.5, 97.5]))]


def run(repeats, seed):
    roads, size, card_road = load()
    grid = blocks_as_grid(roads.block_id)
    people = roads.people_cut_off.to_numpy(float)
    results = {}
    for number, (mean, shape) in enumerate(CASES):
        rng = np.random.default_rng([seed, number])
        same, missed = {m: [] for m in METHODS}, {m: [] for m in METHODS}
        for _ in range(repeats):
            damage = simulate(roads, redraw(size, card_road, rng), mean, shape, rng)
            sample = rng.integers(len(grid), size=len(grid))
            for name, score in scores(damage, roads).items():
                a, b = compare(damage["laser"] * people, score, grid, rng)
                same[name].append(np.nanmean(a[sample]))
                missed[name].append(np.nanmean(b[sample]))
        gain = np.array(missed["camera (primary)"]) - np.array(missed["people only"])
        results[f"{mean} per km, {'uneven' if shape < 1 else 'more even'}"] = {
            "same_top5": {m: summary(same[m]) for m in METHODS},
            "need_missed": {m: summary(missed[m]) for m in METHODS},
            "camera_minus_people_only": summary(gain)}
    good = {c: r["same_top5"]["camera (primary)"][0] >= 0.80 and r["same_top5"]["camera (primary)"][1] >= 0.75
            for c, r in results.items()}
    adds = {c: r["camera_minus_people_only"][2] < 0 for c, r in results.items()}
    return {"note": "Potholes are simulated. Ranges are 95% over blocks, CARD roads and pothole draws.",
            "roads": len(roads), "blocks": len(grid), "repeats": repeats, "seed": seed,
            "good_enough_to_choose": {"all": all(good.values()), "cases": good},
            "camera_adds_something": {"all": all(adds.values()), "cases": adds}, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "ranking_test.json")
    args = parser.parse_args()
    report = run(args.repeats, args.seed)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("Good enough to choose roads:", report["good_enough_to_choose"])
    print("Camera adds something:", report["camera_adds_something"])
    for case, r in report["results"].items():
        print("\n" + case)
        for m in METHODS:
            print(f"  {m:24s} same top 5 {r['same_top5'][m]}  need missed {r['need_missed'][m]}")
