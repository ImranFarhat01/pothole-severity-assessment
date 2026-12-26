"""Does measured pothole depth help to choose which village road is repaired first? Rules: PLAN.md, depth step.

Potholes are SIMULATED on real roads. Their size and depth errors are real (CARD, laser against camera and video).
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ranking_test as rt

VIDEO = rt.CARD.parent / "video_depth_held_out_potholes.csv"
KEPT_FALSE = 8 / 20
CAR_PARK = "germany_5_sw"
METHODS = ["depth error only", "all errors, video depth (primary)", "all errors, one fixed depth",
           "all errors, flat false alarms dropped", "people only"]
LASER, BOX, VIDEO_DEPTH, LASER_DEPTH = range(4)


def load():
    boxes = pd.read_csv(rt.CARD)[["road", "pothole", "width_measured_m", "length_measured_m"]]
    d = pd.read_csv(VIDEO).merge(boxes, on=["road", "pothole"], validate="one_to_one")
    table = np.column_stack([d.width_laser_m * d.length_laser_m, d.width_measured_m * d.length_measured_m,
                             d.depth_photos_cm, d.depth_laser_cm])
    return table, d.road.to_numpy()


def simulate(roads, holes, kind, mean, shape, by_road, rng):
    """Damage (area x depth) on each road for the laser and each camera case."""
    n, km = len(roads), roads.km.to_numpy()
    holes = holes.copy()
    missing = np.isnan(holes[:, VIDEO_DEPTH])
    holes[missing, VIDEO_DEPTH] = np.median(holes[~missing, VIDEO_DEPTH])
    road = np.repeat(np.arange(n), rng.poisson(rng.gamma(shape, mean / shape, n) * km))
    if by_road:
        count = np.bincount(kind)
        first, own = count.cumsum() - count, rng.integers(len(count), size=n)[road]
        row = first[own] + (rng.random(len(road)) * count[own]).astype(int)
    else:
        row = rng.integers(len(holes), size=len(road))
    h, area = holes[row], holes[row, BOX]
    height = np.maximum(1 + rt.HEIGHT_ERROR * rng.standard_normal(n), 0.5)
    found = rng.random(len(road)) < rt.RECALL
    false_road = np.repeat(np.arange(n), rng.poisson(mean * rt.RECALL * (1 - rt.PRECISION) / rt.PRECISION * km))
    f = holes[rng.integers(len(holes), size=len(false_road))]
    kept = rng.random(len(f)) < KEPT_FALSE
    true = rt.per_road(road[found], (area * h[:, VIDEO_DEPTH])[found], n)
    false = f[:, BOX] * f[:, VIDEO_DEPTH]
    plain = rt.per_road(road[found], area[found], n) + rt.per_road(false_road, f[:, BOX], n)
    return {"laser": rt.per_road(road, h[:, LASER] * h[:, LASER_DEPTH], n),
            METHODS[0]: rt.per_road(road, h[:, LASER] * h[:, VIDEO_DEPTH], n),
            # a wrong camera height scales width, length and video depth alike
            METHODS[1]: (true + rt.per_road(false_road, false, n)) * height ** 3,
            METHODS[2]: plain * height ** 2,
            METHODS[3]: (true + rt.per_road(false_road[kept], false[kept], n)) * height ** 3}


def redraw(table, card_road, rng):
    names = np.unique(card_road)
    drawn = [np.flatnonzero(card_road == r) for r in rng.choice(names, len(names))]
    return table[np.concatenate(drawn)], np.repeat(np.arange(len(drawn)), [len(d) for d in drawn])


def run(table, card_road, by_road=False, repeats=200, seed=20261226):
    roads, _, _ = rt.load()
    grid, people = rt.blocks_as_grid(roads.block_id), roads.people_cut_off.to_numpy(float)
    results = {}
    for number, (mean, shape) in enumerate(rt.CASES):
        rng = np.random.default_rng([seed, number, 1])
        same, missed = {m: [] for m in METHODS}, {m: [] for m in METHODS}
        for _ in range(repeats):
            holes, kind = redraw(table, card_road, rng)
            damage = simulate(roads, holes, kind, mean, shape, by_road, rng)
            sample = rng.integers(len(grid), size=len(grid))
            for m in METHODS:
                score = people if m == "people only" else damage[m] * people
                a, b = rt.compare(damage["laser"] * people, score, grid, rng)
                same[m].append(np.nanmean(a[sample]))
                missed[m].append(np.nanmean(b[sample]))
        gain = np.array(missed[METHODS[1]]) - np.array(missed[METHODS[2]])
        results[f"{mean} per km, {'uneven' if shape < 1 else 'more even'}"] = {
            "same_top5": {m: rt.summary(same[m]) for m in METHODS},
            "need_missed": {m: rt.summary(missed[m]) for m in METHODS},
            "video_depth_minus_fixed_depth": rt.summary(gain)}
    top = [r["same_top5"][METHODS[1]] for r in results.values()]
    return {"good_enough_to_choose": all(t[0] >= 0.80 and t[1] >= 0.75 for t in top),
            "measuring_depth_helps": all(r["video_depth_minus_fixed_depth"][2] < 0 for r in results.values()),
            "results": results}


def main():
    table, card_road = load()
    outside = card_road != CAR_PARK
    with ProcessPoolExecutor(3) as pool:
        jobs = {"main": pool.submit(run, table, card_road),
                "without the car park road": pool.submit(run, table[outside], card_road[outside]),
                "potholes differ between roads": pool.submit(run, table, card_road, True)}
        report = {name: job.result() for name, job in jobs.items()}
    (rt.HERE / "results" / "depth_test.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, part in report.items():
        print(f"\n{name}: good enough {part['good_enough_to_choose']}, depth helps {part['measuring_depth_helps']}")
        for case, r in part["results"].items():
            print(" ", case, "| video minus fixed", r["video_depth_minus_fixed_depth"])
            for m in METHODS:
                print(f"    {m:38s} {r['same_top5'][m]}  {r['need_missed'][m]}")


if __name__ == "__main__":
    main()
