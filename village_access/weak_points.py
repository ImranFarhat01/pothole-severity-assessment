"""Extra checks chosen AFTER seeing the main result, to find what drives it. Not used for the decision."""
import json

import numpy as np
import pandas as pd

import ranking_test as rt

CASES = [(1, 0.5), (5, 0.5), (5, 2.0), (20, 2.0)]
REPEATS = 60


def camera(road, seen, n, km, mean, size, rng, recall=rt.RECALL, precision=rt.PRECISION, height=rt.HEIGHT_ERROR):
    found = rng.random(len(road)) < recall
    extra = np.repeat(np.arange(n), rng.poisson(mean * recall * (1 - precision) / precision * km))
    total = rt.per_road(road[found], seen[found], n) + rt.per_road(
        extra, size[rng.integers(len(size), size=len(extra)), 1], n)
    return total * np.maximum(1 + height * rng.standard_normal(n), 0.5) ** 2


def main():
    roads, size, card_road = rt.load()
    card = pd.read_csv(rt.CARD)
    depth = card.depth_laser_cm.to_numpy()
    grid = rt.blocks_as_grid(roads.block_id)
    n, km, people = len(roads), roads.km.to_numpy(), roads.people_cut_off.to_numpy(float)
    opened = roads.people_cut_off_open_map.to_numpy(float)
    covered = roads[roads.open_map_cover >= 0.8]
    covered = covered[covered.groupby("block_id").road_id.transform("size") >= 10]
    sub, sub_grid = covered.index.to_numpy(), rt.blocks_as_grid(covered.block_id)
    report = {}
    for number, (mean, shape) in enumerate(CASES):
        rng, got = np.random.default_rng([7, number]), {}

        def add(name, need, score, g=grid, top=rt.TOP):
            old, rt.TOP = rt.TOP, top
            got.setdefault(name, []).append([np.nanmean(v) for v in rt.compare(need, score, g, rng)])
            rt.TOP = old

        for _ in range(REPEATS):
            road = np.repeat(np.arange(n), rng.poisson(rng.gamma(shape, mean / shape, n) * km))
            row = rng.integers(len(size), size=len(road))
            true, seen = size[row].T
            laser = rt.per_road(road, true, n)
            need = laser * people
            primary = camera(road, seen, n, km, mean, size, rng)
            add("camera (primary)", need, primary * people)
            add("no false alarms", need, camera(road, seen, n, km, mean, size, rng, precision=1) * people)
            add("no missed potholes", need, camera(road, seen, n, km, mean, size, rng, recall=1) * people)
            add("camera height known", need, camera(road, seen, n, km, mean, size, rng, height=0) * people)
            add("no detector errors", need, camera(road, seen, n, km, mean, size, rng, recall=1, precision=1) * people)
            add("primary, choose 1 road", need, primary * people, top=1)
            add("primary, choose 10 roads", need, primary * people, top=10)
            add("people capped at 5,000", laser * np.minimum(people, 5000), primary * np.minimum(people, 5000))
            add("wrong map, well-covered roads only", need[sub], laser[sub] * opened[sub], sub_grid)
            add("primary, well-covered roads only", need[sub], primary[sub] * people[sub], sub_grid)
            # sizes that differ between roads: each road takes all its potholes from one CARD road
            kind = rng.integers(card_road.max() + 1, size=n)[road]
            order, first = np.argsort(card_road, kind="stable"), np.bincount(card_road).cumsum() - np.bincount(card_road)
            alike = order[first[kind] + (rng.random(len(road)) * np.bincount(card_road)[kind]).astype(int)]
            need_alike = rt.per_road(road, size[alike, 0], n) * people
            add("sizes differ by road: count x people", need_alike, rt.per_road(road, None, n) * people)
            add("sizes differ by road: size error", need_alike, rt.per_road(road, size[alike, 1], n) * people)
            # depth curve allowed by PLAN.md: laser size, made-up depth errors
            volume = rt.per_road(road, true * depth[row], n) * people
            for error in (0, 0.1, 0.2, 0.4, 0.6):
                wrong = depth[row] * np.maximum(1 + error * rng.standard_normal(len(road)), 0)
                add(f"volume, depth error {error:.0%}", volume, rt.per_road(road, true * wrong, n) * people)
            add("volume, one fixed depth", volume, need)
        report[f"{mean} per km, {'uneven' if shape < 1 else 'more even'}"] = {
            k: dict(zip(("same_top5", "need_missed"), np.mean(v, axis=0).round(3).tolist())) for k, v in got.items()}
    report["well_covered"] = {"roads": len(sub), "blocks": len(sub_grid)}
    (rt.HERE / "results" / "weak_points.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["well_covered"])
    print(pd.DataFrame({c: {k: f"{v['same_top5']:.2f} / {v['need_missed']:.3f}" for k, v in r.items()}
                        for c, r in report.items() if c != "well_covered"}).to_string())


if __name__ == "__main__":
    main()
