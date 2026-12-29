"""Rerun of the ranking test with false alarms per km measured on real drives. Rules: PLAN.md, rerun section.

Potholes are SIMULATED on real roads. Size errors, false alarms per km and the share found are real.
"""
import json

import numpy as np

import ranking_test as rt

RATES = rt.HERE / "results" / "count_road.json"
RECORDINGS = 24
DETECTORS = ("new", "old")
SPACINGS = ("5 m", "3.3 m")
METHODS = [*DETECTORS, "people only"]


def load_rates():
    raw = json.loads(RATES.read_text())
    out = {}
    for d in DETECTORS:
        entry = raw[f"{d}, IoU 0.1, main strip"]
        assert entry["recordings"] == RECORDINGS
        out[d] = {"found": entry["potholes_found"], **{s: entry[f"false_per_km_at_{s}"] for s in SPACINGS}}
    return out


def spread(rate):
    return (rate["ci95"][1] - rate["ci95"][0]) / 3.92


def shape_of(rate):
    """How even false alarms are between roads: small is uneven."""
    return float(np.clip((rate["value"] / (spread(rate) * np.sqrt(RECORDINGS))) ** 2, 0.1, 10))


def draw(rate, low, high, rng):
    return float(np.clip(rng.normal(rate["value"], spread(rate)), low, high))


def simulate(roads, size, mean, shape, rates, spacing, rng):
    n, km = len(roads), roads.km.to_numpy()
    road = np.repeat(np.arange(n), rng.poisson(rng.gamma(shape, mean / shape, n) * km))
    row = rng.integers(len(size), size=len(road))
    true, seen = size[row, 0], size[row, 1]
    height = np.maximum(1 + rt.HEIGHT_ERROR * rng.standard_normal(n), 0.5) ** 2
    luck, out = rng.random(len(road)), {"laser": rt.per_road(road, true, n)}
    for d in DETECTORS:
        found = luck < draw(rates[d]["found"], 0.01, 1, rng)
        rate = rates[d][spacing]
        average, even = draw(rate, 0.01 * rate["value"], np.inf, rng), shape_of(rate)
        false = np.repeat(np.arange(n), rng.poisson(rng.gamma(even, average / even, n) * km))
        false_size = size[rng.integers(len(size), size=len(false)), 1]
        out[d] = (rt.per_road(road[found], seen[found], n) + rt.per_road(false, false_size, n)) * height
    return out


def run(repeats=200, seed=20261229):
    roads, size, card_road = rt.load()
    rates = load_rates()
    grid, people = rt.blocks_as_grid(roads.block_id), roads.people_cut_off.to_numpy(float)
    results = {}
    for s_number, spacing in enumerate(SPACINGS):
        for number, (mean, shape) in enumerate(rt.CASES):
            rng = np.random.default_rng([seed, s_number, number])
            same, missed = {m: [] for m in METHODS}, {m: [] for m in METHODS}
            for _ in range(repeats):
                damage = simulate(roads, rt.redraw(size, card_road, rng), mean, shape, rates, spacing, rng)
                sample = rng.integers(len(grid), size=len(grid))
                for m in METHODS:
                    score = people if m == "people only" else damage[m] * people
                    a, b = rt.compare(damage["laser"] * people, score, grid, rng)
                    same[m].append(np.nanmean(a[sample]))
                    missed[m].append(np.nanmean(b[sample]))
            new = np.array(missed["new"])
            results[f"{spacing} per photo, {mean} per km, {'uneven' if shape < 1 else 'more even'}"] = {
                "same_top5": {m: rt.summary(same[m]) for m in METHODS},
                "need_missed": {m: rt.summary(missed[m]) for m in METHODS},
                "new_minus_people_only": rt.summary(new - np.array(missed["people only"])),
                "new_minus_old": rt.summary(new - np.array(missed["old"]))}
    return {
        "note": "Potholes are simulated. Rates come from Brazilian highways.",
        "rates": rates, "evenness": {d: {s: round(shape_of(rates[d][s]), 2) for s in SPACINGS} for d in DETECTORS},
        "good_enough_to_choose": {c: r["same_top5"]["new"][0] >= 0.80 and r["same_top5"]["new"][1] >= 0.75
                                  for c, r in results.items()},
        "camera_adds_something": {c: r["new_minus_people_only"][2] < 0 for c, r in results.items()},
        "new_detector_is_better": {c: r["new_minus_old"][2] < 0 for c, r in results.items()},
        "results": results}


if __name__ == "__main__":
    report = run()
    (rt.HERE / "results" / "measured_rates_test.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["rates"], report["evenness"])
    for rule in ("good_enough_to_choose", "camera_adds_something", "new_detector_is_better"):
        print(rule, all(report[rule].values()), [c for c, ok in report[rule].items() if not ok])
    for case, r in report["results"].items():
        print(case, "| new minus old", r["new_minus_old"], "| new minus people", r["new_minus_people_only"])
        for m in METHODS:
            print(f"    {m:12s} {r['same_top5'][m]}  {r['need_missed'][m]}")
