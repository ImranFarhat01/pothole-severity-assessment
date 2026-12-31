"""Rerun of the ranking test with false alarms and potholes found measured on village roads. Rules: PLAN.md, last section.

Potholes are SIMULATED on real roads. Size errors, false alarms per km and the share found are real.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ranking_test as rt

DETECTORS, SETTINGS = ("new", "old"), ("unclear left out", "unclear counted as wrong")
METHODS = ("new", "old", "new, even", "old, even", "people only")
EVEN = 10.0


def shape_of(count, km):
    """How even false alarms are between roads: small is uneven. count: roads x runs."""
    mean = count.sum(0) / km.sum() * km[:, None]
    extra = ((count - mean) ** 2 - mean).sum()
    return float(np.clip((mean ** 2).sum() / extra, 0.1, EVEN)) if extra > 0 else EVEN


def load_rates():
    raw = json.loads((rt.HERE / "results" / "village_rates.json").read_text())
    _, block = np.unique([r["block"] for r in raw["roads"]], return_inverse=True)
    km = np.array([r["km"] for r in raw["roads"]])
    per_photo = np.unique([m["photo"] for m in raw["marks"]], return_counts=True)[1]
    worth = per_photo.sum() ** 2 / (per_photo ** 2).sum()
    out = {"km": np.bincount(block, km), "worth": float(worth)}
    for d in DETECTORS:
        sure = np.array([r[d] for r in raw["roads"]], float)
        unclear = np.array([r[d + "_unclear"] for r in raw["roads"]], float)
        out[d] = {"found": float(np.mean([m[d] for m in raw["marks"]]))}
        for s, count in zip(SETTINGS, (sure, sure + unclear)):
            out[d][s] = {"by_block": np.stack([np.bincount(block, c) for c in count.T]), "shape": shape_of(count, km)}
    return out


def draw(rates, d, setting, rng):
    """One possible truth: false alarms per km and share found."""
    n = len(rates["km"])
    w = np.bincount(rng.integers(n, size=n), minlength=n)
    by_block, found, worth = rates[d][setting]["by_block"], rates[d]["found"], rates["worth"]
    rate = (by_block[rng.integers(len(by_block))] @ w) / (rates["km"] @ w)
    return float(rate), float(rng.beta(found * worth + 0.5, (1 - found) * worth + 0.5))


def false_alarms(rate, shape, km, size, rng):
    n = len(km)
    road = np.repeat(np.arange(n), rng.poisson(rng.gamma(shape, rate / shape, n) * km))
    return rt.per_road(road, size[rng.integers(len(size), size=len(road)), 1], n)


def simulate(km, size, mean, shape, drawn, evenness, rng):
    """drawn: detector to (rate, share found). evenness: detector to gamma shape."""
    n = len(km)
    road = np.repeat(np.arange(n), rng.poisson(rng.gamma(shape, mean / shape, n) * km))
    row = rng.integers(len(size), size=len(road))
    true, seen = size[row, 0], size[row, 1]
    height = np.maximum(1 + rt.HEIGHT_ERROR * rng.standard_normal(n), 0.5) ** 2
    luck, out = rng.random(len(road)), {"laser": rt.per_road(road, true, n)}
    for d, (rate, share) in drawn.items():
        found = luck < share
        right = rt.per_road(road[found], seen[found], n)
        out[d] = (right + false_alarms(rate, evenness[d], km, size, rng)) * height
        out[f"{d}, even"] = (right + false_alarms(rate, EVEN, km, size, rng)) * height
    return out


def one_case(s_number, number, repeats, seed):
    roads, size, card_road = rt.load()
    rates, setting, (mean, shape) = load_rates(), SETTINGS[s_number], rt.CASES[number]
    grid, people, km = rt.blocks_as_grid(roads.block_id), roads.people_cut_off.to_numpy(float), roads.km.to_numpy()
    evenness = {d: rates[d][setting]["shape"] for d in DETECTORS}
    rng = np.random.default_rng([seed, s_number, number])
    same, missed = {m: [] for m in METHODS}, {m: [] for m in METHODS}
    for _ in range(repeats):
        drawn = {d: draw(rates, d, setting, rng) for d in DETECTORS}
        damage = simulate(km, rt.redraw(size, card_road, rng), mean, shape, drawn, evenness, rng)
        sample = rng.integers(len(grid), size=len(grid))
        for m in METHODS:
            score = people if m == "people only" else damage[m] * people
            a, b = rt.compare(damage["laser"] * people, score, grid, rng)
            same[m].append(np.nanmean(a[sample]))
            missed[m].append(np.nanmean(b[sample]))
    new = np.array(missed["new"])
    return f"{setting}, {mean} per km, {'uneven' if shape < 1 else 'more even'}", {
        "same_top5": {m: rt.summary(same[m]) for m in METHODS},
        "need_missed": {m: rt.summary(missed[m]) for m in METHODS},
        "new_minus_people_only": rt.summary(new - np.array(missed["people only"])),
        "new_minus_old": rt.summary(new - np.array(missed["old"]))}


def run(repeats=200, seed=20261231):
    jobs = [(s, n, repeats, seed) for s in range(len(SETTINGS)) for n in range(len(rt.CASES))]
    with ProcessPoolExecutor() as pool:
        results = dict(pool.map(one_case, *zip(*jobs)))
    rates, rng, used = load_rates(), np.random.default_rng(seed), {}
    for d in DETECTORS:
        for s in SETTINGS:
            many = np.array([draw(rates, d, s, rng) for _ in range(4000)])
            used[f"{d}, {s}"] = {"false_per_km": rt.summary(many[:, 0]), "found": rt.summary(many[:, 1]),
                                 "evenness": round(rates[d][s]["shape"], 2)}
    return {
        "note": "Potholes are simulated. Rates come from 38.2 km of village roads in Madhya Pradesh.",
        "rates_used": used,
        "good_enough_to_choose": {c: r["same_top5"]["new"][0] >= 0.80 and r["same_top5"]["new"][1] >= 0.75
                                  for c, r in results.items()},
        "camera_adds_something": {c: r["new_minus_people_only"][2] < 0 for c, r in results.items()},
        "new_detector_is_better": {c: r["new_minus_old"][2] < 0 for c, r in results.items()},
        "results": results}


if __name__ == "__main__":
    report = run()
    (rt.HERE / "results" / "village_test.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["rates_used"], indent=1))
    for rule in ("good_enough_to_choose", "camera_adds_something", "new_detector_is_better"):
        print(rule, all(report[rule].values()), "yes in", [c for c, ok in report[rule].items() if ok])
    for case, r in report["results"].items():
        print(case, "| new minus old", r["new_minus_old"], "| new minus people", r["new_minus_people_only"])
        for m in METHODS:
            print(f"    {m:12s} {r['same_top5'][m]}  {r['need_missed'][m]}")
