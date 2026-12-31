"""Written AFTER the result of village_test.py was seen. Explains it, decides nothing.

1. A plan without a camera that also uses road length: people cut off x km.
2. What holds the new detector back on village roads: missed potholes or false alarms?
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ranking_test as rt
import village_test as vt

# name: (share of the measured false alarms, share of potholes found; None is the measured one)
WHAT_IF = {"as measured": (1, None), "no false alarms": (0.001, None), "finds 50%": (1, 0.5), "finds 82%": (1, 0.82),
           "finds all": (1, 1.0), "half the false alarms, finds 82%": (0.5, 0.82),
           "a fifth of the false alarms, finds 82%": (0.2, 0.82)}
PLANS = ("people only", "people x length")


def one_case(number, repeats, seed):
    roads, size, card_road = rt.load()
    rates, setting, (mean, shape) = vt.load_rates(), vt.SETTINGS[0], rt.CASES[number]
    grid, people, km = rt.blocks_as_grid(roads.block_id), roads.people_cut_off.to_numpy(float), roads.km.to_numpy()
    rng = np.random.default_rng([seed, number])
    names = [*WHAT_IF, *PLANS]
    same, missed = {m: [] for m in names}, {m: [] for m in names}
    for _ in range(repeats):
        rate, share = vt.draw(rates, "new", setting, rng)
        drawn = {name: (rate * less, share if found is None else found) for name, (less, found) in WHAT_IF.items()}
        damage = vt.simulate(km, rt.redraw(size, card_road, rng), mean, shape, drawn,
                             dict.fromkeys(WHAT_IF, rates["new"][setting]["shape"]), rng)
        score = {**{m: damage[m] * people for m in WHAT_IF}, "people only": people, "people x length": people * km}
        sample = rng.integers(len(grid), size=len(grid))
        for m in names:
            a, b = rt.compare(damage["laser"] * people, score[m], grid, rng)
            same[m].append(np.nanmean(a[sample]))
            missed[m].append(np.nanmean(b[sample]))
    return f"{mean} per km, {'uneven' if shape < 1 else 'more even'}", {
        "same_top5": {m: rt.summary(same[m]) for m in names}, "need_missed": {m: rt.summary(missed[m]) for m in names},
        "measured_minus_people_x_length": rt.summary(np.array(missed["as measured"]) - np.array(missed["people x length"]))}


if __name__ == "__main__":
    n = len(rt.CASES)
    with ProcessPoolExecutor() as pool:
        results = dict(pool.map(one_case, range(n), [100] * n, [20270101] * n))
    note = "After the result. New detector, unclear alarms left out."
    (rt.HERE / "results" / "village_why.json").write_text(json.dumps({"note": note, "results": results}, indent=2) + "\n")
    for case, r in results.items():
        print(case, "| measured minus people x length, need missed", r["measured_minus_people_x_length"])
        for m, v in r["same_top5"].items():
            print(f"    {m:40s} {v}  {r['need_missed'][m]}")
