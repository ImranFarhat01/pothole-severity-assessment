"""Written AFTER the result of measured_rates_test.py was seen. Explains it, decides nothing.

How low must the new detector's false alarms be? Its measured rate (5 m per photo) is scaled down.
"uneven": as uneven between roads as measured. "even": the same average, spread almost evenly.
"""
import json

import numpy as np

import measured_rates_test as mr
import ranking_test as rt

SHARES = (1, 0.3, 0.1, 0.03, 0.01, 0.001)


def scaled(rate, share, even):
    value = rate["value"] * share
    half = 1.96 * value / np.sqrt(10 * mr.RECORDINGS)
    return {"value": value, "ci95": [value - half, value + half] if even else [v * share for v in rate["ci95"]]}


def run(repeats=100, seed=20261230):
    roads, size, card_road = rt.load()
    measured = mr.load_rates()["new"]
    grid, people = rt.blocks_as_grid(roads.block_id), roads.people_cut_off.to_numpy(float)
    out = {}
    for share in SHARES:
        # The simulation has two detector slots; both hold the new detector here.
        rates = {slot: {"found": measured["found"], "5 m": scaled(measured["5 m"], share, even)}
                 for slot, even in (("new", False), ("old", True))}
        cases = {}
        for number, (mean, shape) in enumerate(rt.CASES):
            rng, same = np.random.default_rng([seed, number]), {"uneven": [], "even": []}
            for _ in range(repeats):
                damage = mr.simulate(roads, rt.redraw(size, card_road, rng), mean, shape, rates, "5 m", rng)
                sample = rng.integers(len(grid), size=len(grid))
                for name, slot in (("uneven", "new"), ("even", "old")):
                    a, _missed = rt.compare(damage["laser"] * people, damage[slot] * people, grid, rng)
                    same[name].append(np.nanmean(a[sample]))
            cases[f"{mean} per km, {'uneven' if shape < 1 else 'more even'}"] = {k: rt.summary(v) for k, v in same.items()}
        out[f"{measured['5 m']['value'] * share:.3g} false alarms per km"] = cases
    return {"note": "After the result. Same top 5 roads as the laser, new detector.", "results": out}


if __name__ == "__main__":
    report = run()
    (rt.HERE / "results" / "measured_rates_why.json").write_text(json.dumps(report, indent=2) + "\n")
    for rate, cases in report["results"].items():
        print(rate, {c: (v["uneven"][0], v["even"][0]) for c, v in cases.items()})
