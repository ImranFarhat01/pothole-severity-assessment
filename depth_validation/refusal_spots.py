"""
Does the result of refusal_test.py survive when no spot is counted twice?

    python depth_validation/refusal_spots.py

The test counts a box without a real dip once per photo, because the laser gives such a box no
place to recognise it by. One harmless patch seen in five photos then counts five times. Here,
photos of such boxes are joined into one spot while the car has moved less than a limit since
the previous one. A box is only measured from 3.5 to 10 m away, so two photos of the same spot are
at most 6.5 m of driving apart. That can join spots that are really different, so it errs on
the strict side.

This check was added after the result was known. It does not change the rule or the result of the
test, and is reported next to it.
"""

import json

import numpy as np
import pandas as pd

from refusal_test import RESULTS, per_pothole, refusals_help, verdict
from video_depth import REFERENCE_M

SAME_SPOT_M = REFERENCE_M[1] - REFERENCE_M[0]
STRICTER_M = 20.0


def join_spots(views, limit_m):
    """The same views, with one group name for all boxes without a real dip on one stretch of road."""
    views = views.copy()
    flat = views[(views["pothole"] < 0) & views["laser_result"].isin(["no dip", "dip under 1.5 cm"])]
    for _, boxes in flat.sort_values("frame").groupby("road"):
        seconds = boxes["frame"].to_numpy() / 1e6
        speed = boxes["speed_kmh"].ffill().bfill().fillna(0).to_numpy() / 3.6
        driven = np.diff(seconds) * (speed[1:] + speed[:-1]) / 2
        spot = np.concatenate([[0], np.cumsum(driven >= limit_m)])
        views.loc[boxes.index, "group"] = [f"spot{s}" for s in spot]
    return views


def compare(table):
    """The parts of the test that the rule looks at."""
    result = {"potholes": int((~table["flat"]).sum()), "spots_without_a_real_dip": int(table["flat"].sum())}
    for version in ("v1", "v3"):
        answered = table[table[f"{version}_cm"].notna()]
        wrong = answered[f"{version}_wrong"].astype(bool)
        result[version] = {"answered": int((~answered["flat"]).sum()), "potholes_wrong": int(wrong[~answered["flat"]].sum()),
                           "spots_answered": int(answered["flat"].sum()),
                           "spots_called_1.5_cm_or_more": int(wrong[answered["flat"]].sum()),
                           "share_wrong": round(float(wrong.mean()), 3)}
    result["refusals"] = refusals_help(table)
    return result


def main():
    views = pd.read_csv(RESULTS / "refusal_card_views.csv")
    as_run = per_pothole(views)
    tables = {"as the test was run": as_run,
              f"spots joined within {SAME_SPOT_M:g} m": per_pothole(join_spots(views, SAME_SPOT_M)),
              f"spots joined within {STRICTER_M:g} m": per_pothole(join_spots(views, STRICTER_M)),
              "real potholes only": as_run[~as_run["flat"]]}
    summary = {name: compare(table) for name, table in tables.items()}
    for result in summary.values():
        result["same_rule_gives"] = verdict(result)
    (RESULTS / "refusal_spots.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
