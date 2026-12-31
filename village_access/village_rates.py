"""Counts from the village road test (pothole_detector_retraining/README_VILLAGE.md), split by road and by block.

  python village_rates.py WORK

WORK holds that test's boxes/, blind.json, marked.json, order.json, judged.json and second_compare.json.
Writes results/village_rates.json. Nothing is judged or tuned here: same boxes, same verdicts, new grouping.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pothole_detector_retraining"))


def main(work):
    import village_road as v
    order, said = json.loads((work / "order.json").read_text()), json.loads((work / "judged.json").read_text())
    first = len(set(order["order"]))
    verdict = dict(zip(order["order"][:first], said))
    P, rows, _ = v.alarms(work)
    roads = {}
    for p in P:
        r = roads.setdefault(p["road"], {"road": p["road"], "block": p["block"], "km": 0.0,
                                         **{k: [0, 0, 0] for k in ("new", "old", "new_unclear", "old_unclear")}})
        r["km"] += p["metres"] / 1000
    for i, w, thing in rows:
        name, run = ("old", v.WAYS.index(w)) if w in v.WAYS[:3] else ("new", v.WAYS.index(w) - 3)
        if verdict[thing] in "dn":
            roads[P[i]["road"]][name][run] += 1
        elif verdict[thing] == "u":
            roads[P[i]["road"]][name + "_unclear"][run] += 1
    pick, where = json.loads((work / "blind.json").read_text()), {p["photo"]: i for i, p in enumerate(P)}
    boxes, marks = {w: v.counted(work, w) for w in v.WAYS}, []
    for tile, points in json.loads((work / "marked.json").read_text()).items():
        i = where[pick[int(tile)]]
        for x, y in points:
            hit = []
            for w in v.WAYS:
                b = boxes[w][i]
                near = (np.abs((b[:, 0] + b[:, 2]) / 2 - x / v.W) <= .625 * (b[:, 2] - b[:, 0])) & (
                    np.abs((b[:, 1] + b[:, 3]) / 2 - y / v.H) <= .625 * (b[:, 3] - b[:, 1]))
                hit.append(int(near.any()))
            marks.append({"photo": P[i]["photo"], "road": P[i]["road"], "block": P[i]["block"], "old": hit[:3], "new": hit[3:]})
    # must agree with the published totals
    published = json.loads((HERE.parent / "pothole_detector_retraining" / "village_road.json").read_text())
    km = sum(r["km"] for r in roads.values())
    for name in ("new", "old"):
        per_km = [round(sum(r[name][k] for r in roads.values()) / km, 2) for k in range(3)]
        assert per_km == published[f"{name}, false alarms, camera 2.3 m"]["by_run"], per_km
        assert [sum(m[name][k] for m in marks) for k in range(3)] == published["marked"]["found"][name]
    for r in roads.values():
        r["km"] = round(r["km"], 4)
    (HERE / "results" / "village_rates.json").write_text(json.dumps({"roads": list(roads.values()), "marks": marks}) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
