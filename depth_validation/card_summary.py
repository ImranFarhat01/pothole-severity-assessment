"""
Ranges and follow-up questions for the CARD results, from the saved tables.

    python depth_validation/card_summary.py

Needs no CARD files, only results/card_boxes.csv and results/card_potholes.csv.
The 95% ranges resample whole roads. These questions were asked after seeing the
first results, so treat the depth refit as a hint to test on new roads.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
IRC_CM = [2.5, 5.0]


def with_range(table, statistic, draws=3000):
    """A statistic and its 95% range over resampled roads."""
    groups = [g for _, g in table.groupby("road")]
    rng = np.random.default_rng(0)
    values = [statistic(pd.concat([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
              for _ in range(draws)]
    return {"value": round(float(statistic(table)), 2),
            "range_95": [round(float(v), 2) for v in np.nanpercentile(values, [2.5, 97.5])]}


def refit(potholes, width, length):
    """Depth from size, with the size rule fitted on the other roads each time."""
    x = np.column_stack([np.ones(len(potholes)), np.log(potholes[width]), np.log(potholes[length])])
    y = np.log(potholes["depth_laser_cm"].to_numpy())
    out = np.zeros(len(potholes))
    for road in potholes["road"].unique():
        test = (potholes["road"] == road).to_numpy()
        out[test] = np.exp(x[test] @ np.linalg.lstsq(x[~test], y[~test], rcond=None)[0])
    return out


def depth_scores(potholes):
    truth = potholes["depth_laser_cm"]
    methods = {
        "formula, laser size": potholes["depth_laser_size_cm"],
        "formula, photo size": potholes["depth_measured_cm"],
        "plain guess": [potholes.loc[potholes["road"] != r, "depth_laser_cm"].median() for r in potholes["road"]],
        "refitted, laser size": refit(potholes, "width_laser_m", "length_laser_m"),
        "refitted, photo size": refit(potholes, "width_measured_m", "length_measured_m"),
    }
    guess = np.abs(np.asarray(methods["plain guess"]) - truth)
    scores = {"potholes": len(potholes)}
    for name, estimate in methods.items():
        table = potholes.assign(error=np.abs(np.asarray(estimate) - truth), guess=guess)
        scores[name] = {
            "median_error_cm": with_range(table, lambda t: t["error"].median()),
            "minus_guess_cm": with_range(table, lambda t: t["error"].median() - t["guess"].median()),
            "same_irc_depth_class": round(float(np.mean(
                np.digitize(estimate, IRC_CM) == np.digitize(truth, IRC_CM))), 2),
        }
    return scores


def main():
    boxes = pd.read_csv(RESULTS / "card_boxes.csv")
    potholes = pd.read_csv(RESULTS / "card_potholes.csv")
    distance = boxes.dropna(subset=["distance_measured_m", "distance_laser_m"])
    summary = {
        "distance_error_percent": with_range(
            distance.assign(e=(distance["distance_measured_m"] / distance["distance_laser_m"] - 1).abs() * 100),
            lambda t: t["e"].median()),
        "distance_range_m": [round(float(v), 1) for v in distance["distance_laser_m"].agg(["min", "max"])],
    }
    for kind in ("width", "length"):
        ratio = potholes[f"{kind}_measured_m"] / potholes[f"{kind}_laser_m"]
        table = potholes.assign(ratio=ratio, cm=(potholes[f"{kind}_measured_m"] - potholes[f"{kind}_laser_m"]).abs() * 100)
        summary[f"hole_{kind}"] = {
            "error_percent": with_range(table, lambda t: (t["ratio"] - 1).abs().median() * 100),
            "error_cm": with_range(table, lambda t: t["cm"].median()),
            "times_true_size": with_range(table, lambda t: t["ratio"].median()),
        }
    for kind in ("width", "length"):
        summary[f"rank_correlation_depth_{kind}"] = with_range(
            potholes, lambda t, k=kind: t[f"{k}_laser_m"].corr(t["depth_laser_cm"], method="spearman"))
    summary["depth"] = {
        "all": depth_scores(potholes),
        "2.5 cm or deeper": depth_scores(potholes[potholes["depth_laser_cm"] >= 2.5]),
        "without the car park": depth_scores(potholes[potholes["road"] != "germany_5_sw"]),
    }
    text = json.dumps(summary, indent=2)
    (RESULTS / "card_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
