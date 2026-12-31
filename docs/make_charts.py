"""Draws the result charts in the README from the saved result files.

    python docs/make_charts.py

Run it again whenever one of those result files changes.
"""
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "docs" / "images"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"
INK, SOFT = "#191919", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": "#cccccc",
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})


def titled(size, title, subtitle):
    figure, axes = plt.subplots(figsize=size, layout="constrained")
    title_height = 0.72 / size[1]
    figure.get_layout_engine().set(rect=(0, 0, 1, 1 - title_height))
    figure.text(0.012, 1 - 0.10 / size[1], title, fontsize=13, fontweight="bold", va="top")
    figure.text(0.012, 1 - 0.40 / size[1], subtitle, fontsize=10, color=SOFT, va="top")
    return figure, axes


def whole(number):
    """Rounded the usual way, 68.5 to 69."""
    return int(round(number, 6) + 0.5)


def save(figure, name):
    figure.savefig(IMAGES / name, dpi=180)
    plt.close(figure)


def vibration():
    models = json.loads((ROOT / "vibration_detection/results/leave_one_trip_out.json").read_text())["models"]
    rows = [("Shaking strength (RMS rule)", "rms_threshold", BLUE), ("Logistic regression", "logistic_regression", GREY),
            ("Random forest", "random_forest", GREY), ("Speed alone", "speed_only", GREY)][::-1]
    figure, axes = titled((8, 3.4), "One simple shaking rule finds potholes as well as the learned models",
                          "ROC-AUC on 1,561 real windows, each trip scored by a model that never saw it")
    values = [models[key]["roc_auc"] for _, key, _ in rows]
    axes.barh([name for name, _, _ in rows], values, height=0.5, color=[colour for _, _, colour in rows])
    for place, value in enumerate(values):
        axes.text(value + 0.01, place, f"{value:.3f}", va="center")
    axes.axvline(0.5, color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
    axes.text(0.505, 3.42, "chance, 0.5", color=SOFT, fontsize=9.5, va="bottom")
    axes.set(xlim=(0, 1), ylim=(-0.5, 3.75), xlabel="ROC-AUC (1 is perfect)")
    axes.tick_params(axis="y", length=0)
    save(figure, "result_vibration.png")


def depth():
    with open(ROOT / "depth_validation/results/video_depth_held_out_potholes.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    laser, photos = zip(*[(float(r["depth_laser_cm"]), float(r["depth_photos_cm"])) for r in rows if r["depth_photos_cm"]])
    error = statistics.median(abs(a - b) for a, b in zip(laser, photos))
    figure, axes = titled((7.4, 6), "Depth from several photos of a moving car, against a laser",
                          f"{len(laser)} of {len(rows)} potholes answered, 5 held-out German roads (CARD). Median error {error:.2f} cm")
    end = 1.06 * max(laser + photos)
    axes.plot([0, end], [0, end], color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
    axes.text(0.90 * end, 0.84 * end, "perfect", color=SOFT, fontsize=10, ha="left", va="top")
    axes.scatter(laser, photos, s=52, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    axes.set(xlim=(0, end), ylim=(0, end), xlabel="Depth measured by laser (cm)", ylabel="Depth from photos (cm)", aspect="equal")
    axes.grid(color="#eeeeee")
    axes.set_axisbelow(True)
    axes.tick_params(colors=SOFT)
    save(figure, "result_depth.png")


def detector():
    rates = json.loads((ROOT / "pothole_detector_retraining/count_road.json").read_text())
    old, new = (rates[f"{name}, IoU 0.1, main strip"] for name in ("old", "new"))
    figure, panels = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    figure.get_layout_engine().set(rect=(0, 0, 1, 0.76), wspace=0.08)
    figure.text(0.012, 0.967, "The second detector finds more potholes, but raises more false alarms", fontsize=13, fontweight="bold", va="top")
    figure.text(0.012, 0.867, "Counted on 24 Brazilian highway recordings with 195 potholes. Thin lines are 95% ranges", fontsize=10, color=SOFT, va="top")
    for axes, key, scale, title, unit in ((panels[0], "potholes_found", 100, "Real potholes found", "%"),
                                          (panels[1], "false_per_km_at_5 m", 1, "False alarms per km, at 5 m per photo", "")):
        for place, entry, colour in ((1, old, GREY), (0, new, BLUE)):
            value, (low, high) = scale * entry[key]["value"], (scale * end for end in entry[key]["ci95"])
            axes.barh(place, value, height=0.42, color=colour)
            axes.plot([low, high], [place - 0.32] * 2, color=SOFT, linewidth=1.5)
            axes.text(value + 0.015 * axes.get_xlim()[1], place, f" {whole(value)}{unit}" if unit else f" {value:.1f}", va="center")
        axes.set_title(title, loc="left", fontsize=11)
        axes.set_yticks([1, 0], ["Retrained", "Second"] if axes is panels[0] else ["", ""])
        axes.set(xlim=(0, 105 if unit else 34), ylim=(-0.5, 1.4))
        axes.tick_params(axis="y", length=0)
    save(figure, "result_detector.png")


def village():
    first = json.loads((ROOT / "village_access/results/ranking_test.json").read_text())["results"].values()
    rerun = json.loads((ROOT / "village_access/results/measured_rates_test.json").read_text())["results"].values()
    fields = json.loads((ROOT / "village_access/results/village_test.json").read_text())["results"].values()
    why = json.loads((ROOT / "village_access/results/village_why.json").read_text())["results"].values()
    rows = [("Pothole size errors only", first, "size error", GREY),
            ("All errors, false alarms assumed", first, "camera (primary)", GREY),
            ("Second detector, highway error rates", rerun, "new", ORANGE),
            ("Second detector, village road error rates", fields, "new", ORANGE),
            ("No camera, people cut off only", fields, "people only", GREY),
            ("No camera, people x road length", why, "people x length", GREY),
            ("Another road map, no camera errors", first, "wrong map only", GREY)][::-1]
    figure, axes = titled((8, 4.8), "The camera is not good enough to choose which road to repair first",
                          "Share of the top 5 roads that stays the same. Simulated potholes on real roads, range over all cases")
    for place, (_, cases, key, colour) in enumerate(rows):
        shares = [100 * case["same_top5"][key][0] for case in cases]
        axes.barh(place, max(shares) - min(shares), left=min(shares), height=0.42, color=colour)
        axes.text(102, place, f"{whole(min(shares))} to {whole(max(shares))}%", va="center")
    axes.axvline(80, color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)), zorder=0)
    axes.text(79, 6.55, "needed, 80%", color=SOFT, fontsize=9.5, ha="right")
    axes.set_yticks(range(len(rows)), [row[0] for row in rows])
    axes.set(xlim=(0, 118), ylim=(-0.5, 6.9), xlabel="Same top 5 roads as a perfect measurement (%)")
    axes.set_xticks(range(0, 101, 20))
    axes.tick_params(axis="y", length=0)
    save(figure, "result_village.png")


if __name__ == "__main__":
    vibration()
    detector()
    depth()
    village()
