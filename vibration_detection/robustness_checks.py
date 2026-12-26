"""
Does the vibration result survive when speed and upsampling are accounted for?

    python vibration_detection/robustness_checks.py
    python vibration_detection/robustness_checks.py --raw-dir "<folder with trip1_sensors.csv ...>"

Speed. Potholes in this data were met at higher speed than the average window,
and vibration also grows with speed, so speed alone could produce part of the
result. The checks compare windows driven at nearly the same speed, and test
whether vibration adds anything to a model that already knows the speed.

Upsampling. The recordings hold about 5 samples per second and were interpolated
to 50 before the window features were made. With --raw-dir, the same windows are
scored again from the original samples alone. The original files are not in the
repository, so this part is skipped, and its saved result kept, when the folder
is missing.

Which signal. The phone stood upright, so gravity lies along its y axis and
accelerometerZ points mostly along the car, not up. The saved features come from
the total acceleration of all three axes, so that is the signal compared here.
The part along gravity is scored as well, as a check on true vertical motion.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from leave_one_trip_out import (DATA, FEATURES, ROOT, evaluate, forest, load, logistic,
                                predict_held_out)

RESULTS = Path(__file__).resolve().parent / "results" / "robustness_checks.json"
RAW_DIR = (ROOT / "data" / "sensor_data" / "Pothole, Road Quality Detection Sensor data" / "Pothole")
SPEED_MATCH = 1.0        # m/s
ABOVE_LIMIT = ["fft_energy_3_12hz"]   # 5 samples per second show nothing above 2.5 Hz
AXES = ["accelerometerX", "accelerometerY", "accelerometerZ"]
RAW_FEATURES = ["mean_speed", "max_speed", "accel_rms", "accel_peak", "accel_p2p"]


def matched_auc(df, score, tolerance=SPEED_MATCH):
    """
    ROC-AUC over pairs from the same trip whose speeds differ by at most
    `tolerance`: how often the pothole window scores higher than a window
    without a pothole driven at the same speed.
    """
    wins = pairs = 0.0
    for _, trip in df.groupby("trip_id"):
        potholes, others = trip[trip.label == 1], trip[trip.label == 0]
        close = np.abs(potholes.mean_speed.to_numpy()[:, None] - others.mean_speed.to_numpy()) <= tolerance
        gap = potholes[score].to_numpy()[:, None] - others[score].to_numpy()
        wins += ((gap > 0) + 0.5 * (gap == 0))[close].sum()
        pairs += close.sum()
    return round(float(wins / pairs), 3), int(pairs)


def speed_checks(df):
    bands = []
    for band, part in df.groupby(pd.qcut(df.mean_speed, 5), observed=True):
        bands.append({"speed_m_s": [round(band.left, 1), round(band.right, 1)], "windows": len(part),
                      "pothole_windows": int(part.label.sum()),
                      "rms_auc": round(float(roc_auc_score(part.label, part.accel_rms)), 3)})
    models = {"speed": ["mean_speed"], "vibration": ["accel_rms"], "speed_and_vibration": ["mean_speed", "accel_rms"]}
    added = {}
    for name, columns in models.items():
        result = evaluate(df, columns, logistic)
        added[name] = {k: result[k] for k in ("roc_auc", "average_precision", "f1")}
        added[name]["roc_auc_per_trip"] = {t: r["roc_auc"] for t, r in result["per_trip"].items()}
    auc, pairs = matched_auc(df, "accel_rms")
    return {
        "speed_rms_rank_correlation": round(float(spearmanr(df.mean_speed, df.accel_rms)[0]), 3),
        "median_speed_m_s": {"pothole": round(float(df[df.label == 1].mean_speed.median()), 2),
                             "no_pothole": round(float(df[df.label == 0].mean_speed.median()), 2)},
        "rms_auc_all_pairs": round(float(roc_auc_score(df.label, df.accel_rms)), 3),
        "rms_auc_same_speed_pairs": auc, "same_speed_pairs": pairs, "same_speed_within_m_s": SPEED_MATCH,
        "rms_per_speed_auc": round(float(roc_auc_score(df.label, df.rms_per_speed)), 3),
        "rms_auc_by_speed_band": bands,
        "logistic_regression_with": added,
    }


def event_check(df):
    """
    What the RMS rule means on the road. Windows overlap, so one pothole can fill
    two of them; neighbouring pothole windows count as one pothole group here, and
    neighbouring false alarms as one alarm.
    """
    _, predicted = predict_held_out(df, ["accel_rms"])
    df = df.assign(predicted=predicted)
    groups = caught = alarms = 0
    for _, trip in df.sort_values("start_time").groupby("trip_id"):
        breaks = trip.start_time.diff() > 1.5
        for column, other in (("label", None), ("predicted", "label")):
            run = (trip[column].ne(trip[column].shift()) | breaks).cumsum()
            for _, part in trip[trip[column] == 1].groupby(run):
                if column == "label":
                    groups += 1
                    caught += int(part.predicted.any())
                elif not part[other].any():
                    alarms += 1
    km = float(df.mean_speed.sum()) / 1000     # windows start one second apart
    return {"pothole_groups": groups, "caught": caught, "false_alarms": alarms,
            "km_driven": round(km, 1), "false_alarms_per_km": round(alarms / km, 1)}


def window_features(z, speed):
    z = z - z.mean()
    return {"mean_speed": speed.mean(), "max_speed": speed.max(), "accel_rms": np.sqrt((z ** 2).mean()),
            "accel_peak": np.abs(z).max(), "accel_p2p": np.ptp(z)}


def chosen_signal(raw, signal):
    axes = raw[AXES].to_numpy(float)
    if signal == "total":
        return np.linalg.norm(axes, axis=1)
    gravity = np.median(axes, axis=0)
    return axes @ (gravity / np.linalg.norm(gravity))


def raw_features(df, raw_dir, signal="total"):
    """The same windows and labels, from the original samples and from the same samples upsampled."""
    original, upsampled, rates = [], [], {}
    for trip, windows in df.groupby("trip_id", sort=False):
        raw = pd.read_csv(Path(raw_dir) / f"{trip}_sensors.csv")
        raw = raw.dropna(subset=["timestamp", "speed", *AXES]).sort_values("timestamp")
        raw = raw.drop_duplicates("timestamp")
        t, v = raw["timestamp"].to_numpy(float), raw["speed"].to_numpy(float)
        z = chosen_signal(raw, signal)
        rates[trip] = round(float(1 / np.median(np.diff(t))), 2)
        for w in windows.itertuples():
            inside = (t >= w.start_time) & (t < w.end_time)
            if inside.sum() < 5:
                continue
            fine = np.arange(w.start_time, w.end_time, 0.02)
            keep = {"trip_id": trip, "label": w.label, "start_time": w.start_time,
                    "saved_rms": getattr(w, "accel_rms", np.nan)}
            original.append({**keep, **window_features(z[inside], v[inside])})
            upsampled.append({**keep, **window_features(np.interp(fine, t, z), np.interp(fine, t, v))})
    return pd.DataFrame(original), pd.DataFrame(upsampled), rates


def raw_check(df, raw_dir):
    original, upsampled, rates = raw_features(df, raw_dir)
    vertical = raw_features(df, raw_dir, "vertical")[0]
    out = {"samples_per_second": rates, "windows": len(original), "pothole_windows": int(original.label.sum()),
           "rank_correlation_with_saved_rms": round(float(spearmanr(original.accel_rms, original.saved_rms)[0]), 3)}
    for name, table in (("original_samples", original), ("upsampled_to_50", upsampled),
                        ("original_samples_vertical_only", vertical)):
        out[name] = {"rms_threshold": evaluate(table, ["accel_rms"]),
                     "logistic_regression": evaluate(table, RAW_FEATURES, logistic),
                     "random_forest": evaluate(table, RAW_FEATURES, forest),
                     "rms_auc_same_speed_pairs": matched_auc(table, "accel_rms")[0]}
    return out


def source_rate():
    """
    Spacing of the original samples, read from the saved pothole waveforms.
    Straight-line interpolation bends only at an original sample.
    """
    table = pd.read_csv(DATA.with_name("pothole_shock_waveforms.csv"))
    gaps, coarse, fine = [], [], []
    for _, event in table.groupby("pothole_id"):
        z = event.accel_z_raw.to_numpy()
        bends = np.where(np.abs(np.diff(z, 2)) > 1e-6)[0] + 1
        bends = bends[np.r_[True, np.diff(bends) > 1]]
        gaps += list(np.diff(bends) * 0.02)
        coarse.append(z[bends].std())
        fine.append(z.std())
    return {"pothole_events": len(fine), "median_gap_s": round(float(np.median(gaps)), 3),
            "share_of_gaps_at_0_2_s": round(float(np.mean(np.isclose(gaps, 0.2))), 3),
            "rank_correlation_of_shock_size": round(float(spearmanr(coarse, fine)[0]), 3),
            "median_size_ratio_upsampled_to_original": round(float(np.median(np.array(fine) / coarse)), 3)}


def main():
    parser = argparse.ArgumentParser(description="Speed and upsampling checks for the vibration result.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()

    df = load()
    below_limit = [f for f in FEATURES if f not in ABOVE_LIMIT]
    results = {
        "speed": speed_checks(df),
        "on_the_road": event_check(df),
        "source_sampling": source_rate(),
        "without_features_above_2_5_hz": {
            name: {k: result[k] for k in ("roc_auc", "average_precision", "f1")}
            for name, result in (("logistic_regression", evaluate(df, below_limit, logistic)),
                                 ("random_forest", evaluate(df, below_limit, forest)))},
    }
    if (args.raw_dir / "trip1_sensors.csv").exists():
        results["original_5_hz_recordings"] = raw_check(df, args.raw_dir)
    else:
        saved = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        results["original_5_hz_recordings"] = saved.get("original_5_hz_recordings")
        print(f"Original recordings not found in {args.raw_dir}, so the saved result of that check is kept.\n")
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
