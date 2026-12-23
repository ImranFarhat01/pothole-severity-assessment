"""
Leave-one-trip-out evaluation of vibration-only pothole detection.

Every window of one trip is held out in turn, so a model is never tested on a
trip it was trained on. Decision thresholds are chosen on the training trips
only (for the fitted models, from an inner leave-one-trip-out loop), so the
accuracy, precision, recall and F1 below do not use the held-out labels.

Data: data/processed/sensors/pothole_trips/sensor_features_pothole.csv
      1,561 two-second windows, 165 containing a pothole, 5 trips.
      The source recordings hold about 5 samples per second.

Run from the repository root:
    python vibration_detection/leave_one_trip_out.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sensors" / "pothole_trips" / "sensor_features_pothole.csv"
RESULTS = Path(__file__).resolve().parent / "results" / "leave_one_trip_out.json"

FEATURES = ["mean_speed", "max_speed", "accel_rms", "accel_peak", "accel_p2p",
            "crest_factor", "kurtosis", "skewness", "variance", "gyro_rms", "gyro_peak",
            "fft_energy_3_12hz", "peak_per_speed", "rms_per_speed"]


def load():
    df = pd.read_csv(DATA)
    df["peak_per_speed"] = df.accel_peak / (df.mean_speed + 1e-6)
    df["rms_per_speed"] = df.accel_rms / (df.mean_speed + 1e-6)
    return df


def logistic():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def forest():
    return RandomForestClassifier(300, class_weight="balanced", random_state=0, n_jobs=-1)


def best_f1_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return thresholds[f1[:-1].argmax()]


def held_out_scores(make_model, X, y, trips):
    scores = np.zeros(len(y))
    for trip in np.unique(trips):
        test = trips == trip
        scores[test] = make_model().fit(X[~test], y[~test]).predict_proba(X[test])[:, 1]
    return scores


def decision_metrics(y, predicted):
    return {
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "mcc": matthews_corrcoef(y, predicted),
    }


def rounded(metrics):
    return {k: round(float(v), 3) for k, v in metrics.items()}


def predict_held_out(df, columns, make_model=None):
    """
    Scores and decisions for every window, each from a model and a threshold
    that never saw its trip. A single column is used directly as the score when
    make_model is None.
    """
    X, y, trips = df[columns].to_numpy(), df.label.to_numpy(), df.trip_id.to_numpy()
    scores, predicted = np.zeros(len(y)), np.zeros(len(y), int)
    for trip in np.unique(trips):
        test = trips == trip
        if make_model is None:
            train_scores, scores[test] = X[~test, 0], X[test, 0]
        else:
            train_scores = held_out_scores(make_model, X[~test], y[~test], trips[~test])
            scores[test] = make_model().fit(X[~test], y[~test]).predict_proba(X[test])[:, 1]
        predicted[test] = scores[test] >= best_f1_threshold(y[~test], train_scores)

    return scores, predicted


def evaluate(df, columns, make_model=None):
    scores, predicted = predict_held_out(df, columns, make_model)
    y, trips = df.label.to_numpy(), df.trip_id.to_numpy()
    per_trip = {}
    for trip in np.unique(trips):
        t = trips == trip
        per_trip[trip] = {"windows": int(t.sum()), "pothole_windows": int(y[t].sum()),
                          **rounded({"roc_auc": roc_auc_score(y[t], scores[t]),
                                     "average_precision": average_precision_score(y[t], scores[t]),
                                     **decision_metrics(y[t], predicted[t])})}
    return {**rounded({"roc_auc": roc_auc_score(y, scores),
                       "average_precision": average_precision_score(y, scores),
                       **decision_metrics(y, predicted)}),
            "confusion_tn_fp_fn_tp": confusion_matrix(y, predicted).ravel().tolist(),
            "per_trip": per_trip}


def main():
    df = load()
    results = {
        "windows": len(df),
        "pothole_windows": int(df.label.sum()),
        "trips": int(df.trip_id.nunique()),
        "always_negative_accuracy": round(float(1 - df.label.mean()), 3),
        "models": {
            "rms_threshold": evaluate(df, ["accel_rms"]),
            "speed_only": evaluate(df, ["mean_speed"]),
            "logistic_regression": evaluate(df, FEATURES, logistic),
            "random_forest": evaluate(df, FEATURES, forest),
        },
    }
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")

    table = pd.DataFrame(results["models"]).T.drop(columns=["confusion_tn_fp_fn_tp", "per_trip"])
    print(table.to_string())
    for name, result in results["models"].items():
        print(f"\n{name}, each trip held out")
        print(pd.DataFrame(result["per_trip"]).T.to_string())
    print(f"\nAlways predicting 'no pothole' scores {results['always_negative_accuracy']} accuracy.")


if __name__ == "__main__":
    main()
