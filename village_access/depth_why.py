"""After the depth test: is video depth worse because a wrong camera height counts once more? Not used for the decision."""
import json

import depth_test as dt
import ranking_test as rt


def main():
    table, card_road = dt.load()
    report = {}
    for error in (0.10, 0.05, 0.0):
        rt.HEIGHT_ERROR = error
        result = dt.run(table, card_road, repeats=60, seed=11)["results"]
        report[f"camera height error {error:.0%}"] = {c: r["video_depth_minus_fixed_depth"] for c, r in result.items()}
    (rt.HERE / "results" / "depth_why.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
