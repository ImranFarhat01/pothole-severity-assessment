"""Which road map fits roads found by computer in satellite photos? Rules: MAP_CHECK_PLAN.md.

    python village_access/map_check.py --pmgsy pmgsy-geosadak/data --work data/village_access --detected IND.parquet

IND.parquet (775 MB): Microsoft road detections, ODbL, from source.coop/nlebovits/microsoft-ml-road-detections.
Run build_roads.py first: it saves the open map in the work folder.
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

import build_roads as br

ONLY_WAY_KM = 1


def detected_roads(path, villages):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    file, found = pq.ParquetFile(path), []
    for r in range(file.metadata.num_row_groups):
        box = file.read_row_group(r, columns=["bbox"])["bbox"].combine_chunks()
        inside = pc.and_(pc.and_(pc.less(box.field("xmin"), br.BOX[2]), pc.greater(box.field("xmax"), br.BOX[0])),
                         pc.and_(pc.less(box.field("ymin"), br.BOX[3]), pc.greater(box.field("ymax"), br.BOX[1])))
        if pc.any(inside).as_py():
            found.append(file.read_row_group(r, columns=["geometry"])["geometry"].filter(inside).to_numpy())
    roads = gpd.GeoDataFrame(geometry=shapely.from_wkb(np.concatenate(found)), crs=4326).to_crs(br.METRES)
    # Only the state and 20 km around it, to fit in memory.
    middle = shapely.get_coordinates(shapely.centroid(roads.geometry.values))
    return roads[cKDTree(villages).query(middle, distance_upper_bound=20000)[0] <= 20000].reset_index(drop=True)


def points(lines, near=None, every=100):
    """Points along lines, kept only within 2 km of the chosen villages."""
    if near is not None:
        lines = lines[np.unique(shapely.STRtree(lines).query(near, predicate="intersects")[1])]
    length = shapely.length(lines)
    count = np.maximum((length / every).astype(int), 1)
    line = np.repeat(np.arange(len(lines)), count)
    along = (np.concatenate([np.arange(k) for k in count]) + 0.5) * (length / count)[line]
    return shapely.get_coordinates(shapely.line_interpolate_point(lines[line], along))


def near_share(p, lines, villages):
    p = p[cKDTree(villages).query(p, distance_upper_bound=2000)[0] <= 2000]
    hit = shapely.STRtree(lines).query_nearest(shapely.points(p), max_distance=br.MATCH, all_matches=False)[0]
    return round(len(np.unique(hit)) / len(p), 3), len(p)


def kappa(x, y):
    same = (x == y).mean()
    chance = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (same - chance) / (1 - chance)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pmgsy", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("data/village_access"))
    parser.add_argument("--detected", type=Path, required=True)
    parser.add_argument("--release", default="2026-12-16.0")
    args = parser.parse_args()

    v = br.layer(args.pmgsy, args.work, "Habitation")
    v = v[v.geometry.x.between(73, 90) & v.geometry.y.between(20, 28)].to_crs(br.METRES)
    at = shapely.get_coordinates(v.geometry.values)
    government = br.layer(args.pmgsy, args.work, "Road_DRRP").to_crs(br.METRES)
    detected = detected_roads(args.detected, at)
    print(len(detected), "detected roads,", round(detected.length.sum() / 1000), "km", flush=True)

    a, b, xy, _ = br.government_network(government[["geometry"]].reset_index(drop=True))
    on, km = {}, {}
    on["government"], km["government"] = br.km_of_only_road(a, b, xy, at)
    a, b, xy, span = br.open_network(args.work / f"overture_{args.release}.parquet")
    on["open"], km["open"] = br.km_of_only_road(a, b, xy, at, span["metres"])
    open_lines = span["lines"]
    a, b, xy, _ = br.government_network(detected)
    on["detected"], km["detected"] = br.km_of_only_road(a, b, xy, at)
    pd.DataFrame({"hab_id": v.HAB_ID, "district_id": v.DISTRICT_I, **{f"on_{m}": on[m] for m in on},
                  **{f"km_{m}": km[m].round(3) for m in km}}).to_csv(args.work / "village_only_road_km.csv", index=False)

    both = np.flatnonzero(on["government"] & on["open"])
    chosen = at[np.random.default_rng(1).choice(both, 3000, replace=False)]
    area = shapely.buffer(shapely.points(chosen), 2000)
    maps = {"government": government.geometry.explode(index_parts=False).values.to_numpy(), "open": open_lines}
    seen = detected.geometry.values.to_numpy()
    seen = seen[np.unique(shapely.STRtree(seen).query(area, predicate="intersects")[1])]
    moved = shapely.transform(seen, lambda c: c + 200)
    roads, seen_points = {}, points(seen)
    for name, lines in maps.items():
        lines = lines[~shapely.is_empty(lines)]
        p = points(lines, area)
        roads[name] = {"map roads that were detected": near_share(p, seen, chosen),
                       "same, detected roads moved 200 m": near_share(p, moved, chosen),
                       "detected roads that are on the map": near_share(seen_points, lines, chosen)}

    use = both[on["detected"][both]]
    only = {m: km[m][use] > ONLY_WAY_KM for m in km}
    district = pd.factorize(v.DISTRICT_I.to_numpy()[use])[0]
    rows = [np.flatnonzero(district == d) for d in range(district.max() + 1)]
    rng, draws = np.random.default_rng(1), []
    for _ in range(300):
        i = np.concatenate([rows[d] for d in rng.integers(len(rows), size=len(rows))])
        g, o = (kappa(only[m][i], only["detected"][i]) for m in ("government", "open"))
        draws.append((g, o, g - o))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0).round(3).tolist()
    value = [kappa(only[m], only["detected"]) for m in ("government", "open")]
    groups = {"both only way": only["government"] & only["open"], "government only": only["government"] & ~only["open"],
              "open only": ~only["government"] & only["open"], "neither": ~only["government"] & ~only["open"]}
    report = {
        "detected_roads": len(detected), "detected_km": round(detected.length.sum() / 1000),
        "villages_on_both_maps": len(both), "also_on_detected_map": len(use), "roads_share_and_points": roads,
        "only_way_share": {m: round(float(only[m].mean()), 3) for m in only},
        "kappa_with_detected": {m: [round(value[i], 3), low[i], high[i]] for i, m in enumerate(("government", "open"))},
        "kappa_difference_government_minus_open": [round(value[0] - value[1], 3), low[2], high[2]],
        "only_way_on_all_three_maps": int((only["government"] & only["open"] & only["detected"]).sum()),
        "kappa_between_the_two_maps": round(kappa(only["government"], only["open"]), 3),
        "detected_shows_another_way_out": {k: {"villages": int(m.sum()), "share": round(float((~only["detected"][m]).mean()), 3)}
                                           for k, m in groups.items()}}
    (br.HERE / "results" / "map_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
