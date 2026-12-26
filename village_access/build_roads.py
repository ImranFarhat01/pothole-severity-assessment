"""Build results/candidate_roads.csv: how many people each rural road of Madhya Pradesh cuts off.

    git clone --depth 1 https://github.com/datameet/pmgsy-geosadak        # 2.5 GB
    python village_access/build_roads.py --pmgsy pmgsy-geosadak/data --work data/village_access

The open map (Overture, about 1 GB of reads) is saved in the work folder. Overture removes old
releases, so --release may need a newer one, which can change the open-map columns slightly.
Needs about 12 GB of memory. Packages: requirements.txt in this folder.
"""
import argparse
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import igraph as ig
import numpy as np
import pandas as pd
import pyproj
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
STATE, METRES = "MadhyaPradesh", 32643
BOX = (73.5, 20.6, 83.3, 27.4)
BUCKET = "https://overturemaps-us-west-2.s3.amazonaws.com/"
NOT_FOR_CARS = ["footway", "steps", "path", "pedestrian", "cycleway", "bridleway"]
SPACING, JOIN, SNAP, MATCH = 50, 60, 500, 30  # metres
MIN_KM, MIN_PEOPLE, MIN_ROADS = 1, 100, 10


def layer(pmgsy, work, name):
    folder = work / name
    if not folder.exists():
        zipfile.ZipFile(pmgsy / name / f"{STATE}.zip").extractall(folder)
    return gpd.read_file(next(folder.rglob("*.shp")))


def download_open_map(release, target):
    import fsspec
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    prefix = f"release/{release}/theme=transportation/type=segment/"
    listing = urllib.request.urlopen(f"{BUCKET}?list-type=2&prefix={prefix}").read().decode()
    keys = re.findall(r"<Key>(.*?)</Key>", listing)
    if not keys:
        raise SystemExit(f"Overture release {release} is gone. Pass a newer --release.")
    http = fsspec.filesystem("http")

    def groups(key):
        meta = pq.ParquetFile(http.open(BUCKET + key, block_size=2 ** 20)).metadata
        names = [meta.row_group(0).column(i).path_in_schema for i in range(meta.num_columns)]
        column = {n: names.index("bbox." + n) for n in ("xmin", "xmax", "ymin", "ymax")}
        found = []
        for r in range(meta.num_row_groups):
            s = {n: meta.row_group(r).column(i).statistics for n, i in column.items()}
            if (s["xmin"].min <= BOX[2] and s["xmax"].max >= BOX[0]
                    and s["ymin"].min <= BOX[3] and s["ymax"].max >= BOX[1]):
                found.append((key, r))
        return found

    def read(group):
        f = pq.ParquetFile(http.open(BUCKET + group[0], block_size=2 ** 23, cache_type="readahead"))
        t = f.read_row_group(group[1], columns=["geometry", "bbox", "subtype", "class", "subclass", "connectors"])
        b = t["bbox"].combine_chunks()
        inside = pc.and_(pc.and_(pc.less(b.field("xmin"), BOX[2]), pc.greater(b.field("xmax"), BOX[0])),
                         pc.and_(pc.less(b.field("ymin"), BOX[3]), pc.greater(b.field("ymax"), BOX[1])))
        return t.filter(pc.and_(inside, pc.equal(t["subtype"], "road"))).drop(["bbox", "subtype"])

    with ThreadPoolExecutor(24) as pool:
        wanted = [g for found in pool.map(groups, keys) for g in found]
    with ThreadPoolExecutor(8) as pool:
        pq.write_table(pa.concat_tables(list(pool.map(read, wanted))), target)


def open_network(path):
    """Edges between junctions of the open map: end points, lengths and node positions."""
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    kind, sub = t["class"].to_pandas(), t["subclass"].to_pandas()
    t = t.filter((~kind.isin(NOT_FOR_CARS) & ~sub.isin(["driveway", "parking_aisle"])).to_numpy())
    lines = shapely.from_wkb(t["geometry"].combine_chunks().to_numpy(zero_copy_only=False))
    project = pyproj.Transformer.from_crs(4326, METRES, always_xy=True)
    lines = shapely.transform(lines, lambda c: np.column_stack(project.transform(c[:, 0], c[:, 1])))
    joints = t["connectors"].combine_chunks()
    line = np.repeat(np.arange(len(lines)), np.diff(joints.offsets.to_numpy()))
    flat = joints.flatten()
    name, at = flat.field("connector_id").to_numpy(zero_copy_only=False), flat.field("at").to_numpy()
    order = np.lexsort((at, line))
    name, at, line = name[order], at[order], line[order]
    names, node = np.unique(name, return_inverse=True)
    length = shapely.length(lines)
    xy = np.zeros((len(names), 2))
    xy[node] = shapely.get_coordinates(shapely.line_interpolate_point(lines[line], at * length[line]))
    keep = (line[1:] == line[:-1]) & (node[1:] != node[:-1])
    return node[:-1][keep], node[1:][keep], xy


def government_network(roads):
    """The source lines are not joined, so points every 50 m are merged within 60 m, longest road first."""
    parts = roads.explode(index_parts=False)
    parts = parts[parts.length > 1]
    parts = parts.iloc[np.argsort(-parts.length.values)]
    lines, length = parts.geometry.values, parts.length.to_numpy()
    count = np.maximum(np.ceil(length / SPACING).astype(int), 1) + 1
    road = np.repeat(np.arange(len(lines)), count)
    along = np.concatenate([np.linspace(0, x, k) for x, k in zip(length, count)])
    xy = shapely.get_coordinates(shapely.line_interpolate_point(lines[road], along))
    distance, near = cKDTree(xy).query(xy, k=12, distance_upper_bound=JOIN, workers=-1)
    near = np.where(np.isfinite(distance), near, 0)
    rank = np.where(np.isfinite(distance), road[near], 10 ** 9)
    merged, stand_in = rank.min(1) < road, np.arange(len(xy))
    stand_in[merged] = near[merged, rank.argmin(1)[merged]]
    while (stand_in[stand_in] != stand_in).any():
        stand_in = stand_in[stand_in]
    first = np.flatnonzero(road[1:] == road[:-1])
    a, b = stand_in[first], stand_in[first + 1]
    untouched = (a == first) & (b == first + 1)
    keep = (untouched | (road[a] != road[b])) & (a != b)
    a, b = a[keep], b[keep]
    unused = np.ones(len(xy), bool)
    unused[a] = unused[b] = False
    xy[unused] = 1e9
    return a, b, xy, parts.index.to_numpy()[road[first[keep]]]


def people_cut_off(a, b, xy, villages, people):
    """People who lose the main looped network if one edge is lost. Zero for edges with a way around."""
    n = len(xy)
    part = np.array(ig.Graph(n=n, edges=np.column_stack([a, b])).connected_components().membership)
    graph = ig.Graph(n=n, edges=np.column_stack([a, b]))
    main = np.bincount(part).argmax()
    nodes = np.flatnonzero(part == main)
    distance, i = cKDTree(xy[nodes]).query(villages)
    near, node = distance <= SNAP, nodes[i]
    bridge = np.zeros(len(a), bool)
    bridge[graph.bridges()] = True
    loops = np.array(ig.Graph(n=n, edges=np.column_stack([a, b])[~bridge]).connected_components().membership)
    edge = np.flatnonzero(bridge)
    edge = edge[part[a[edge]] == main]
    u, v, k = loops[a[edge]], loops[b[edge]], loops.max() + 1
    root = np.bincount(loops[nodes]).argmax()
    tree = coo_matrix((np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])), shape=(k, k)).tocsr()
    order, parent = breadth_first_order(tree, root)
    total = np.zeros(k)
    np.add.at(total, loops[node[near]], people[near])
    for x in order[:0:-1]:
        total[parent[x]] += total[x]
    cut = np.zeros(len(a))
    cut[edge] = total[np.where(parent[u] == v, u, v)]
    return cut


def open_map_on_roads(roads, a, b, xy, cut):
    """Largest open-map value along each government road, and the share of it the open map covers."""
    count = np.maximum((roads.length.to_numpy() / 100).astype(int), 1) + 1
    road = np.repeat(np.arange(len(roads)), count)
    along = np.concatenate([np.linspace(0, 1, k) for k in count])
    points = shapely.line_interpolate_point(roads.geometry.values[road], along, normalized=True)
    tree = shapely.STRtree(shapely.linestrings(np.stack([xy[a], xy[b]], 1)))
    point, edge = tree.query_nearest(points, max_distance=MATCH, all_matches=False)
    value, hit = np.zeros(len(road)), np.zeros(len(road))
    value[point], hit[point] = cut[edge], 1
    groups = pd.DataFrame({"value": value, "hit": hit}).groupby(road)
    return groups.value.max().to_numpy(), groups.hit.mean().to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pmgsy", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("data/village_access"))
    parser.add_argument("--release", default="2026-12-16.0")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "candidate_roads.csv")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    villages = layer(args.pmgsy, args.work, "Habitation")
    villages = villages[villages.geometry.x.between(73, 90) & villages.geometry.y.between(20, 28)].to_crs(METRES)
    at, people = shapely.get_coordinates(villages.geometry.values), villages.TOT_POPULA.fillna(0).to_numpy(float)
    roads = layer(args.pmgsy, args.work, "Road_DRRP").to_crs(METRES)

    a, b, xy, road = government_network(roads)
    cut = pd.Series(people_cut_off(a, b, xy, at, people)).groupby(road).max()
    saved = args.work / f"overture_{args.release}.parquet"
    if not saved.exists():
        download_open_map(args.release, saved)
    a, b, xy = open_network(saved)
    open_cut, cover = open_map_on_roads(roads, a, b, xy, people_cut_off(a, b, xy, at, people))

    table = pd.DataFrame({
        "road_id": roads.ER_ID, "block_id": roads.BLOCK_ID, "district_id": roads.DISTRICT_I,
        "km": (roads.length / 1000), "people_cut_off": cut.reindex(roads.index).fillna(0),
        "people_cut_off_open_map": open_cut, "open_map_cover": cover})
    rural = roads.RoadCatego.str.startswith("RR").fillna(False) | roads.RoadCatego.isin(["MDR", "OT"])
    table = table[rural].sort_values(["people_cut_off", "km"], ascending=False).drop_duplicates("road_id")
    table = table[(table.km >= MIN_KM) & (table.people_cut_off >= MIN_PEOPLE)]
    table = table[table.groupby("block_id").road_id.transform("size") >= MIN_ROADS]
    table = table.astype({"people_cut_off": int, "people_cut_off_open_map": int}).round({"km": 3, "open_map_cover": 2})
    table.sort_values(["block_id", "road_id"]).to_csv(args.out, index=False)
    print(f"{len(table)} roads in {table.block_id.nunique()} blocks, saved to {args.out}")


if __name__ == "__main__":
    main()
