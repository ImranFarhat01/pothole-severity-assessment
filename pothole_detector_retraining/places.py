"""Group photos of the same place, then split by group.

Version 1 split by file name and then dropped every train or val photo that
looked like a held-out one. On the real data that removed 46% of them, because
both datasets are full of photos of one place taken moments apart. Version 2
finds the places first and keeps each one inside a single split.

The rules were fixed before any training and before any test score was seen:
1. Two photos are linked if enough keypoints agree (see lookalikes.py).
2. Linked photos form a group. Links can chain along a whole road, so the
   weakest strength in STRENGTHS whose largest group stays under MAX_GROUP is used.
3. Whole groups are dealt out to test, val and train. Groups above BIG_GROUP
   always go to train, so no single road dominates the scores.
4. Any train photo that still matches a held-out photo at the weakest strength
   is left out, and any val photo that matches a test photo.
"""
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from lookalikes import MIN_INLIERS, compare, describe, matches

SEED = 20261223
NEIGHBOURS = 15
STRENGTHS = (MIN_INLIERS, 35, 50, 80, 120, 200)
MAX_GROUP = 0.03
BIG_GROUP = 0.01
# Indian Roads needs no val part: the model and threshold are chosen on RDD2022 only.
SHARES = {"rdd": {"test": 0.20, "val": 0.10, "train": 0.70}, "ir": {"test": 0.20, "train": 0.80}}
RANK = {"train": 0, "val": 1, "test": 2}


def neighbour_pairs(idx, features, k=NEIGHBOURS):
    """Pairs of each image in idx with its most similar images."""
    pairs, k = set(), min(k, len(idx) - 1)
    for feats in features:
        f = feats[idx]
        for start in range(0, len(idx), 1000):
            sim = f[start:start + 1000] @ f.T
            sim[np.arange(len(sim)), start + np.arange(len(sim))] = -2
            for i, row in enumerate(np.argpartition(-sim, k - 1, axis=1)[:, :k]):
                a = int(idx[start + i])
                pairs |= {(min(a, int(idx[j])), max(a, int(idx[j]))) for j in row}
    return sorted(pairs)


def group(n, links):
    """Connected groups. Returns one group number per item."""
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = root(a), root(b)
        parent[max(ra, rb)] = min(ra, rb)
    return [root(i) for i in range(n)]


def choose_groups(n, evidence):
    """evidence: {(a, b): compare() result}. Returns (group per item, strength, sizes per strength)."""
    sizes = {}
    for strength in STRENGTHS:
        g = group(n, [p for p, e in evidence.items() if matches(e, strength)])
        largest = max(Counter(g).values())
        sizes[strength] = dict(places=len(set(g)), largest=largest)
        if largest <= max(MAX_GROUP * n, 5):
            break
    return g, strength, sizes


def deal(groups, positive, shares, rng):
    """Deal whole groups out so each split gets its share of pothole images, then of all images."""
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    units = [members[g] for g in sorted(members)]
    rng.shuffle(units)
    pos = lambda u: sum(positive[i] for i in u)
    units.sort(key=lambda u: (-pos(u), -len(u)))
    have_pos, have_all, out = Counter(), Counter(), {}
    total_pos, total = max(1, sum(positive)), len(groups)
    names = list(shares)
    for u in units:
        if len(u) > max(BIG_GROUP * total, 3):
            s = "train"
        elif pos(u):
            s = max(names, key=lambda k: 1 - have_pos[k] / (shares[k] * total_pos))
        else:
            s = max(names, key=lambda k: 1 - have_all[k] / (shares[k] * total))
        have_pos[s] += pos(u)
        have_all[s] += len(u)
        out.update(dict.fromkeys(u, s))
    return [out[i] for i in range(total)]


def related(paths, vectors, threads=8):
    """Group number per image at the weakest strength, for the confidence intervals.

    Indian Roads was split at a strict strength, so its groups are too fine for this:
    photos that still match are not independent and must be resampled together.
    """
    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(threads) as pool:
            desc = list(pool.map(describe, paths))
            pairs = neighbour_pairs(np.arange(len(paths)), (vectors, np.stack([d[0] for d in desc])))
            hits = pool.map(lambda p: matches(compare(desc[p[0]], desc[p[1]])), pairs)
            return group(len(paths), [p for p, hit in zip(pairs, hits) if hit])
    finally:
        cv2.setNumThreads(before)


def split_by_place(records, vectors, threads=8, random_pairs=2000):
    """Set r["split"] ("train", "val", "test" or "unused") and r["place"]. Returns facts for the report."""
    rng, facts, examples = random.Random(SEED), {}, []
    before = cv2.getNumThreads()
    cv2.setNumThreads(1)  # the pool already uses every core
    try:
        with ThreadPoolExecutor(threads) as pool:
            desc = list(pool.map(describe, [r["path"] for r in records]))
            thumbs = np.stack([d[0] for d in desc])
            run = lambda pairs: pool.map(lambda p: compare(desc[p[0]], desc[p[1]]), pairs)
            for source, shares in SHARES.items():
                idx = np.array([i for i, r in enumerate(records) if r["source"] == source])
                pairs, evidence = neighbour_pairs(idx, (vectors, thumbs)), {}
                for n, (p, e) in enumerate(zip(pairs, run(pairs)), 1):
                    if matches(e):
                        evidence[p] = e
                    if n % 1000 == 0 or n == len(pairs):
                        print(f"\r  {source}: compared {n}/{len(pairs)} pairs", end="", flush=True)
                print()
                # Random pairs almost never share a place, so their matches show the error rate.
                chance = [tuple(rng.sample(idx.tolist(), 2)) for _ in range(random_pairs)]
                wrong = sum(map(matches, run(chance)))

                local = {int(i): n for n, i in enumerate(idx)}
                links = {(local[a], local[b]): e for (a, b), e in evidence.items()}
                groups, strength, sizes = choose_groups(len(idx), links)
                split = deal(groups, [bool(records[i]["boxes"]) for i in idx], shares, rng)
                dropped = Counter()
                # Test first, so val photos that leave are no longer held out when train is checked.
                for held in ("test", "val"):
                    for a, b in links:
                        for x, y in ((a, b), (b, a)):
                            if split[y] == held and split[x] in RANK and RANK[split[x]] < RANK[held]:
                                dropped[split[x]] += 1
                                split[x] = "unused"
                for i, g, s in zip(idx, groups, split):
                    records[i].update(place=f"{source}_{g}", split=s)
                facts[source] = dict(images=len(idx), matching_pairs=len(links), strength_used=strength,
                                     groups_by_strength=sizes, left_out=dict(dropped),
                                     random_pairs_matching=f"{wrong} of {random_pairs}")
                keys = sorted(evidence)
                examples += rng.sample(keys, min(10, len(keys)))
    finally:
        cv2.setNumThreads(before)
    return facts, examples
