"""Reads RSRD photos and laser points, and finds dips in the scanned road."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

from laser_measure import fit_plane

WIDTH, HEIGHT = 960, 540

# Half-size camera values and laser-to-camera position from the dataset's
# development kit (github.com/ztsrxh/RSRD_dev_toolkit, MIT licence).
_MARCH = {"focal": 1004.7787, "cx": 498.2207, "cy": 259.5176, "T": (0.0014, 0.0705, -0.0207),
          "R": ((-1.0, -0.0042, 0.0031), (-0.0032, 0.0348, -0.9994), (0.0040, -0.9994, -0.0348))}
_APRIL = {"focal": 1001.4616, "cx": 499.2294, "cy": 260.0799, "T": (0.0078, 0.0698, -0.0276),
          "R": ((-1.0, 0.0016, 0.0035), (-0.0034, 0.0336, -0.9994), (-0.0017, -0.9994, -0.0336))}

GRID_M = 0.05
SEARCH_M = (1.7, 7.0)        # Beyond about 7 m the authors report lower laser accuracy
SEARCH_SIDE_M = 1.9
BACKGROUND_M = 1.5           # A dip is compared with the usual road height this far around it
DIP_M = 0.012
SMALLEST_M = 0.10
LARGEST_M = 1.5


@dataclass
class Frame:
    name: str                # Time stamp, such as 20230408023215.400
    points: np.ndarray       # Laser points in the camera frame (m), y down
    pixels: np.ndarray
    focal: float
    cx: float
    cy: float

    @property
    def seconds(self):
        return datetime.strptime(self.name, "%Y%m%d%H%M%S.%f").timestamp()


def read_points(path):
    data = Path(path).read_bytes()
    header, _, body = data.partition(b"DATA binary\n")
    if b"FIELDS x y z\n" not in header or b"SIZE 4 4 4\n" not in header:
        raise ValueError(f"{path} is not in the expected laser format")
    return np.frombuffer(body, "<f4").reshape(-1, 3).astype(float)


def load_frame(data_dir, name):
    camera = _MARCH if name.startswith("202303") else _APRIL
    points = read_points(Path(data_dir) / "pcd" / f"{name}.pcd") @ np.array(camera["R"]).T + camera["T"]
    points = points[points[:, 2] > 0.5]
    pixels = camera["focal"] * points[:, :2] / points[:, 2:] + (camera["cx"], camera["cy"])
    seen = (pixels >= 0).all(axis=1) & (pixels[:, 0] < WIDTH) & (pixels[:, 1] < HEIGHT)
    return Frame(name, points[seen], pixels[seen], camera["focal"], camera["cx"], camera["cy"])


def road_plane(points):
    near = points[(np.abs(points[:, 0]) < 1.5) & (points[:, 2] < 8)]
    return fit_plane(near, tolerance=0.03)[0] if len(near) >= 500 else None


def find_dips(points, plane):
    """Patches that lie clearly below the road around them, as masks over the points."""
    across, along = points @ plane.right, points @ plane.forward
    used = (np.abs(across) < SEARCH_SIDE_M) & (along > SEARCH_M[0]) & (along < SEARCH_M[1])
    shape = (int((SEARCH_M[1] - SEARCH_M[0]) / GRID_M) + 1, int(2 * SEARCH_SIDE_M / GRID_M) + 1)
    row = np.where(used, (along - SEARCH_M[0]) / GRID_M, 0).astype(int)
    col = np.where(used, (across + SEARCH_SIDE_M) / GRID_M, 0).astype(int)
    cell = row * shape[1] + col
    count = np.bincount(cell[used], minlength=shape[0] * shape[1]).reshape(shape)
    total = np.bincount(cell[used], plane.below(points[used]), shape[0] * shape[1]).reshape(shape)
    if not count.any():
        return []
    # Laser lines leave gaps, so an empty cell takes the height of its nearest neighbour.
    height = total / np.maximum(count, 1)
    empty, nearest = ndimage.distance_transform_edt(count == 0, return_indices=True)
    height = ndimage.gaussian_filter(height[tuple(nearest)], 0.7)
    height[empty > 0.25 / GRID_M] = np.nan
    size = int(BACKGROUND_M / GRID_M) | 1
    filled = np.where(np.isnan(height), np.nanmedian(height), height)
    low = np.nan_to_num(height - ndimage.median_filter(filled, size, mode="nearest"), nan=0) > DIP_M

    labels, _ = ndimage.label(low, np.ones((3, 3)))
    masks = []
    for number, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        length, width = ((s.stop - s.start) * GRID_M for s in (rows, cols))
        at_edge = rows.start == 0 or cols.start == 0 or rows.stop == shape[0] or cols.stop == shape[1]
        if at_edge or min(length, width) < SMALLEST_M or max(length, width) > LARGEST_M:
            continue
        mask = used & (labels[row, col] == number)
        if mask.sum() >= 20:
            masks.append(mask)
    return masks
