"""
3D surface of one pothole, whatever its depth came from.

A Surface is a grid of heights in centimetres with road level at 0. It is made by

    from_heights()   a measured height grid, such as a laser scan
    from_photo()     one photo plus one depth in cm; the shape is drawn, not measured

and everything after that (volume, cross-sections, point cloud) works the same for
both. `depth_source` travels with the surface, so a picture or file can always say
whether its depth was measured. A new way of measuring depth needs a line in
DEPTH_SOURCES and a call to one of the two functions.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from road_geometry import DEFAULT_CAMERA, box_geometry, ground_to_image

# key: (was the depth measured?, was the shape measured?, wording)
DEPTH_SOURCES = {
    "size_estimate": (False, False, "depth estimated from the size, not measured"),
    "tape": (True, False, "deepest point measured on site, shape drawn"),
    "video": (True, True, "measured from several video frames"),
    "laser": (True, True, "measured by laser"),
}

MARGIN = 0.25               # Road shown around the hole, as a share of its size
UNKNOWN_LENGTH_RATIO = 1.24 # Length / width used when the length cannot be worked out: CARD median

# Drawn shape: depth just inside the edge, and how it deepens towards the middle. Close to
# the usual shape of the laser-measured holes in streamlit_app/assets/measured_potholes.json.
EDGE_SHARE = 0.20
DEEPENING = 0.75


@dataclass(frozen=True)
class Surface:
    x_cm: np.ndarray            # Across the road, left to right
    y_cm: np.ndarray            # Along the road, near to far
    z_cm: np.ndarray            # Height, shape (len(y), len(x)); road level is 0
    inside: np.ndarray          # True inside the hole
    depth_cm: float             # Deepest point
    depth_source: str
    colour: np.ndarray | None = None     # RGB from the photo, same grid
    length_known: bool = True

    @property
    def depth_is_measured(self):
        return DEPTH_SOURCES[self.depth_source][0]

    @property
    def shape_is_measured(self):
        return DEPTH_SOURCES[self.depth_source][1]

    @property
    def source_text(self):
        return DEPTH_SOURCES[self.depth_source][2]

    @property
    def volume_litres(self):
        cell = (self.x_cm[1] - self.x_cm[0]) * (self.y_cm[1] - self.y_cm[0])
        return float(np.clip(-self.z_cm[self.inside], 0, None).sum() * cell / 1000.0)

    def sections(self):
        """Heights along the two lines through the deepest point: (across, along)."""
        depth = np.where(self.inside, -self.z_cm, -np.inf)
        row, col = np.unravel_index(int(np.argmax(depth)), depth.shape)
        return self.z_cm[row, :], self.z_cm[:, col]

    def ply(self):
        """Point cloud as the text of a .ply file, in centimetres."""
        x, y = np.meshgrid(self.x_cm, self.y_cm)
        colour = np.full((*self.z_cm.shape, 3), 128) if self.colour is None else self.colour
        header = ["ply", "format ascii 1.0", f"comment {self.source_text}", "comment units: cm",
                  f"element vertex {self.z_cm.size}", "property float x", "property float y", "property float z",
                  "property uchar red", "property uchar green", "property uchar blue", "end_header"]
        points = np.column_stack([x.ravel(), y.ravel(), self.z_cm.ravel()])
        lines = [f"{px:.3f} {py:.3f} {pz:.3f} {r} {g} {b}"
                 for (px, py, pz), (r, g, b) in zip(points, colour.reshape(-1, 3).astype(int))]
        return "\n".join(header + lines) + "\n"


def from_heights(x_cm, y_cm, z_cm, inside, depth_source, depth_cm=None, colour=None):
    """A surface whose heights were measured."""
    z_cm, inside = np.asarray(z_cm, dtype=float), np.asarray(inside, dtype=bool)
    if depth_cm is None:
        depth_cm = float(-z_cm[inside].min())
    return Surface(np.asarray(x_cm, dtype=float), np.asarray(y_cm, dtype=float), z_cm, inside,
                   float(depth_cm), depth_source, colour)


def bowl(inside, texture=None, roughness=0.0):
    """Drawn shape inside an outline: 0 at road level, 1 at the deepest point."""
    padded = np.pad(inside.astype(np.uint8), 1)     # The hole may touch the edge of the grid
    from_edge = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    if from_edge.max() == 0:
        return np.zeros(inside.shape)
    share = from_edge / from_edge.max()
    shape = EDGE_SHARE + (1 - EDGE_SHARE) * share ** DEEPENING
    if texture is not None and roughness > 0:
        shape = shape * (1 + roughness * texture)
    shape = np.where(inside, np.clip(shape, 0, None), 0.0)
    return shape / shape.max()       # The deepest point is exactly the depth that was given


def solid_outline(mask):
    """The largest part of a mask with its gaps filled: a hole has no islands at road level."""
    parts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid = np.zeros(mask.shape, np.uint8)
    if parts:
        cv2.drawContours(solid, [max(parts, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return solid


def from_photo(image_bgr, box, mask, depth_cm, depth_source="size_estimate",
               camera=DEFAULT_CAMERA, grid=50, roughness=0.0):
    """
    Surface for one detected pothole, seen from straight above.

    The photo is laid flat on the road with the camera geometry, so width and length
    are to scale. `mask` marks the hole inside the box. The outline comes from the
    photo; the shape inside it is a smooth bowl, `roughness` only adds texture for looks.
    Returns None when the box cannot lie on the road.
    """
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    geometry = box_geometry((y1 + y2) / 2 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h, img_w, img_h, camera)
    if geometry is None:
        return None
    width = geometry.width_m
    length = geometry.length_m if geometry.reliable else width * UNKNOWN_LENGTH_RATIO
    across = np.linspace(-0.5 - MARGIN, 0.5 + MARGIN, grid)      # Shares of the width
    along = np.linspace(-MARGIN, 1 + MARGIN, grid)               # Shares of the length

    if geometry.reliable:
        # Follow the road plane. The nearest rows may fall below the photo, so its edge is repeated.
        near = geometry.distance_m
        distance = np.maximum(near + along * length, 0.05)
        # The sides of a box spread apart with distance, so cover its near and its far corners.
        tilt = np.radians(camera.tilt_deg or 0.0)
        corners = [(x / img_w - 0.5) / camera.focal_norm * (d * np.cos(tilt) + camera.height_m * np.sin(tilt))
                   for x in (x1, x2) for d in (near, near + length)]
        centre = (min(corners) + max(corners)) / 2
        across = across * (max(corners) - min(corners)) / width
        u, v = ground_to_image(centre + across[None, :] * width, distance[:, None], img_w, img_h, camera)
        u, v = np.broadcast_to(u, (grid, grid)) * img_w, np.broadcast_to(v, (grid, grid)) * img_h
    else:
        u, v = np.meshgrid((x1 + x2) / 2 + across * (x2 - x1), y2 - along * (y2 - y1))
    u, v = u.astype(np.float32), v.astype(np.float32)

    whole_mask = np.zeros((img_h, img_w), np.uint8)
    whole_mask[y1:y2, x1:x2] = solid_outline(mask)
    inside = cv2.remap(whole_mask, u, v, cv2.INTER_LINEAR, borderValue=0) > 127
    if not inside.any():
        inside = (across[None, :] / 0.5) ** 2 + ((along[:, None] - 0.5) / 0.5) ** 2 <= 1
    seen = cv2.remap(image_bgr, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grey = cv2.cvtColor(seen, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    texture = cv2.GaussianBlur(grey, (7, 7), 0) - grey

    return Surface(across * width * 100, along * length * 100, -depth_cm * bowl(inside, texture, roughness * 4),
                   inside, float(depth_cm), depth_source, cv2.cvtColor(seen, cv2.COLOR_BGR2RGB), geometry.reliable)


def load_measured(path):
    """Laser-measured potholes saved by depth_validation/export_surfaces.py."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    potholes = []
    for entry in data["potholes"]:
        surface = from_heights(entry["x_cm"], entry["y_cm"], entry["z_cm"], entry["inside"], "laser", entry["depth_cm"])
        potholes.append((entry, surface))
    return data["credit"], potholes
