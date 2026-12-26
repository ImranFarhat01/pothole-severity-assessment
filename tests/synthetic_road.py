"""Draws photos of a made-up road with a pothole of known depth, for tests."""

import cv2
import numpy as np

FOCAL, HEIGHT = 1556.0, 1.82
SIZE = (2248, 2252)                       # Width, height, as in CARD
K = np.array([[FOCAL, 0, 1135.0], [0, FOCAL, 1122.0], [0, 0, 1]])


def _texture(shape, seed):
    """Speckle at several sizes, like asphalt."""
    rng = np.random.default_rng(seed)
    total = np.zeros(shape, np.float32)
    for size, weight in ((1, 1.0), (3, 1.0), (9, 0.8), (40, 0.8)):
        small = rng.normal(size=(shape[0] // size + 2, shape[1] // size + 2)).astype(np.float32)
        total += weight * cv2.resize(small, None, fx=size, fy=size, interpolation=cv2.INTER_CUBIC)[:shape[0], :shape[1]]
    total /= total.std()
    return np.clip(110 + 22 * total, 0, 255).astype(np.uint8)


class SyntheticRoad:
    CELL = 0.005

    def __init__(self, depth_m=0.05, width_m=0.5, length_m=0.6, centre=(0.4, 12.0), crown=0.02, seed=0):
        self.depth, self.width, self.length = depth_m, width_m, length_m
        self.centre, self.crown = centre, crown
        self.road = _texture((5200, 2400), seed)          # 26 m long, 12 m wide
        self.wall = _texture((1000, 6000), seed + 1)
        self.rng = np.random.default_rng(seed + 2)

    def below(self, x, z):
        """Depth of the surface below the flat road, in metres."""
        r = np.sqrt(((x - self.centre[0]) / (self.width / 2)) ** 2 + ((z - self.centre[1]) / (self.length / 2)) ** 2)
        bowl = self.depth * np.clip((1.0 - r) / 0.45, 0, 1)      # Steep sides and a flat floor
        return bowl + self.crown * np.abs(x)

    def photo(self, driven, pitch=0.03, yaw=0.0, side=0.0):
        """Photo after `driven` metres. Returns the image and the world-to-camera rotation and centre."""
        cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        rotation = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
        centre = np.array([side, -HEIGHT, driven])
        v, u = np.mgrid[0:SIZE[1], 0:SIZE[0]].astype(np.float32)
        rays = np.stack([(u - K[0, 2]) / FOCAL, (v - K[1, 2]) / FOCAL, np.ones_like(u)], -1) @ rotation.astype(np.float32)
        image = np.full(SIZE[::-1], 200, np.uint8)
        # Walls 5 m to each side stand in for houses and trees.
        t = np.where(rays[..., 0] > 0, 5 - side, 5 + side) / np.maximum(np.abs(rays[..., 0]), 1e-6)
        wy, wz = centre[1] + t * rays[..., 1], driven + t * rays[..., 2]
        wall = cv2.remap(self.wall, (wz / 0.02 % 5990).astype(np.float32), ((wy + 8) / 0.02).astype(np.float32),
                         cv2.INTER_LINEAR, borderValue=200)
        image[t > 0] = wall[t > 0]
        down = rays[..., 1] > 0.02
        t = np.where(down, HEIGHT / np.maximum(rays[..., 1], 0.02), 0)
        for _ in range(25):
            x, z = side + t * rays[..., 0], driven + t * rays[..., 2]
            t = np.where(down, 0.5 * t + 0.5 * (HEIGHT + self.below(x, z)) / np.maximum(rays[..., 1], 0.02), 0)
        x, z = side + t * rays[..., 0], driven + t * rays[..., 2]
        road = cv2.remap(cv2.GaussianBlur(self.road, (3, 3), 0), ((x + 6) / self.CELL).astype(np.float32),
                         (z / self.CELL).astype(np.float32), cv2.INTER_LINEAR, borderValue=120)
        on_road = down & (np.abs(x) < 5) & (z < 25.5)
        image[on_road] = road[on_road]
        image[-120:, 500:1700] = 25                        # The car's own bonnet, the same in every photo
        noisy = image + self.rng.normal(0, 3, image.shape)
        jpeg = cv2.imencode(".jpg", np.clip(noisy, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        return cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE), rotation, centre

    def box(self, rotation, centre, slack=0.15):
        """Pixel box around the hole, a little loose like a hand-drawn one."""
        a = np.linspace(0, 2 * np.pi, 60)
        x = self.centre[0] + self.width / 2 * (1 + slack) * np.cos(a)
        z = self.centre[1] + self.length / 2 * (1 + slack) * np.sin(a)
        p = (np.column_stack([x, self.crown * np.abs(x), z]) - centre) @ rotation.T @ K.T
        p = p[:, :2] / p[:, 2:]
        return (*p.min(axis=0), *p.max(axis=0))
