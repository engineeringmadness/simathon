"""Per-frame 3D -> 2D projection (Taichi kernel) + per-particle colormaps.

Each frame the projection kernel rotates the frozen trails around Y (yaw) then
X (bob/pitch), applies perspective projection, and writes screen coords plus
per-point depth used for draw ordering. The camera frame (center, radius,
focal length, z-range) is derived from every trail at once so the particles
stay locked to one shared coordinate system on screen.

Colour is a function of each point's (constant) world z-height, computed once
per particle. Because the mirror (x, y, z) -> (-x, -y, z) leaves z untouched,
both trails share the same z values -- so an identical palette would render
them indistinguishable. Each particle therefore gets its own palette (viridis,
plasma), keeping the lobes distinct within a trail and the two particles
distinct from each other.
"""

import numpy as np
import taichi as ti

# matplotlib viridis stops (RGB 0-1), interpolated to a 256-entry LUT.
_VIRIDIS_STOPS = [
    (0.00, (0.267004, 0.004874, 0.329415)),
    (0.10, (0.282327, 0.092911, 0.412526)),
    (0.20, (0.253935, 0.265254, 0.529983)),
    (0.30, (0.206606, 0.361778, 0.553546)),
    (0.40, (0.163625, 0.471018, 0.558831)),
    (0.50, (0.127768, 0.566949, 0.550556)),
    (0.60, (0.134692, 0.658636, 0.517649)),
    (0.70, (0.266941, 0.748751, 0.440573)),
    (0.80, (0.477504, 0.821444, 0.318195)),
    (0.90, (0.741388, 0.873449, 0.149561)),
    (1.00, (0.993248, 0.906157, 0.143936)),
]

# matplotlib plasma stops (RGB 0-1), interpolated to a 256-entry LUT.
_PLASMA_STOPS = [
    (0.0, (0.050383, 0.029803, 0.527975)),
    (0.1, (0.253935, 0.014800, 0.616730)),
    (0.2, (0.417099, 0.009745, 0.658754)),
    (0.3, (0.578608, 0.056078, 0.637445)),
    (0.4, (0.716387, 0.145018, 0.547517)),
    (0.5, (0.821805, 0.262333, 0.535149)),
    (0.6, (0.899842, 0.409635, 0.395566)),
    (0.7, (0.957407, 0.562237, 0.267207)),
    (0.8, (0.993485, 0.729680, 0.156264)),
    (0.9, (0.985047, 0.899643, 0.164273)),
    (1.0, (0.940015, 0.975158, 0.131326)),
]

# One palette per particle, in seed order.
PALETTES = (_VIRIDIS_STOPS, _PLASMA_STOPS)


def build_lut(stops, size=256):
    stops_t = np.array([p[0] for p in stops], dtype=np.float32)
    rgb = np.array([p[1] for p in stops], dtype=np.float32)
    t = np.linspace(0.0, 1.0, size, dtype=np.float32)
    lut = np.empty((size, 3), dtype=np.float32)
    for c in range(3):
        lut[:, c] = np.interp(t, stops_t, rgb[:, c])
    return np.clip(lut * 255.0, 0.0, 255.0)


@ti.kernel
def project_kernel(
    trail: ti.types.ndarray(ndim=2, dtype=ti.f32),
    screen: ti.types.ndarray(ndim=2, dtype=ti.f32),
    n: ti.i32,
    yaw: ti.f32, pitch: ti.f32,
    focal: ti.f32, cam_dist: ti.f32,
    cx: ti.f32, cy: ti.f32, cz: ti.f32,
    half_w: ti.f32, half_h: ti.f32,
):
    cy_yaw = ti.cos(yaw)
    sy_yaw = ti.sin(yaw)
    cp = ti.cos(pitch)
    sp = ti.sin(pitch)
    for i in range(n):
        x = trail[i, 0] - cx
        y = trail[i, 1] - cy
        z = trail[i, 2] - cz
        x1 = x * cy_yaw + z * sy_yaw
        z1 = -x * sy_yaw + z * cy_yaw
        y1 = y
        x2 = x1
        y2 = y1 * cp - z1 * sp
        z2 = y1 * sp + z1 * cp
        depth = cam_dist + z2
        sx = focal * x2 / depth
        sy = focal * y2 / depth
        screen[i, 0] = sx + half_w
        screen[i, 1] = half_h - sy
        screen[i, 2] = depth


class Renderer:
    def __init__(self, trails, width, height):
        self.trails = np.ascontiguousarray(trails, dtype=np.float32)
        self.m = self.trails.shape[0]
        self.n = self.trails.shape[1]
        self.half_w = width / 2.0
        self.half_h = height / 2.0

        flat = self.trails.reshape(-1, 3)
        z = flat[:, 2]
        self.z_min = float(z.min())
        self.z_max = float(z.max())
        self.z_span = max(self.z_max - self.z_min, 1e-6)

        # Shared camera frame, derived from every trail so the particles stay
        # locked to the same coordinate system on screen.
        self.center = flat.mean(axis=0).astype(np.float32)
        rel = flat - self.center
        max_r = float(np.sqrt((rel ** 2).sum(axis=1)).max())

        self.cam_dist = max_r * 3.0
        d_near = self.cam_dist - max_r
        half = min(width, height) / 2.0
        self.focal = 0.9 * half * d_near / max(max_r, 1e-6)

        self.luts = [build_lut(stops) for stops in PALETTES]
        self.color_lists = []
        for p in range(self.m):
            lut = self.luts[p % len(self.luts)]
            zn = (self.trails[p, :, 2] - self.z_min) / self.z_span
            idx = np.clip((zn * 255.0).astype(np.int32), 0, 255)
            colors = lut[idx].astype(np.uint8)
            self.color_lists.append(
                [(int(c[0]), int(c[1]), int(c[2])) for c in colors])

        self.screen = np.zeros((self.m, self.n, 3), dtype=np.float32)
        # Flat views of both arrays so a single kernel call covers every
        # particle. Looping per particle meant one kernel launch -- and one CPU
        # thread sync -- per particle, every frame.
        self.trails_flat = self.trails.reshape(-1, 3)
        self.screen_flat = self.screen.reshape(-1, 3)

    def project(self, yaw, pitch):
        project_kernel(
            self.trails_flat, self.screen_flat, self.m * self.n,
            yaw, pitch, self.focal, self.cam_dist,
            float(self.center[0]), float(self.center[1]), float(self.center[2]),
            self.half_w, self.half_h,
        )
        return self.screen

    def project_points(self, points3d, yaw, pitch):
        pts = np.ascontiguousarray(points3d, dtype=np.float32)
        m = pts.shape[0]
        screen = np.zeros((m, 3), dtype=np.float32)
        project_kernel(
            pts, screen, m,
            yaw, pitch, self.focal, self.cam_dist,
            float(self.center[0]), float(self.center[1]), float(self.center[2]),
            self.half_w, self.half_h,
        )
        return screen
