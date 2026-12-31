"""Closed, smooth tracks and vectorized 2D geometry."""
from dataclasses import dataclass
import numpy as np


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


TRACKS = {
    "club": [(0, 0), (40, -12), (80, -8), (108, 15), (110, 47),
             (88, 66), (64, 56), (41, 45), (14, 65), (-20, 57),
             (-34, 30), (-24, 8)],
    "oval": [(0, 0), (38, -4), (75, 0), (91, 22), (76, 45),
             (38, 49), (0, 45), (-17, 22)],
    "technical": [(0, 0), (31, -9), (65, 1), (84, 23), (68, 41),
                  (45, 36), (31, 51), (49, 70), (28, 86),
                  (-4, 79), (-25, 56), (-16, 35), (-30, 15)],
}


@dataclass
class Projection:
    s: float
    lateral: float
    heading: float
    point: np.ndarray
    distance: float


class Track:
    def __init__(self, name="club", half_width=6.0, samples=16):
        if name not in TRACKS:
            raise ValueError(f"Unknown track {name!r}")
        if half_width <= 1.2 or samples < 3:
            raise ValueError("Track width or sampling is too small")
        self.name = name
        self.half_width = float(half_width)
        controls = np.array(TRACKS[name], dtype=np.float64)
        points = []
        for i in range(len(controls)):
            p0, p1, p2, p3 = (controls[(i + k) % len(controls)]
                              for k in (-1, 0, 1, 2))
            for t in np.arange(samples) / samples:
                points.append(0.5 * ((2*p1) + (-p0+p2)*t +
                              (2*p0-5*p1+4*p2-p3)*t*t +
                              (-p0+3*p1-3*p2+p3)*t*t*t))
        self.points = np.asarray(points)
        self.vectors = np.roll(self.points, -1, axis=0) - self.points
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.tangents = self.vectors / self.lengths[:, None]
        self.cumulative = np.r_[0.0, np.cumsum(self.lengths)]
        self.length = float(self.cumulative[-1])
        # Offset along a smoothly averaged normal to form the road boundaries.
        tangent = self.tangents + np.roll(self.tangents, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        self.left = self.points + self.half_width * normal
        self.right = self.points - self.half_width * normal
        self.boundary_a = np.concatenate((self.left, self.right))
        self.boundary_b = np.concatenate((np.roll(self.left, -1, axis=0),
                                          np.roll(self.right, -1, axis=0)))
        self.boundary_v = self.boundary_b - self.boundary_a

    def project(self, position):
        pos = np.asarray(position, dtype=np.float64)
        offsets = pos - self.points
        t = np.clip(np.einsum("ij,ij->i", offsets,
                    self.vectors) / self.lengths**2, 0, 1)
        nearest = self.points + t[:, None] * self.vectors
        diff = pos - nearest
        dist2 = np.einsum("ij,ij->i", diff, diff)
        i = int(np.argmin(dist2))
        tangent = self.tangents[i]
        lateral = tangent[0] * diff[i, 1] - tangent[1] * diff[i, 0]
        return Projection(float(self.cumulative[i] + t[i]*self.lengths[i]) % self.length,
                          float(lateral), float(
                              np.arctan2(tangent[1], tangent[0])),
                          nearest[i], float(np.sqrt(dist2[i])))

    def at(self, s):
        s = float(s) % self.length
        i = min(int(np.searchsorted(self.cumulative, s,
                side="right") - 1), len(self.points)-1)
        t = (s - self.cumulative[i]) / self.lengths[i]
        point = self.points[i] + t*self.vectors[i]
        heading = np.arctan2(self.tangents[i, 1], self.tangents[i, 0])
        return point, float(heading)

    def raycast(self, origin, angles, max_range=35.0):
        """Return distances to the nearest boundary along world-space rays."""
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))
        q = self.boundary_a - np.asarray(origin)
        v = self.boundary_v
        den = dirs[:, None, 0]*v[None, :, 1] - dirs[:, None, 1]*v[None, :, 0]
        safe = np.abs(den) > 1e-9
        divisor = np.where(safe, den, 1.0)
        t = (q[:, 0]*v[:, 1] - q[:, 1]*v[:, 0])[None, :] / divisor
        u = (q[None, :, 0]*dirs[:, None, 1] -
             q[None, :, 1]*dirs[:, None, 0]) / divisor
        hits = safe & (t >= 0) & (t <= max_range) & (u >= 0) & (u <= 1)
        return np.min(np.where(hits, t, max_range), axis=1)

    def progress_delta(self, previous, current):
        return (current - previous + self.length/2) % self.length - self.length/2
