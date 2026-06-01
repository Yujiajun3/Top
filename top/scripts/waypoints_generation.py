"""Waypoint generators for the GPU TOP demo (all curves live on the z=0 plane)."""

import cupy as cp


class waypoints_generator:
    """Accumulates several route segments into one waypoint sequence.

    When a new segment does not start where the previous one ended, a short
    linear bridge is inserted so the concatenated route stays continuous.
    """

    def __init__(self):
        self._routes = cp.array([])

    def add_routes(self, routes: cp.array):
        if self._routes.shape[0] == 0:
            self._routes = routes
            return

        start = self._routes[-1]
        end = routes[0]
        if cp.linalg.norm(end - start) > 1e-2:
            t = cp.linspace(0, 1, 10)
            bridge = (1 - t[:, None]) * start + t[:, None] * end
            self._routes = cp.concatenate((self._routes, bridge))

        self._routes = cp.concatenate((self._routes, routes))

    def get_routes(self):
        return self._routes


def cycle(R=10, num_points_per_circle=200):
    """A circle of radius ``R``."""
    theta = cp.linspace(0, 2*cp.pi, num_points_per_circle)
    x = R * cp.cos(theta)
    y = R * cp.sin(theta)
    z = 0 * theta
    return cp.stack((x, y, z), axis=1)


def get_maxmin(pts, ori):
    """Max and min planar distance of ``pts`` from origin ``ori``."""
    dis = cp.sqrt((pts[:, 0] - ori[0])**2 + (pts[:, 1] - ori[1])**2)
    return (cp.max(dis), cp.min(dis))


def magic(n=20, r=1.0, num_points_per_circle=200):
    """An oscillating epicycloid-like curve used as the inner route."""
    theta = cp.linspace(0, 2*cp.pi, num_points_per_circle+1)
    x = 4*cp.cos(theta) - 1*cp.cos(n*theta)
    y = 4*cp.sin(theta) - 1*cp.sin(n*theta)
    z = 0 * theta
    return cp.stack((x, y, z), axis=1)
