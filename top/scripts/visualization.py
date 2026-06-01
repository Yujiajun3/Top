"""Matplotlib 3D visualizer for an optimized MinCO trajectory."""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)


class TrajectoryVisualizer:
    """Samples a piecewise polynomial trajectory and draws it in 3D.

    ``coef_matrix`` is (N, 18): one row per segment, holding the 6 polynomial
    coefficients of x, y, z. ``time_array`` is the per-segment duration.
    """

    def __init__(self, coef_matrix, time_array):
        self.coef_matrix = coef_matrix
        self.time_array = time_array
        self.seg_num = self.time_array.shape[0]

        self.fig = plt.figure(figsize=(10, 10))
        self._do_show = True

    def sample_trajectory(self, num_samples):
        """Uniformly sample ``num_samples`` points per segment, return (M, 3)."""
        all_points = []
        for i in range(self.seg_num):
            coef = self.coef_matrix[i].reshape(3, 6)
            t_samples = np.linspace(0, self.time_array[i], num_samples)

            points = np.zeros((num_samples, 3))
            for j, t in enumerate(t_samples):
                powers = np.array([t**0, t**1, t**2, t**3, t**4, t**5])
                points[j] = np.array([np.dot(coef[0], powers),
                                      np.dot(coef[1], powers),
                                      np.dot(coef[2], powers)]).flatten()
            all_points.append(points)

        return np.concatenate(all_points)

    def plot_trajectory(self, num_samples=20):
        points = self.sample_trajectory(num_samples)

        self.ax1 = self.fig.add_subplot(111, projection='3d')
        self.ax1.scatter(points[:, 0], points[:, 1], points[:, 2], c='b', marker='o', s=1)
        self.ax1.set_xlabel('X')
        self.ax1.set_ylabel('Y')
        self.ax1.set_zlabel('Z')
        self._set_axis_limits(points)

    def _set_axis_limits(self, points):
        for set_lim, axis in ((self.ax1.set_xlim, 0),
                              (self.ax1.set_ylim, 1),
                              (self.ax1.set_zlim, 2)):
            lo, hi = np.min(points[:, axis]), np.max(points[:, axis])
            if lo == hi:  # a flat (e.g. z=0) trajectory: pad so the axis is valid
                lo, hi = lo - 0.5, hi + 0.5
            set_lim([lo, hi])

    def mute(self):
        self._do_show = False

    def unmute(self):
        self._do_show = True

    def show(self):
        if self._do_show:
            plt.tight_layout()
            plt.pause(1)
