#!/usr/bin/env python3
"""Plot TOP's ADMM convergence curves published on /top/convergence.

The C++ planner publishes, after each solve (when PlotConvergence is true),
a std_msgs/Float64MultiArray laid out as 3 x N = [primal residual; dual
residual; cost]. This node subscribes and (re)draws the curves with matplotlib.

Run it in the uv venv so matplotlib + a GUI backend are available:

    source /opt/ros/noetic/setup.bash
    source <ws>/devel/setup.bash          # provides rospy + std_msgs
    cd <ws>/src/Top/top
    uv run --python .venv python scripts/plot_convergence.py
"""
import rospy
from std_msgs.msg import Float64MultiArray
import matplotlib.pyplot as plt


class ConvergencePlotter:
    def __init__(self):
        self.fig, (self.ax_res, self.ax_cost) = plt.subplots(2, 1, figsize=(10, 8))
        self.fig.canvas.manager.set_window_title("TOP convergence")
        rospy.Subscriber("/top/convergence", Float64MultiArray, self._callback, queue_size=1)

    def _callback(self, msg):
        if len(msg.layout.dim) >= 2 and msg.layout.dim[1].size > 0:
            n = msg.layout.dim[1].size
        else:
            n = len(msg.data) // 3
        if n == 0:
            return
        data = list(msg.data)
        primal, dual, cost = data[0:n], data[n:2 * n], data[2 * n:3 * n]
        iters = list(range(n))

        self.ax_res.clear()
        self.ax_res.semilogy(iters, primal, label="primal residual")
        self.ax_res.semilogy(iters, dual, label="dual residual")
        self.ax_res.set_title("ADMM residual convergence")
        self.ax_res.set_xlabel("iteration")
        self.ax_res.set_ylabel("residual (log)")
        self.ax_res.legend()
        self.ax_res.grid(True, which="both", alpha=0.3)

        self.ax_cost.clear()
        self.ax_cost.plot(iters, cost, label="cost")
        self.ax_cost.set_title("cost convergence")
        self.ax_cost.set_xlabel("iteration")
        self.ax_cost.set_ylabel("cost")
        self.ax_cost.legend()
        self.ax_cost.grid(True, alpha=0.3)

        self.fig.tight_layout()
        self.fig.canvas.draw_idle()
        rospy.loginfo("convergence: %d iterations, final cost %.4f", n, cost[-1])


def main():
    rospy.init_node("top_convergence_plot")
    ConvergencePlotter()
    plt.ion()
    plt.show(block=False)
    rospy.loginfo("waiting for convergence data on /top/convergence ...")
    while not rospy.is_shutdown():
        plt.pause(0.1)


if __name__ == "__main__":
    main()
