"""GPU TOP demo: build a route, optimize it with the CuPy TopOptimizer, publish
the resulting MinCO trajectory on /trajectory and show it in 3D."""

import cupy as cp
import rospy
from top.msg import PolyTraj

from top_optimizer import TopOptimizer
from waypoints_generation import waypoints_generator, magic, cycle, get_maxmin
from visualization import TrajectoryVisualizer

# Sampled waypoint density of the demo route.
N = 500


def publish_poly_coff(pub, x, y, z, t):
    """Publish per-segment polynomial coefficients as a PolyTraj message."""
    msg = PolyTraj()
    msg.coef_x = x.tolist()
    msg.coef_y = y.tolist()
    msg.coef_z = z.tolist()
    msg.duration = t.tolist()
    msg.order = 5
    msg.start_time = rospy.Time.now()
    pub.publish(msg)


def build_route():
    """Inner oscillation curve bracketed by its bounding circles."""
    wg = waypoints_generator()
    in_pts = magic(n=50, r=1.0, num_points_per_circle=N)
    wg.add_routes(in_pts)
    dis_max, dis_min = get_maxmin(in_pts, cp.array([0, 0, 0]))
    wg.add_routes(cycle(R=dis_max, num_points_per_circle=200))
    wg.add_routes(cycle(R=dis_min, num_points_per_circle=200))
    return wg.get_routes()


if __name__ == "__main__":
    pub = rospy.Publisher("/trajectory", PolyTraj, queue_size=10)
    rospy.init_node("trajectory_publisher", anonymous=True)
    rate = rospy.Rate(10)

    routes = build_route()
    initialPVA = cp.array([0, 0, 0, 0, 0, 0])
    terminalPVA = cp.array([0, 0, 0, 0, 0, 0])
    rospy.loginfo("routes: %s", routes.shape)

    admm = TopOptimizer(routes, initialPVA, terminalPVA,
                        OPEN_RESIDUAL=True, MASK=True, HEAD_TAIL_CONNECTED=True)
    rospy.loginfo("optimizing...")

    # Boyd's adaptive penalty parameter update.
    boyd_mu = 10.0
    boyd_tau = 1.1

    i = 0
    while i <= 10000 and (admm.get_residual()[0] > 0.1 or admm.get_residual()[1] > 0.1):
        admm.update_x()
        admm.update_z()
        admm.update_u()
        i += 1

        primal, dual = admm.get_residual()
        if primal > boyd_mu * dual:
            admm.RHO *= boyd_tau
        elif dual > boyd_mu * primal:
            admm.RHO /= boyd_tau
        admm.RHO = min(max(admm.RHO, 1e-20), 1e20)

    rospy.loginfo("done in %d iters, cost=%.6g; trajectory published", i, admm.get_cost())
    publish_poly_coff(pub,
                      admm.get_coff(0, inverse=True),
                      admm.get_coff(1, inverse=True),
                      admm.get_coff(2, inverse=True),
                      admm.get_t())

    visualizer = TrajectoryVisualizer(admm.get_traj(), admm.get_t())
    visualizer.plot_trajectory()
    while not rospy.is_shutdown():
        visualizer.show()
        rate.sleep()
