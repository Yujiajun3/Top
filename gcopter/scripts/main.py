import math
import time
import numpy as np
import cupy as cp
import rospy
from gcopter.msg import PolyTraj

def publish_poly_coff(pub:rospy.Publisher,x:np.ndarray,y:np.ndarray,z:np.ndarray,t:np.ndarray):
    """
    publish the poly coff
    """

    # print("type:",type(x),type(x.tolist()[0]),type(t.tolist()))
    msg = PolyTraj()
    msg.coef_x = x.tolist()
    msg.coef_y = y.tolist()
    msg.coef_z = z.tolist()
    msg.duration = t.tolist()
    # construct a list with N elements,all 6
    msg.order = 5
    msg.start_time = rospy.Time.now()
    pub.publish(msg)

from adminco import ADMMMinco

from waypoints_generation import waypoints_generator
from waypoints_generation import composite_oscillation
def test_time_consume(nums):
    wg = waypoints_generator()
    wg.add_routes(composite_oscillation())
    routes = wg.get_routes()
    initialPVA = cp.array([0,0,0,0,0,0])
    terminalPVA = cp.array([0,0,0,0,0,0])
    param_T = np.ones([nums,1])
    admm = ADMMMinco(routes,initialPVA, terminalPVA,OPEN_RESIDUAL=True,MASK=True,HEAD_TAIL_CONNECTED=True)

    times = []
    start = time.perf_counter()
    i = 0
    while (i <= 10000) and (admm.get_residual()[0] > 1 or admm.get_residual()[1] > 1):
        # start record
        admm.update_x()
        admm.update_z()
        admm.update_u()
        # end record

        ## DEBUG
        # print("iter:",i, " Rho: ", admm.RHO, " cost:",admm.get_cost(), " primal residual: ", admm.get_residual()[0], " dual residual: ", admm.get_residual()[1])
        i += 1
    end: float = time.perf_counter()
    times.append(end - start)

    
    param_c = admm.get_traj()
    print(f"routes number: {nums}, iteration times: {i}, CPU Time: {end - start:.6f} seconds")
    print(f"cost: {admm.get_cost()}")

    # visualizer = TrajectoryVisualizer(param_c,param_T)
    # visualizer.plot_2d_array(times)
    # visualizer.plot_log((100,1000,10000,100000,1000000),times)

from visualization import TrajectoryVisualizer
import matplotlib.pyplot as plt
from visualization2 import DynamicSubplots


# Test Segments number
TEST = False
# Sample Waypoints density
N = 500

if __name__ == "__main__":

    if(TEST):
        for i in (100,1000,10000,100000,1000000):
            test_time_consume(i)
        exit(0)


    # ros component
    pub = rospy.Publisher("/trajectory", PolyTraj, queue_size=10)
    rospy.init_node("trajectory_publisher", anonymous=True)
    rate = rospy.Rate(10)  # 10hz
    

    '''
        generate points
    '''
    from waypoints_generation import waypoints_generator
    from waypoints_generation import magic
    from waypoints_generation import cycle
    from waypoints_generation import get_maxmin
    # routes = ellipse_routes_generator(N)

    wg = waypoints_generator()
    in_pts = magic(n=50, r=1.0, num_points_per_circle=500)
    wg.add_routes(in_pts)
    dis_max,dis_min = get_maxmin(in_pts,cp.array([0,0,0]))
    wg.add_routes(cycle(R=dis_max,num_points_per_circle=200))
    wg.add_routes(cycle(R=dis_min,num_points_per_circle=200))

    routes = wg.get_routes()
    # routes = magic_genertor(N)

    initialPVA = cp.array([0,0,0,0,0,0])
    terminalPVA = cp.array([0,0,0,0,0,0])

    print("routes:",routes.shape)

    admm = ADMMMinco(routes,initialPVA, terminalPVA,OPEN_RESIDUAL=True,MASK=True,HEAD_TAIL_CONNECTED=True)

    print("admm initialzation finished")

    # cost array
    costs = []

    param_c = admm.get_traj()
    param_T = admm.get_t()

    print("start optimization")

    # boyd param
    boyd_mu = 10.0
    boyd_tau = 1.1
    # iteration
    i = 0

    # publish traj.

    
    visualizer = TrajectoryVisualizer(param_c,param_T)

    # visualizer2.unmute()
    # visualizer2.plot_trajectory()
    # visualizer2.show()
    
    
    while (i <= 10000) and (admm.get_residual()[0] > 0.1 or admm.get_residual()[1] > 0.1):
        admm.update_x()
        admm.update_z()
        admm.update_u()

        # visualizer.update_data([[admm.RHO], [admm.get_residual()[0]], [admm.get_residual()[1]]])
        # visualizer.update_data([[2.0],[2.0],[2.0]])

        # if i % 150 == 0 :
        #     visualizer2.mute()
        #     param_c = admm.get_traj()
        #     visualizer2 = TrajectoryVisualizer(param_c,param_T)
        #     visualizer2.plot_trajectory()
        #     visualizer2.show()

        # print("the intial pva:",admm.get_waypoints(0,True),"\nthe final pva",admm.get_waypoints(admm._SEG_NUM-1,False))

        i+=1
        # print("iter:",i, " Rho: ", admm.RHO, " cost:",admm.get_cost(), " primal residual: ", admm.get_residual()[0], " dual residual: ", admm.get_residual()[1])
        costs.append(admm.get_cost())

        # boyd
        if admm.get_residual()[0] > boyd_mu * admm.get_residual()[1]:
            admm.RHO *= boyd_tau
        elif admm.get_residual()[1] > boyd_mu * admm.get_residual()[0]:
            admm.RHO /= boyd_tau
        admm.RHO = min(admm.RHO, 1e20)
        admm.RHO = max(admm.RHO, 1e-20)


    # visualization at the end
    param_c = admm.get_traj()
    param_T = admm.get_t()
    publish_poly_coff(pub,admm.get_coff(0,inverse=True),admm.get_coff(1,inverse=True),admm.get_coff(2,inverse=True),admm.get_t())

    # coeff write to file
    with open("coeff.txt","w") as f:
        xc = admm.get_coff(0,inverse=True)
        for i in range(int(xc.shape[0]/6)):
            f.write(f"segment {i}:\n")
            for j in range(6):
                f.write(f"{xc[i*6+j]}")
                f.write("\n")

    # publish traj.
    print("Opt. finished. Traj. is published")
    publish_poly_coff(pub,admm.get_coff(0,inverse=True),admm.get_coff(1,inverse=True),admm.get_coff(2,inverse=True),admm.get_t())

    # draw
    visualizer = TrajectoryVisualizer(param_c,param_T)
    visualizer.unmute()
    visualizer.plot_trajectory()
    
    while not rospy.is_shutdown():
        visualizer.show()
        rate.sleep()

    #### DEBUG
    
    # print("z:",admm.get_z()[0],"\nz2:",admm.get_z()[1],"\nzf",admm.get_z()[routes.shape[0]-1])
    # for j in range(50):
    #     print(f"z{j}:", admm.get_z()[j][5])
    # for j in range(50):
    #     print(f"z{N-j-1}:", admm.get_z()[N-j-1][5])