import numpy as np
import matplotlib.pyplot as plt

import cupy as cp


class waypoints_generator:

    _max_vel = 5
    _max_acc = 3

    def __init__(self):
        self._routes = cp.array([])

    def add_routes(self, routes:cp.array):
        # see if new route with start far from the end of self._routes
        len = self._routes.shape[0]
        if len == 0:
            self._routes = routes
            return
        
        end = routes[0]
        start = self._routes[len-1]
        if cp.linalg.norm(end - start) > 1e-2:
            # add new route
            # 设置插值的数量
            N = 10  # 从 a 到 b 的 10 个插值点

            # 创建一个从 0 到 1 的 t 值数组，表示从 a 到 b 的插值
            t_values = cp.linspace(0, 1, N)

            # 计算线性插值
            interpolated_points = (1 - t_values[:, None]) * start + t_values[:, None] * end

            # 将插值点添加到 self._routes
            self._routes = cp.concatenate((self._routes,interpolated_points))

        self._routes = cp.concatenate((self._routes, routes))

    def get_routes(self):
        return self._routes


def cycle(R = 10 ,num_points_per_circle=200):

    theta = cp.linspace(0, 2*cp.pi, num_points_per_circle)
    x = R * cp.cos(theta)
    y = R * cp.sin(theta)
    z = 0 * theta
    return cp.stack((x, y, z), axis=1)

def get_maxmin(pts,ori):
    dis = cp.sqrt((pts[:,0] - ori[0])**2 + (pts[:,1] - ori[1])**2)
    return (cp.max(dis),cp.min(dis))


def ellipse(num_points_per=1000):
    """
    generate points from a ellipse on z=0 plane
    return: 
    """
    a = 10
    b = 5
    theta = cp.linspace(0, 2*cp.pi, num_points_per+1)
    x = a*cp.cos(theta)
    y = b*cp.sin(theta)
    z = cp.zeros(N+1)
    return cp.array([[x[i], y[i], z[i]] for i in range(len(x))])

def composite_oscillation(num_points_per=1000):
    """
    复合振荡曲线
    """
    n=30
    theta = cp.linspace(0, 2*cp.pi, num_points_per+1)
    x=4*cp.cos(theta)-3*cp.cos(n*theta)
    y=4*cp.sin(theta)-3*cp.sin(n*theta)
    z = cp.zeros(N+1)
    # z=cp.sin(n/2*theta)
    return cp.array([[x[i], y[i], z[i]] for i in range(len(x))])

def rose_curve_generator(num_points_per=1000):
    """
    generate rose
    """

    n = 30
    a = 1
    theta = cp.linspace(0, 2*cp.pi, num_points_per+1)
    x = a * cp.sin(n*theta)*cp.cos(theta)
    y = a * cp.sin(n*theta)*cp.sin(theta)

    # a ball
    # z = a * cp.cos(n*theta)

    z = a * cp.cos(1.5*n*theta)

    return cp.array([[x[i], y[i], z[i]] for i in range(len(x))])


def magic(n=20, r=1.0, num_points_per_circle=200):

    # 内部 振荡曲线
    n=20
    theta = cp.linspace(0, 2*cp.pi, num_points_per_circle+1)
    x=4*cp.cos(theta)-1*cp.cos(n*theta)
    y=4*cp.sin(theta)-1*cp.sin(n*theta)
    z = 0 * theta

    result = cp.stack((x, y, z), axis=1)

    return result


if __name__ == "__main__":
    # 示例：将 5 个半径为 1 的圆拼成环
    

    x1,y1, radius, inner_r = inner(n=50, r=1.0, num_points_per_circle=500)
    x2, y2 = cycle(R=radius,num_points_per_circle=200)
    x3, y3 = cycle(R=inner_r,num_points_per_circle=200)

    x_values = cp.array([])
    y_values = cp.array([])

    # 拼接两个曲线
    x_values = cp.concatenate((x_values,x1))
    y_values = cp.concatenate((y_values,y1))

    x_values = cp.concatenate((x_values,x2))
    y_values = cp.concatenate((y_values,y2))

    x_values = cp.concatenate((x_values,x3))
    y_values = cp.concatenate((y_values,y3))

    # 绘图
    plt.figure(figsize=(6,6))
    plt.plot(x_values.get(), y_values.get())
    plt.axis('equal')  # 保持 x、y 等比例
    # plt.title(f"{n} 个圆首尾相接成环的曲线")
    plt.show()