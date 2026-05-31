import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class TrajectoryVisualizer:

    '''
    '''
    _do_show = True

    def __init__(self, coef_matrix, time_array):
        # coef_matrix 是 N x 18 的矩阵 (每行对应一个轨迹段的6个坐标的多项式系数)
        # time_array 是 N 维时间数组，指定了每个轨迹段的时间范围
        self.coef_matrix = coef_matrix
        self.time_array = time_array # (N,1)
        self.seg_num = self.time_array.shape[0]  # 轨迹段数

        # 使用matplotlib绘制3D轨迹
        self.fig = plt.figure(figsize=(10,10))
        # self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(10, 5))

        self.index = 0
    
    def sample_trajectory(self, num_samples):
        """
        对每段轨迹均匀采样 `num_samples` 个点，并返回所有点的坐标 (x, y, z)
        """
        all_points = []
        for i in range(0,self.seg_num):
            # 当前轨迹段的系数
            coef = self.coef_matrix[i].reshape(3, 6)

            # if(i == 0):
            #     print("coef[0]:",coef)
            
            # 当前轨迹段的时间范围 (假设时间范围为 [0, Ti]，Ti 为该段轨迹的最大时间)
            Ti = self.time_array[i]
            
            # 对当前轨迹段均匀采样 num_samples 个点
            t_samples = np.linspace(0, Ti, num_samples)
            
            # 计算当前段的轨迹
            points = np.zeros((num_samples, 3))
            for j, t in enumerate(t_samples):
                # 计算每个采样点在轨迹上的位置
                Ti_powers = np.array([t**0, t**1, t**2, t**3, t**4, t**5])
                x = np.dot(coef[0], Ti_powers)
                y = np.dot(coef[1], Ti_powers)
                z = np.dot(coef[2], Ti_powers)

                # print(points[j].shape, np.array([x, y, z]).shape)
                points[j] = np.array([x, y, z]).flatten()
            
            all_points.append(points)
        
        return np.concatenate(all_points)
    

    def plot_trajectory(self, num_samples=20):
        """
        绘制轨迹，点的个数为 `num_samples`
        """
        points = self.sample_trajectory(num_samples)
        
        self.ax1 = self.fig.add_subplot(111, projection='3d')
        
        self.ax1.scatter(points[:, 0], points[:, 1], points[:, 2], c='b', marker='o', s=1)
        self.ax1.set_xlabel('X')
        self.ax1.set_ylabel('Y')
        self.ax1.set_zlabel('Z')
        
        # 自适应调整度量单位以让所有点显示在画面内
        self.ax1.set_xlim([np.min(points[:, 0]), np.max(points[:, 0])])
        self.ax1.set_ylim([np.min(points[:, 1]), np.max(points[:, 1])])
        self.ax1.set_zlim([np.min(points[:, 2]), np.max(points[:, 2])])
        

    def plot_trajectory_2d(self, num_samples=200):
        """
        绘制轨迹，点的个数为 `num_samples`
        """

        points = self.sample_trajectory(num_samples)
        
        self.ax1 = self.fig.add_subplot(111)
        self.ax1.scatter(points[:, 0], points[:, 1], color=(0.503,0.847,0.816), marker='s', s=1,linewidths=5)
        self.ax1.set_xlabel('X')
        self.ax1.set_ylabel('Y')
        
        # 自适应调整度量单位以让所有点显示在画面内
        self.ax1.set_xlim([np.min(points[:, 0]), np.max(points[:, 0])])
        self.ax1.set_ylim([np.min(points[:, 1]), np.max(points[:, 1])])

    
    def save(self,i):
        self.ax1.set_title(f"Iteration {i}")
        plt.legend()
        plt.savefig(f'{self.index}.png', dpi=300)  # 设置 dpi 为 300
        self.index += 1

    def plot_2d_array(self, array):
        """
        在self.fig新建一个subplot，并且在上面用plot方法将一个一维数组的元素作为y值绘制在二维平面上
        """
        self.ax2 = self.fig.add_subplot(212)
        self.ax2.plot(np.arange(len(array)),array)
        self.ax2.set_xlabel('Index')
        self.ax2.set_ylabel('Value')

    def plot_log(self,range,array):

        self.ax3 = self.fig.add_subplot(313)
        self.ax3.set_xscale('log')
        self.ax3.set_yscale('log')
        self.ax3.plot(range,array)
        self.ax3.set_xticks(range)

    def mute(self):
        self._do_show = False

    def unmute(self):
        self._do_show = True

    def show(self):
        if(self._do_show):
            plt.tight_layout()
            plt.legend()
            plt.pause(1)

        

    

# 示例使用：
if __name__ == "__main__":
    # 假设每个轨迹段的6个系数 (coefficient for x, y, z)
    N = 5  # 假设有5段轨迹
    coef_matrix = np.random.rand(N, 18)  # 生成一个 (N, 18) 的随机矩阵，包含轨迹系数
    time_array = np.random.rand(N) * 10  # 假设每个轨迹段的时间上限在 [0, 10] 内随机

    # 创建轨迹可视化对象
    visualizer = TrajectoryVisualizer(coef_matrix, time_array)

    # 绘制轨迹
    visualizer.plot_trajectory()
