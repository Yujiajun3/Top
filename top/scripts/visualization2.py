import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

class DynamicSubplots:
    def __init__(self, num_subplots=4, max_len=50):
        self.num_subplots = num_subplots
        self.max_len = max_len
        self.data = [[] for _ in range(num_subplots)]  # 存储每个子图的y值数据
        self.x_vals = np.arange(self.max_len)  # x值，固定不变

        # 设置子图
        self.fig, self.axes = plt.subplots(self.num_subplots, 1, figsize=(10, 8))
        if self.num_subplots == 1:
            self.axes = [self.axes]  # 保证axes是列表

        # 初始化每个子图的line对象
        self.lines = [ax.plot([], [])[0] for ax in self.axes]

        # 开启交互模式
        plt.ion()

        self.cnt = 5

    def update_data(self, new_y_vals):
        """
        接收新的y值并更新每个子图的数据。
        :param new_y_vals: 一组或多组新的y值，每个子图最多一个y值组
        """
        if isinstance(new_y_vals[0], list):  # 如果传入的是嵌套列表
            for i, y_vals in enumerate(new_y_vals):
                self.data[i].extend(y_vals)
                self.data[i] = self.data[i][-self.max_len:]  # 保持数据量在最大长度内
        else:  # 如果是单一列表
            self.data[0].extend(new_y_vals)
            self.data[0] = self.data[0][-self.max_len:]

        self.animate()

    def animate(self):
        """
        动态更新子图
        """
        for i, ax in enumerate(self.axes):
            y_data = self.data[i]
            self.lines[i].set_data(self.x_vals[:len(y_data)], y_data)
            ax.relim()
            ax.autoscale_view()

        if(self.cnt % 50 == 0):
            plt.pause(0.01)
            self.cnt = 0
        self.cnt += 1
        


if __name__ == "__main__":
    # 示例：创建一个DynamicSubplots对象，并动态更新数据
    dynamic_plot = DynamicSubplots(num_subplots=4, max_len=50)

    # 假设调用API传递不同数量的y值
    dynamic_plot.update_data([[np.random.rand(10) for _ in range(4)]])  # 4组y值


