### Requirement

+ ROS Noetic

+ gcc 11.4.0
> c++20 standard required

see this page for how to upgrade gcc version 
[update-gcc-alternatives-in-ubuntu-18-04](https://stackoverflow.com/questions/54935729/update-gcc-alternatives-in-ubuntu-18-04-g-cannot-be-slave-of-gcc)

+ CUDA toolkit 12.5 (optional)
> c++20 standard required

+ Eigen3 3.4.0
> since older version does not support constructing a matrix from brace-enclosed initializer list

+ python
+ matplotlib
> satify the requirement of [matplotlib-cpp project](https://github.com/Cryoris/matplotlib-cpp)

+ libdw
> see [backward-cpp](https://github.com/bombela/backward-cpp)

### How to use

#### Create your own ROS Noetic workspace
```
mkdir -p <YOUR_WORKSPACE>/src
cd <YOUR_WORKSPACE>
catkin_make
source devel/setup.zsh
```

#### visualizing in Matplotlib/Rviz

##### CPU Version
```
rosrun admm_minjerk admm_minjerk_node
```

##### GPU Version
```
rosrun admm_minjerk admm_minjerk_gpu_node
```

### Thanks to
+ [matplotlib-cpp](https://github.com/Cryoris/matplotlib-cpp)
+ [backward-cpp](https://github.com/bombela/backward-cpp)

### debug
注意/usr/share/ompl/cmake/omplConfig.cmake文件里也要调用eigen3，
它路径写死了/usr/include/eigen3，如
果系统默认（自己安装）的版本低于3.3则无法正常使用
