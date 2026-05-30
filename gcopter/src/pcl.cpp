#include <ros/ros.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl_conversions/pcl_conversions.h>

int main(int argc, char** argv)
{
    // 初始化ROS节点
    ros::init(argc, argv, "pcl_publisher");
    ros::NodeHandle nh;

    // 获取文件路径参数
    std::string pcl_file;
    nh.param<std::string>("pcl_file_path", pcl_file, "/path/to/your/folder/a.pcl");  // 默认路径

    // 创建一个ROS发布者，发布类型为PointCloud2
    ros::Publisher pcl_pub = nh.advertise<sensor_msgs::PointCloud2>("cloud_topic", 1);

    // 创建一个点云对象
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);

    // 加载PCL文件
    if (pcl::io::loadPCDFile<pcl::PointXYZ>(pcl_file, *cloud) == -1) {
        ROS_ERROR("Couldn't read file %s", pcl_file.c_str());
        return -1;
    }
    ROS_INFO("Loaded point cloud with %zu data points", cloud->points.size());

    // 创建一个 ROS message 用于发布点云数据
    sensor_msgs::PointCloud2 output;
    
    // 将 PCL 格式转换为 ROS 格式
    pcl::toROSMsg(*cloud, output);
    output.header.stamp = ros::Time::now();
    output.header.frame_id = "odom";  // 可以根据实际情况修改为你的坐标系

    // 发布点云数据
    ros::Rate loop_rate(1);  // 1 Hz 发布频率
    while (ros::ok()) {
        pcl_pub.publish(output);
        ros::spinOnce();
        loop_rate.sleep();
    }

    return 0;
}
