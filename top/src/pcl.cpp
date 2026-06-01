#include <ros/ros.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl_conversions/pcl_conversions.h>

int main(int argc, char** argv)
{
    // initialize the ROS node
    ros::init(argc, argv, "pcl_publisher");
    ros::NodeHandle nh;

    // get the file-path parameter
    std::string pcl_file;
    nh.param<std::string>("pcl_file_path", pcl_file, "/path/to/your/folder/a.pcl");  // default path

    // create a PointCloud2 publisher
    ros::Publisher pcl_pub = nh.advertise<sensor_msgs::PointCloud2>("cloud_topic", 1);

    // create a point-cloud object
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);

    // load the PCD file
    if (pcl::io::loadPCDFile<pcl::PointXYZ>(pcl_file, *cloud) == -1) {
        ROS_ERROR("Couldn't read file %s", pcl_file.c_str());
        return -1;
    }
    ROS_INFO("Loaded point cloud with %zu data points", cloud->points.size());

    // build a ROS message to publish the cloud
    sensor_msgs::PointCloud2 output;
    
    // convert PCL format to ROS format
    pcl::toROSMsg(*cloud, output);
    output.header.stamp = ros::Time::now();
    output.header.frame_id = "odom";  // change to your frame as needed

    // publish the cloud
    ros::Rate loop_rate(1);  // 1 Hz publish rate
    while (ros::ok()) {
        pcl_pub.publish(output);
        ros::spinOnce();
        loop_rate.sleep();
    }

    return 0;
}
