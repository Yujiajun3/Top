#include <ros/ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/conversions.h>
#include <pcl/filters/filter.h>
#include <pcl/io/pcd_io.h>
#include <pcl_conversions/pcl_conversions.h>
#include <random>
bool initcloud = false;
// KDTree object for nearest neighbor search
pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);

// Function to handle incoming point cloud data
void pointCloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg)
{
    initcloud = true;
    pcl::fromROSMsg(*msg, *cloud);
    kdtree.setInputCloud(cloud);  // Rebuild the KDTree every time new data arrives
}

// Function to generate a random goal and check if it collides with obstacles
geometry_msgs::PoseStamped generateRandomGoal()
{
    // if (!initcloud) {
    //     return ;
    // }
    geometry_msgs::PoseStamped goal;
    bool valid_goal = false;

    // Random number generation for the goal position within certain bounds
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis_x(-23.0, 23.0);
    std::uniform_real_distribution<> dis_y(-23.0, 23.0);
    std::uniform_real_distribution<> dis_z(0.0, 7.0);

    while (!valid_goal)
    {
        // Generate random goal position
        float x_goal = dis_x(gen);
        float y_goal = dis_y(gen);
        float z_goal = dis_z(gen);

        // Query the nearest point in the KDTree to check if the goal is inside an obstacle
        pcl::PointXYZ search_point(x_goal, y_goal, z_goal);
        std::vector<int> point_indices;
        std::vector<float> point_distances;

        // Perform the nearest neighbor search
        if (kdtree.nearestKSearch(search_point, 1, point_indices, point_distances) > 0)
        {
            // If the nearest neighbor is far enough from the goal point, consider it valid
            if (point_distances[0] > 0.5)  // Adjust the threshold for collision detection
            {
                valid_goal = true;
                goal.pose.position.x = x_goal;
                goal.pose.position.y = y_goal;
                goal.pose.position.z = z_goal;

                // Set a random orientation (you can replace this with a more realistic orientation)
                goal.pose.orientation.x = 0.0;
                goal.pose.orientation.y = 0.0;
                goal.pose.orientation.z = 0.0;
                goal.pose.orientation.w = 1.0; // Default orientation (no rotation)
            }
        }
    }

    return goal;
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "random_goal_generator");
    ros::NodeHandle nh;

    // Subscribe to the point cloud topic
    ros::Subscriber cloud_sub = nh.subscribe("/occ_map/glb_map", 1, pointCloudCallback);

    // Publisher for the goal message
    ros::Publisher goal_pub = nh.advertise<geometry_msgs::PoseStamped>("/goal", 1);

    ros::Rate loop_rate(1); // 1 Hz

    while (ros::ok())
    {
        if (!initcloud) {
                    ros::spinOnce();
        loop_rate.sleep();
            continue;
        }
        // Generate and send a random goal
        geometry_msgs::PoseStamped goal = generateRandomGoal();
        goal.header.stamp = ros::Time::now();
        goal.header.frame_id = "map"; // Set the correct frame_id (adjust as needed)

        // Publish the generated goal
        goal_pub.publish(goal);

        ROS_INFO("Published goal at (%.2f, %.2f, %.2f)", goal.pose.position.x, goal.pose.position.y, goal.pose.position.z);

        ros::spinOnce();
        loop_rate.sleep();
    }

    return 0;
}
