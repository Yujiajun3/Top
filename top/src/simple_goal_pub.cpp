#include <ros/ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <string>


int main(int argc, char** argv) {
    ros::init(argc, argv, "simple_goal_publisher");
    ros::NodeHandle nh;
    std::string targetTopic;
    nh.getParam("/global_planning_node/TargetTopic", targetTopic);

    ros::Publisher goal_pub = nh.advertise<geometry_msgs::PoseStamped>(targetTopic, 10);

    ros::Rate loop_rate(1); // 1 Hz

    while (ros::ok()) {
        geometry_msgs::PoseStamped goal;

        // set the first goal
        goal.header.stamp = ros::Time::now();
        goal.header.frame_id = "map";
        goal.pose.position.x = 119.036;
        goal.pose.position.y = 119.691;
        goal.pose.position.z = 0.0;
        goal.pose.orientation.x = 0.0;
        goal.pose.orientation.y = 0.0;
        goal.pose.orientation.z = 0.0;
        goal.pose.orientation.w = 1.0;

        //ROS_INFO("Publishing first goal: (1.0, 1.0)");
        goal_pub.publish(goal);

        ros::spinOnce();
        loop_rate.sleep();

        // set the second goal
        goal.header.stamp = ros::Time::now();
        goal.header.frame_id = "map";
        goal.pose.position.x = -119.542;
        goal.pose.position.y = -119.941;
        goal.pose.position.z = 0.0;
        goal.pose.orientation.x = 0.0;
        goal.pose.orientation.y = 0.0;
        goal.pose.orientation.z = 0.0;
        goal.pose.orientation.w = 1.0;

        //ROS_INFO("Publishing second goal: (2.0, 2.0)");
        goal_pub.publish(goal);

        ros::spinOnce();
        loop_rate.sleep();
    }

    return 0;
}