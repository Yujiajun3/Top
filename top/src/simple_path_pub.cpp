#include <ros/ros.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/PoseStamped.h>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

class PathPublisher {
public:
    PathPublisher() {
        // init node handle and publisher
        pub_ = nh_.advertise<nav_msgs::Path>("/path_topic", 10);

        // read waypoints from file
        readWaypoints("/home/yjj/TOP_ws/src/ADMM_minco/gcopter/src/path.txt");

        // build and fill the Path message
        path_.header.frame_id = "odom"; // assume the odom frame
        createPathMessage();

        // start publishing the path
        ros::Rate rate(1); // publish rate
        while (ros::ok()) {
            pub_.publish(path_);
            ros::spinOnce();
            rate.sleep();
        }
    }

private:
    ros::NodeHandle nh_;
    ros::Publisher pub_;
    nav_msgs::Path path_;
    std::vector<std::vector<float>> waypoints_;

    void readWaypoints(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            ROS_ERROR("Failed to open file: %s", filename.c_str());
            return;
        }

        std::string line;
        while (std::getline(file, line)) {
            // take the part after the colon (the numbers)
            size_t pos = line.find(":");
            if (pos != std::string::npos) {
                std::string data = line.substr(pos + 1);
                std::stringstream ss(data);
                std::vector<float> waypoint(3);  // x, y, z
                ss >> waypoint[0] >> waypoint[1] >> waypoint[2];
                waypoints_.push_back(waypoint);
            }
        }

        file.close();
    }

    void createPathMessage() {
        for (size_t i = 0; i < waypoints_.size(); ++i) {
            geometry_msgs::PoseStamped pose;
            pose.header.stamp = ros::Time::now();
            pose.pose.position.x = waypoints_[i][0];
            pose.pose.position.y = waypoints_[i][1];
            pose.pose.position.z = waypoints_[i][2];
            pose.pose.orientation.w = 1.0;  // no rotation (2D path)

            path_.poses.push_back(pose);
        }
    }
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "path_publisher");
    PathPublisher pathPublisher;
    return 0;
}
