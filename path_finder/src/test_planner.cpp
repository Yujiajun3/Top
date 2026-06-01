/*
Copyright (C) 2022 Hongkai Ye (kyle_yeh@163.com)
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO
EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING
IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY
OF SUCH DAMAGE.
*/
#include "occ_grid/occ_map.h"
#include "path_finder/rrt_sharp.h"
#include "path_finder/rrt_star.h"
#include "path_finder/rrt.h"
#include "path_finder/brrt.h"
#include "path_finder/brrt_star.h"
#include "visualization/visualization.hpp"
#include "nav_msgs/Odometry.h"

#include <ros/ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/PoseWithCovarianceStamped.h>

// Front-end path finder: given a start and a goal it runs the selected
// sampling-based planner(s) and publishes a list of discrete waypoints
// (rrt_star_final_path -> /path_topic) for the back-end trajectory optimizer.
//
// Interaction (set start and goal repeatedly, plans on every new goal):
//   start :  /initialpose            (rviz "2D Pose Estimate" or rostopic pub)
//   goal  :  /move_base_simple/goal  (rviz "2D/3D Nav Goal" or rostopic pub)
// The map comes from /voxel_map (published by the mockamap in the TOP launch).
class TesterPathFinder
{
private:
    ros::NodeHandle nh_;
    ros::Subscriber goal_sub_, init_pose_sub_, odom_sub_;
    ros::Timer map_wait_timer_;

    env::OccMap::Ptr env_ptr_;
    std::shared_ptr<visualization::Visualization> vis_ptr_;
    std::shared_ptr<path_plan::RRTSharp> rrt_sharp_ptr_;
    std::shared_ptr<path_plan::RRTStar> rrt_star_ptr_;
    std::shared_ptr<path_plan::RRT> rrt_ptr_;
    std::shared_ptr<path_plan::BRRT> brrt_ptr_;
    std::shared_ptr<path_plan::BRRTStar> brrt_star_ptr_;

    Eigen::Vector3d start_, goal_;
    double default_z_;   // flight height used when an incoming 2D pose has z == 0

    bool run_rrt_, run_rrt_star_, run_rrt_sharp_;
    bool run_brrt_, run_brrt_star_;

    // Interaction mode:
    //  pair_start_goal_ == false : start comes from /initialpose (or odom),
    //      every /move_base_simple/goal plans from the current start.
    //  pair_start_goal_ == true  : both come from /move_base_simple/goal,
    //      alternating start, goal, start, goal, ... (plans on each goal).
    bool pair_start_goal_;
    bool awaiting_goal_ = false;   // paired mode: next goal msg is the goal (not the start)

public:
    TesterPathFinder(const ros::NodeHandle &nh) : nh_(nh)
    {
        env_ptr_ = std::make_shared<env::OccMap>();
        env_ptr_->init(nh_);

        vis_ptr_ = std::make_shared<visualization::Visualization>(nh_);
        vis_ptr_->registe<visualization_msgs::Marker>("start");
        vis_ptr_->registe<visualization_msgs::Marker>("goal");

        rrt_sharp_ptr_ = std::make_shared<path_plan::RRTSharp>(nh_, env_ptr_);
        rrt_sharp_ptr_->setVisualizer(vis_ptr_);
        vis_ptr_->registe<nav_msgs::Path>("rrt_sharp_final_path");
        vis_ptr_->registe<sensor_msgs::PointCloud2>("rrt_sharp_final_wpts");

        rrt_star_ptr_ = std::make_shared<path_plan::RRTStar>(nh_, env_ptr_);
        rrt_star_ptr_->setVisualizer(vis_ptr_);
        vis_ptr_->registe<nav_msgs::Path>("rrt_star_final_path");
        vis_ptr_->registe<sensor_msgs::PointCloud2>("rrt_star_final_wpts");
        vis_ptr_->registe<visualization_msgs::MarkerArray>("rrt_star_paths");

        rrt_ptr_ = std::make_shared<path_plan::RRT>(nh_, env_ptr_);
        rrt_ptr_->setVisualizer(vis_ptr_);
        vis_ptr_->registe<nav_msgs::Path>("rrt_final_path");
        vis_ptr_->registe<sensor_msgs::PointCloud2>("rrt_final_wpts");

        brrt_ptr_ = std::make_shared<path_plan::BRRT>(nh_, env_ptr_);
        brrt_ptr_->setVisualizer(vis_ptr_);
        vis_ptr_->registe<nav_msgs::Path>("brrt_final_path");
        vis_ptr_->registe<sensor_msgs::PointCloud2>("brrt_final_wpts");

        brrt_star_ptr_ = std::make_shared<path_plan::BRRTStar>(nh_, env_ptr_);
        brrt_star_ptr_->setVisualizer(vis_ptr_);
        vis_ptr_->registe<nav_msgs::Path>("brrt_star_final_path");
        vis_ptr_->registe<sensor_msgs::PointCloud2>("brrt_star_final_wpts");

        init_pose_sub_ = nh_.subscribe("/initialpose", 1, &TesterPathFinder::initPoseCallback, this);
        goal_sub_ = nh_.subscribe("/move_base_simple/goal", 1, &TesterPathFinder::goalCallback, this);
        odom_sub_ = nh_.subscribe("/start", 1, &TesterPathFinder::odomCallback, this);
        map_wait_timer_ = nh_.createTimer(ros::Duration(1.0), &TesterPathFinder::mapWaitCallback, this);

        double start_x, start_y, start_z;
        nh_.param("start_x", start_x, 0.0);
        nh_.param("start_y", start_y, 0.0);
        nh_.param("start_z", start_z, 1.0);
        default_z_ = start_z;
        start_ = Eigen::Vector3d(start_x, start_y, start_z);

        nh_.param("run_rrt", run_rrt_, true);
        nh_.param("run_rrt_star", run_rrt_star_, true);
        nh_.param("run_rrt_sharp", run_rrt_sharp_, true);
        nh_.param("run_brrt", run_brrt_, false);
        nh_.param("run_brrt_star", run_brrt_star_, false);

        nh_.param("pair_start_goal", pair_start_goal_, false);
    }
    ~TesterPathFinder(){};

    // Read a pose into a 3D point, falling back to the default flight height
    // when the message carries no z (e.g. an rviz 2D pose / nav goal).
    Eigen::Vector3d poseToPoint(const geometry_msgs::Pose &pose)
    {
        Eigen::Vector3d p(pose.position.x, pose.position.y, pose.position.z);
        if (std::abs(p.z()) < 1e-6)
            p.z() = default_z_;
        return p;
    }

    // Start from odometry (when running on a robot).
    void odomCallback(const nav_msgs::OdometryConstPtr &msg)
    {
        start_ = Eigen::Vector3d(msg->pose.pose.position.x,
                                 msg->pose.pose.position.y,
                                 msg->pose.pose.position.z);
        ROS_INFO_THROTTLE(5.0, "[path_finder] start from odom: [%.2f, %.2f, %.2f]",
                          start_.x(), start_.y(), start_.z());
    }

    // Start from a manually set pose (rviz "2D Pose Estimate" / rostopic).
    void initPoseCallback(const geometry_msgs::PoseWithCovarianceStamped::ConstPtr &msg)
    {
        start_ = poseToPoint(msg->pose.pose);
        validateAndFindNewPos(start_);
        vis_ptr_->visualize_a_ball(start_, 0.3, "start", visualization::Color::pink);
        ROS_INFO_STREAM("[path_finder] start set: [" << start_.transpose() << "]");
    }

    // Goal-topic callback.
    //  - separate mode: the message is the goal; plan from the current start.
    //  - paired mode: messages alternate start, goal, start, goal, ...
    void goalCallback(const geometry_msgs::PoseStamped::ConstPtr &msg)
    {
        Eigen::Vector3d p = poseToPoint(msg->pose);

        if (pair_start_goal_ && !awaiting_goal_)
        {
            start_ = p;
            validateAndFindNewPos(start_);
            vis_ptr_->visualize_a_ball(start_, 0.3, "start", visualization::Color::pink);
            awaiting_goal_ = true;
            ROS_INFO_STREAM("[path_finder] start set: [" << start_.transpose()
                            << "]; send the goal next on /move_base_simple/goal");
            return;
        }

        goal_ = p;
        validateAndFindNewPos(goal_);
        awaiting_goal_ = false;   // paired mode: next message is a new start
        planOnce(start_, goal_);
    }

    // Plan once from start to goal with every enabled planner, then visualize
    // and publish the resulting waypoints.
    void planOnce(const Eigen::Vector3d &start, const Eigen::Vector3d &goal)
    {
        if (!env_ptr_->mapValid())
        {
            ROS_WARN("[path_finder] map not ready, ignoring goal");
            return;
        }

        vis_ptr_->visualize_a_ball(start, 0.3, "start", visualization::Color::pink);
        vis_ptr_->visualize_a_ball(goal, 0.3, "goal", visualization::Color::steelblue);
        ROS_INFO_STREAM("[path_finder] plan [" << start.transpose() << "] -> [" << goal.transpose() << "]");

        if (run_rrt_ && rrt_ptr_->plan(start, goal))
        {
            auto path = rrt_ptr_->getPath();
            vis_ptr_->visualize_path(path, "rrt_final_path");
            vis_ptr_->visualize_pointcloud(path, "rrt_final_wpts");
            reportPath("RRT", path, rrt_ptr_->getSolutions());
        }
        if (run_rrt_star_ && rrt_star_ptr_->plan(start, goal))
        {
            vis_ptr_->visualize_path_list(rrt_star_ptr_->getAllPaths(), "rrt_star_paths", visualization::blue);
            auto path = rrt_star_ptr_->getPath();
            vis_ptr_->visualize_path(path, "rrt_star_final_path");
            vis_ptr_->visualize_pointcloud(path, "rrt_star_final_wpts");
            reportPath("RRT*", path, rrt_star_ptr_->getSolutions());
        }
        if (run_rrt_sharp_ && rrt_sharp_ptr_->plan(start, goal))
        {
            auto path = rrt_sharp_ptr_->getPath();
            vis_ptr_->visualize_path(path, "rrt_sharp_final_path");
            vis_ptr_->visualize_pointcloud(path, "rrt_sharp_final_wpts");
            reportPath("RRT#", path, rrt_sharp_ptr_->getSolutions());
        }
        if (run_brrt_ && brrt_ptr_->plan(start, goal))
        {
            auto path = brrt_ptr_->getPath();
            vis_ptr_->visualize_path(path, "brrt_final_path");
            vis_ptr_->visualize_pointcloud(path, "brrt_final_wpts");
            reportPath("BRRT", path, brrt_ptr_->getSolutions());
        }
        if (run_brrt_star_ && brrt_star_ptr_->plan(start, goal))
        {
            auto path = brrt_star_ptr_->getPath();
            vis_ptr_->visualize_path(path, "brrt_star_final_path");
            vis_ptr_->visualize_pointcloud(path, "brrt_star_final_wpts");
            reportPath("BRRT*", path, brrt_star_ptr_->getSolutions());
        }
    }

    void reportPath(const char *tag, const std::vector<Eigen::Vector3d> &path,
                    const std::vector<std::pair<double, double>> &slns)
    {
        const double len = slns.empty() ? 0.0 : slns.back().first;
        ROS_INFO("[path_finder] [%-5s] %zu waypoints, length %.2f m", tag, path.size(), len);
    }

    // Snap a point to the nearest free cell if it is occupied / out of bound.
    void validateAndFindNewPos(Eigen::Vector3d &p)
    {
        if (!env_ptr_->isOccupied(p))
            return;

        const double resolution = env_ptr_->getResolution();
        for (double r = resolution; r <= 2.0; r += resolution)
        {
            for (double dx = -r; dx <= r; dx += resolution)
                for (double dy = -r; dy <= r; dy += resolution)
                    for (double dz = -r; dz <= r; dz += resolution)
                    {
                        Eigen::Vector3d cand = p + Eigen::Vector3d(dx, dy, dz);
                        if (env_ptr_->isFree(cand))
                        {
                            ROS_WARN_STREAM("[path_finder] [" << p.transpose()
                                            << "] occupied, relocated to [" << cand.transpose() << "]");
                            p = cand;
                            return;
                        }
                    }
        }
        ROS_ERROR_STREAM("[path_finder] [" << p.transpose()
                         << "] occupied and no free cell within 2 m; planning will likely fail");
    }

    // Wait (quietly) for the global map, then validate the initial start once.
    void mapWaitCallback(const ros::TimerEvent &)
    {
        if (!env_ptr_->mapValid())
        {
            ROS_INFO_THROTTLE(5.0, "[path_finder] waiting for map on /voxel_map ...");
            return;
        }
        validateAndFindNewPos(start_);
        if (pair_start_goal_)
            ROS_INFO_STREAM("[path_finder] map ready (paired mode): send start then goal, "
                            "both on /move_base_simple/goal.");
        else
            ROS_INFO_STREAM("[path_finder] map ready; default start [" << start_.transpose()
                            << "]. Set start on /initialpose, goal on /move_base_simple/goal.");
        map_wait_timer_.stop();
    }
};

int main(int argc, char **argv)
{
    ros::init(argc, argv, "test_path_finder_node");
    ros::NodeHandle nh("~");

    TesterPathFinder tester(nh);

    ros::AsyncSpinner spinner(0);
    spinner.start();
    ros::waitForShutdown();
    return 0;
}
