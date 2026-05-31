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
#include "self_msgs_and_srvs/GlbObsRcv.h"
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
#include <random>

class TesterPathFinder
{
private:
    ros::NodeHandle nh_;
    ros::Subscriber goal_sub_, start_sub_;
    ros::Timer execution_timer_;
    ros::Timer auto_timer_;
    ros::ServiceClient rcv_glb_obs_client_;

    env::OccMap::Ptr env_ptr_;
    std::shared_ptr<visualization::Visualization> vis_ptr_;
    shared_ptr<path_plan::RRTSharp> rrt_sharp_ptr_;
    shared_ptr<path_plan::RRTStar> rrt_star_ptr_;
    shared_ptr<path_plan::RRT> rrt_ptr_;
    shared_ptr<path_plan::BRRT> brrt_ptr_;
    shared_ptr<path_plan::BRRTStar> brrt_star_ptr_;

    Eigen::Vector3d start_, goal_;
    
    // Two main endpoints for round-trip
    Eigen::Vector3d endpoint_A_, endpoint_B_;
    // Global start used for init
    Eigen::Vector3d global_start_;

    bool run_rrt_, run_rrt_star_, run_rrt_sharp_;
    bool run_brrt_, run_brrt_star_;
    bool wait_for_start_, start_rcved_;

    // Multi-segment planning variables
    int planning_time_;
    int current_plan_count_;
    std::vector<Eigen::Vector3d> rrt_full_path_;
    std::vector<Eigen::Vector3d> rrt_star_full_path_;
    std::vector<Eigen::Vector3d> rrt_sharp_full_path_;
    std::vector<Eigen::Vector3d> brrt_full_path_;
    std::vector<Eigen::Vector3d> brrt_star_full_path_;

    // Auto test variables
    bool auto_test_;
    double map_size_x_, map_size_y_;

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
        
        start_sub_ = nh_.subscribe("/start", 1, &TesterPathFinder::startCallback, this);
        goal_sub_ = nh_.subscribe("/move_base_simple/goal", 1, &TesterPathFinder::goalCallback, this);
        execution_timer_ = nh_.createTimer(ros::Duration(1), &TesterPathFinder::executionCallback, this);
        rcv_glb_obs_client_ = nh_.serviceClient<self_msgs_and_srvs::GlbObsRcv>("/pub_glb_obs");

        double start_x, start_y, start_z;
        nh_.param("start_x", start_x, 0.0);
        nh_.param("start_y", start_y, 0.0);
        nh_.param("start_z", start_z, 1.0);
        start_ = Eigen::Vector3d(start_x, start_y, start_z);
        global_start_ = start_;

        nh_.param("run_rrt", run_rrt_, true);
        nh_.param("run_rrt_star", run_rrt_star_, true);
        nh_.param("run_rrt_sharp", run_rrt_sharp_, true);
        nh_.param("run_brrt", run_brrt_, false);
        nh_.param("run_brrt_star", run_brrt_star_, false);
        
        nh_.param("wait_for_start", wait_for_start_, false);
        if (wait_for_start_) 
            start_rcved_ = false;
        else 
            start_rcved_ = true;
        
        nh_.param("sequential_planning", planning_time_, 1);
        current_plan_count_ = 0;

        nh_.param("auto_test", auto_test_, false);
        nh_.param("occ_map/map_size_x", map_size_x_, 200.0);
        nh_.param("occ_map/map_size_y", map_size_y_, 200.0);
    }
    ~TesterPathFinder(){};

    void startCallback(const nav_msgs::OdometryConstPtr &start_msg)
    {
        start_[0] = start_msg->pose.pose.position.x;
        start_[1] = start_msg->pose.pose.position.y;
        start_[2] = start_msg->pose.pose.position.z;
        start_rcved_ = true;
        ROS_INFO_THROTTLE(1.0, "\n-----------------------------\nstart rcved at (%lf, %lf, %lf)", 
                        start_.x(), start_.y(), start_.z());
    }

    void planOnce(Eigen::Vector3d current_goal)
    {
        if (start_.norm() == 0.0)
        {
            ROS_ERROR("no start rcved yet.");
            return;
        }
        
        goal_ = current_goal;
        if (current_plan_count_ == 0) {
            rrt_full_path_.clear();
            rrt_star_full_path_.clear();
            rrt_sharp_full_path_.clear();
            brrt_full_path_.clear();
            brrt_star_full_path_.clear();
            ROS_INFO("Starting new multi-stage planning sequence (1/%d)...", planning_time_);
        } else {
             ROS_INFO("Continuing multi-stage planning sequence (%d/%d)...", current_plan_count_ + 1, planning_time_);
        }

        ROS_INFO_STREAM("\n-----------------------------\ngoal rcved at " << goal_.transpose());
        vis_ptr_->visualize_a_ball(start_, 0.3, "start", visualization::Color::pink);
        vis_ptr_->visualize_a_ball(goal_, 0.3, "goal", visualization::Color::steelblue);

        // Helper lambda to append path

        auto appendPath = [&](std::vector<Eigen::Vector3d>& full_path, const std::vector<Eigen::Vector3d>& new_path) {
            if (!full_path.empty() && !new_path.empty()) {
                full_path.insert(full_path.end(), new_path.begin() + 1, new_path.end());
            } else {
                full_path.insert(full_path.end(), new_path.begin(), new_path.end());
            }
        };
        
        if (run_rrt_)
        {
            bool rrt_res = rrt_ptr_->plan(start_, goal_);
            if (rrt_res)
            {
                appendPath(rrt_full_path_, rrt_ptr_->getPath());

                if (current_plan_count_ == planning_time_ - 1) {
                    vis_ptr_->visualize_path(rrt_full_path_, "rrt_final_path");
                    vis_ptr_->visualize_pointcloud(rrt_full_path_, "rrt_final_wpts");
                }
                
                vector<std::pair<double, double>> slns = rrt_ptr_->getSolutions();
                ROS_INFO_STREAM("[RRT] segment path len: " << slns.back().first); 
            }
        }

        if (run_rrt_star_)
        {
            bool rrt_star_res = rrt_star_ptr_->plan(start_, goal_);
            if (rrt_star_res)
            {
                vector<vector<Eigen::Vector3d>> routes = rrt_star_ptr_->getAllPaths();
                vis_ptr_->visualize_path_list(routes, "rrt_star_paths", visualization::blue);

                appendPath(rrt_star_full_path_, rrt_star_ptr_->getPath());
                
                std::cout << "launch a path with length: " << rrt_star_full_path_.size() << std::endl;
                if (current_plan_count_ == planning_time_ - 1) {
                    vis_ptr_->visualize_path(rrt_star_full_path_, "rrt_star_final_path");
                    vis_ptr_->visualize_pointcloud(rrt_star_full_path_, "rrt_star_final_wpts");
                }

                vector<std::pair<double, double>> slns = rrt_star_ptr_->getSolutions();
                ROS_INFO_STREAM("[RRT*] segment path len: " << slns.back().first);
            }
        }

        if (run_rrt_sharp_)
        {
            bool rrt_sharp_res = rrt_sharp_ptr_->plan(start_, goal_);
            if (rrt_sharp_res)
            {
                appendPath(rrt_sharp_full_path_, rrt_sharp_ptr_->getPath());

                if (current_plan_count_ == planning_time_ - 1) {
                    vis_ptr_->visualize_path(rrt_sharp_full_path_, "rrt_sharp_final_path");
                    vis_ptr_->visualize_pointcloud(rrt_sharp_full_path_, "rrt_sharp_final_wpts");
                }

                vector<std::pair<double, double>> slns = rrt_sharp_ptr_->getSolutions();
                ROS_INFO_STREAM("[RRT#] segment path len: " << slns.back().first);
            }
        }

        if (run_brrt_)
        {
            bool brrt_res = brrt_ptr_->plan(start_, goal_);
            if (brrt_res)
            {

                appendPath(brrt_full_path_, brrt_ptr_->getPath());

                if (current_plan_count_ == planning_time_ - 1) {
                    vis_ptr_->visualize_path(brrt_full_path_, "brrt_final_path");
                    vis_ptr_->visualize_pointcloud(brrt_full_path_, "brrt_final_wpts");
                }

                vector<std::pair<double, double>> slns = brrt_ptr_->getSolutions();
                ROS_INFO_STREAM("[BRRT] segment path len: " << slns.back().first);
            }
        }

        if (run_brrt_star_)
        {
            bool brrt_star_res = brrt_star_ptr_->plan(start_, goal_);
            if (brrt_star_res)
            {
                appendPath(brrt_star_full_path_, brrt_star_ptr_->getPath());

                if (current_plan_count_ == planning_time_ - 1) {
                    vis_ptr_->visualize_path(brrt_star_full_path_, "brrt_star_final_path");
                    vis_ptr_->visualize_pointcloud(brrt_star_full_path_, "brrt_star_final_wpts");
                }

                vector<std::pair<double, double>> slns = brrt_star_ptr_->getSolutions();
                ROS_INFO_STREAM("[BRRT*] segment path len: " << slns.back().first);
            }
        }
        
        current_plan_count_++;
        if (current_plan_count_ >= planning_time_) {
            current_plan_count_ = 0;
            ROS_INFO("Multi-stage planning sequence completed.");
        }
        
        start_ = goal_;
    }

    void goalCallback(const geometry_msgs::PoseStamped::ConstPtr &goal_msg)
    {
        if (auto_test_) return; // Disable manual goal in auto mode
        
        if (wait_for_start_ && !start_rcved_) {

            start_[0] = goal_msg->pose.position.x;
            start_[1] = goal_msg->pose.position.y;
            start_[2] = goal_msg->pose.position.z + 1;

            // if (env_ptr_->isOccupied(start_)){
            //     ROS_WARN("Received start point is occupied. Cancel");
            //     return;
            // }

            ROS_WARN_STREAM("Received start point via Goal Callback: " << start_.transpose());
            ROS_WARN_STREAM("Checking Start Point: " << start_.transpose());
            validateAndFindNewPos(start_);
            
            start_rcved_ = true;
            global_start_ = start_;

            ROS_INFO("Start point received via Goal Callback at (%.2f, %.2f, %.2f). Please set goal next.", 
                     start_.x(), start_.y(), start_.z());
            vis_ptr_->visualize_a_ball(start_, 0.3, "start", visualization::Color::pink);
            return;
        }

        Eigen::Vector3d goal;
        goal[0] = goal_msg->pose.position.x;
        goal[1] = goal_msg->pose.position.y;
        goal[2] = goal_msg->pose.position.z;
        ROS_WARN_STREAM("Received Goal point via Goal Callback: " << goal.transpose());
        ROS_WARN_STREAM("Checking Goal Point: " << goal.transpose());
        validateAndFindNewPos(goal);
        planOnce(goal);
    }

    void autoTestCallback(const ros::TimerEvent &event)
    {
        if (current_plan_count_ == 0) {
             // Initialization of endpoints
             // Endpoint A: near global_start_
             // Endpoint B: near global_start_ + offset
             
             endpoint_A_ = global_start_;
             
             // If start_ has drifted due to obstacle check, update A
             if ((start_ - global_start_).norm() > 0.1) {
                 endpoint_A_ = start_;
             }

             endpoint_B_ = Eigen::Vector3d(global_start_.x() + map_size_x_ - 10.0, 
                                          global_start_.y() + map_size_y_ - 10.0, 
                                          start_.z());
                                          
             ROS_INFO("Auto Test Round-Trip: A(%.2f, %.2f) <-> B(%.2f, %.2f)", 
                      endpoint_A_.x(), endpoint_A_.y(), endpoint_B_.x(), endpoint_B_.y());
        }
        
        // Round trip logic
        // If current_plan_count_ is even (0, 2, 4...), we are at A, going to B.
        // If current_plan_count_ is odd (1, 3, 5...), we are at B, going to A.
        
        Eigen::Vector3d target_base;
        if (current_plan_count_ % 2 == 0) {
            // At A, go to B
            target_base = endpoint_B_;
        } else {
            // At B, go to A
            target_base = endpoint_A_;
        }
        
        // Add random fluctuation to target
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-5.0, 5.0);
        
        Eigen::Vector3d next_goal;
        bool found = false;
        int tries = 0;
        
        while (!found && tries < 50) {
            next_goal = target_base + Eigen::Vector3d(dis(gen), dis(gen), 0);
            if (env_ptr_->isFree(next_goal)) found = true;
            tries++;
        }
        
        if (!found) next_goal = target_base; // Fallback

        ROS_INFO("Planning segment %d -> %s", current_plan_count_ + 1, (current_plan_count_ % 2 == 0) ? "B" : "A");
        planOnce(next_goal);
    }

    void validateAndFindNewPos(Eigen::Vector3d &p)
    {
        if (env_ptr_->isOccupied(p))
        {
            ROS_WARN_STREAM("point " << p.transpose() << " is occupied. Searching for a new valid point...");
            Eigen::Vector3d new_p = p;
            bool found_free_space = false;
            double search_radius = 0.0;
            double resolution = env_ptr_->getResolution();

            while (!found_free_space)
            {
                search_radius += resolution;
                for (double dx = -search_radius; dx <= search_radius; dx += resolution)
                {
                    for (double dy = -search_radius; dy <= search_radius; dy += resolution)
                    {
                        for (double dz = -search_radius; dz <= search_radius; dz += resolution)
                        {
                            Eigen::Vector3d search_pt = p + Eigen::Vector3d(dx, dy, dz);
                            if (env_ptr_->isFree(search_pt))
                            {
                                new_p = search_pt;
                                found_free_space = true;
                                goto found_new_point;
                            }
                        }
                    }
                }
                if (search_radius > 2.0)
                    break;
            }

        found_new_point:
            if (found_free_space)
            {
                p = new_p;
                ROS_INFO("Found a new point at (%f, %f, %f)", p.x(), p.y(), p.z());
            }
        }
    }

    void executionCallback(const ros::TimerEvent &event)
    {
        if (!env_ptr_->mapValid())
        {
            ROS_INFO("no map rcved yet.");
            self_msgs_and_srvs::GlbObsRcv srv;
            if (!rcv_glb_obs_client_.call(srv))
                ROS_WARN("Failed to call service /pub_glb_obs");
        }
        else
        {
            ROS_WARN_STREAM("Checking Start Point: " << start_.transpose());
            validateAndFindNewPos(start_);
            global_start_ = start_;
            
            execution_timer_.stop();
            
            if (auto_test_) {
                ROS_INFO("Auto Test Mode Enabled. Starting sequence in 1s...");
                auto_timer_ = nh_.createTimer(ros::Duration(2.0), &TesterPathFinder::autoTestCallback, this);
            }
        }
    };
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
