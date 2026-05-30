#pragma once

#ifdef USING_CPU
#include <Eigen/Eigen>
using namespace Eigen;

#elif defined(USING_GPU)
#include <EigenGPU.h>
#endif

#include <bits/stdc++.h>
#include <ros/ros.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>
#include <Eigen/Eigen>

using namespace Eigen;

class Visualizer3D {

private:

    using Vector6d = Matrix<double,6,1>;
    using Matrix6d = Matrix<double,6,6>;
    

    std::vector<double> px,vx,ax,jx,sx,T;
    const double _T = 1;
    Vector6d c_X,c_Y,c_Z;

    double get_position(Vector6d c,double t){
        return c(0)+c(1)*t+c(2)*t*t+c(3)*t*t*t+c(4)*t*t*t*t+c(5)*t*t*t*t*t;
    }

    double get_velocity(Vector6d c,double t){
        return c(1)+2*c(2)*t+3*c(3)*t*t+4*c(4)*t*t*t+5*c(5)*t*t*t*t;
    }

    double get_acceleration(Vector6d c,double t){
        return 2*c(2)+6*c(3)*t+12*c(4)*t*t+20*c(5)*t*t*t;
    }

    double get_jerk(Vector6d c,double t){
        return 6*c(3)+24*c(4)*t+60*c(5)*t*t;
    }

    double get_snap(Vector6d c,double t){
        return 24*c(4)+120*c(5)*t;
    }
private:
    ros::NodeHandle nh;

    // These are publishers for path, waypoints on the trajectory,
    ros::Publisher routePub;
    ros::Publisher wayPointsPub;
    ros::Publisher trajectoryPub;


public:
    Visualizer3D(ros::NodeHandle &nh_)
        : nh(nh_)
    {
        routePub = nh.advertise<visualization_msgs::Marker>("/visualizer/route_adminco", 10);
        wayPointsPub = nh.advertise<visualization_msgs::Marker>("/visualizer/waypoints_adminco", 10);
        trajectoryPub = nh.advertise<visualization_msgs::Marker>("/visualizer/trajectory_adminco", 10);
    }

    /**
        * @brief Visualize the trajectory and its front-end path
     */
    inline void visualize(const std::vector<double> &c,
                          const std::vector<Eigen::Vector3d> &route,
                          const std::vector<double> &time
                          //const std::vector<Eigen::Vector3d> &waypoints
                          )
    {
        visualization_msgs::Marker routeMarker, wayPointsMarker, trajMarker;

        routeMarker.id = 0;
        routeMarker.type = visualization_msgs::Marker::LINE_LIST;
        routeMarker.header.stamp = ros::Time::now();
        routeMarker.header.frame_id = "odom";
        routeMarker.pose.orientation.w = 1.00;
        routeMarker.action = visualization_msgs::Marker::ADD;
        routeMarker.ns = "route";
        routeMarker.color.r = 1.00;
        routeMarker.color.g = 0.00;
        routeMarker.color.b = 0.00;
        routeMarker.color.a = 1.00;
        routeMarker.scale.x = 0.1;

        trajMarker = routeMarker;
        trajMarker.header.frame_id = "odom";
        trajMarker.id = 0;
        trajMarker.ns = "trajectory";
        trajMarker.color.r = 1.00;
        trajMarker.color.g = 0.50;
        trajMarker.color.b = 0.00;
        trajMarker.scale.x = 0.30;

        if (route.size() > 0)
        {
            bool first = true;
            Eigen::Vector3d last;
            for (auto it : route)
            {
                if (first)
                {
                    first = false;
                    last = it;
                    continue;
                }
                geometry_msgs::Point point;

                point.x = last(0);
                point.y = last(1);
                point.z = last(2);
                routeMarker.points.push_back(point);
                point.x = it(0);
                point.y = it(1);
                point.z = it(2);
                routeMarker.points.push_back(point);
                last = it;
            }

            //routePub.publish(routeMarker);
        }

        if (c.size() > 0)
        {
            size_t SEG_NUM = c.size()/18;
            for(size_t i=0;i<SEG_NUM;++i){
                c_X = Eigen::Map<const Vector6d>(&c[i*6*3]);
                c_Y = Eigen::Map<const Vector6d>(&c[i*6*3+6]);
                c_Z = Eigen::Map<const Vector6d>(&c[i*6*3+12]);
                publish_pos(c_X,c_Y,c_Z,time[i],trajMarker);
            }

            trajectoryPub.publish(trajMarker);
        }
    }

    /**
        * @brief return the Duration of the trajectory
     */
    inline double getDuration() const
    {
        return _T;
    }

    /**
        * @brief get the position of the trajectory at time t and publish it
     */
    inline void publish_pos(Vector6d c_X,Vector6d c_Y,Vector6d c_Z,double deltaT,visualization_msgs::Marker &trajMarker) {

        double T = 0.01;
        Eigen::Vector3d lastX = Eigen::Vector3d::Zero();
        lastX << get_position(c_X,0),get_position(c_Y,0),get_position(c_Z,0);
        for (double t = T; t < deltaT; t += T)
        {
            geometry_msgs::Point point;
            Eigen::Vector3d curX;
            curX << get_position(c_X,t),get_position(c_Y,t),get_position(c_Z,t);
            point.x = lastX(0);
            point.y = lastX(1);
            point.z = lastX(2);
            trajMarker.points.push_back(point);
            point.x = curX(0);
            point.y = curX(1);
            point.z = curX(2);
            trajMarker.points.push_back(point);
            //std::cout<<"point: "<<point.x<<" "<<point.y<<" "<<point.z<<std::endl;
            lastX = curX;
        }

    }

    ~Visualizer3D() {
        // Destroy the visualizer
    }
};