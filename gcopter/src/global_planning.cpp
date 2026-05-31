#include "misc/visualizer.hpp"
#include "gcopter/trajectory.hpp"
#include "gcopter/gcopter.hpp"
#include "gcopter/firi.hpp"
#include "gcopter/flatness.hpp"
#include "gcopter/voxel_map.hpp"
#include "gcopter/sfc_gen.hpp"
#include "gcopter/adminco_close_dy.hpp"
#include "gcopter/path_setup.hpp"
// #include "gcopter/adminco_single_close.hpp"

#include <spdlog/sinks/basic_file_sink.h>
#include <chrono>
#include <iomanip>
#include <sstream>

#include <ros/ros.h>
#include <ros/console.h>
#include <geometry_msgs/Point.h>
#include <geometry_msgs/PoseStamped.h>
#include <sensor_msgs/PointCloud2.h>

#include <nav_msgs/Odometry.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/conversions.h>
#include <pcl/filters/filter.h>
#include <pcl/io/pcd_io.h>
#include <pcl_conversions/pcl_conversions.h>

#include <nav_msgs/Path.h>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <random>

struct Config
{
    std::string mapTopic;
    std::string targetTopic;
    double dilateRadius;
    double voxelWidth;
    std::vector<double> mapBound;
    double timeoutRRT;
    double maxVelMag;
    double maxBdrMag;
    double maxTiltAngle;
    double minThrust;
    double maxThrust;
    double vehicleMass;
    double gravAcc;
    double horizDrag;
    double vertDrag;
    double parasDrag;
    double speedEps;
    double weightT;
    std::vector<double> chiVec;
    double smoothingEps;
    int integralIntervs;
    double relCostTol;
    bool debug;
    int total_iter_num;
    int step,endStep;
    double rho;
    double FastStep;
    std::string logPath;

    double z_goal;

    double debugTime;

    int splitSeg;
    double ratio;

    Config(const ros::NodeHandle &nh_priv)
    {
        nh_priv.getParam("MapTopic", mapTopic);
        nh_priv.getParam("TargetTopic", targetTopic);
        nh_priv.getParam("DilateRadius", dilateRadius);
        nh_priv.getParam("VoxelWidth", voxelWidth);
        nh_priv.getParam("MapBound", mapBound);
        nh_priv.getParam("TimeoutRRT", timeoutRRT);
        nh_priv.getParam("MaxVelMag", maxVelMag);
        nh_priv.getParam("MaxBdrMag", maxBdrMag);
        nh_priv.getParam("MaxTiltAngle", maxTiltAngle);
        nh_priv.getParam("MinThrust", minThrust);
        nh_priv.getParam("MaxThrust", maxThrust);
        nh_priv.getParam("VehicleMass", vehicleMass);
        nh_priv.getParam("GravAcc", gravAcc);
        nh_priv.getParam("HorizDrag", horizDrag);
        nh_priv.getParam("VertDrag", vertDrag);
        nh_priv.getParam("ParasDrag", parasDrag);
        nh_priv.getParam("SpeedEps", speedEps);
        nh_priv.getParam("WeightT", weightT);
        nh_priv.getParam("ChiVec", chiVec);
        nh_priv.getParam("SmoothingEps", smoothingEps);
        nh_priv.getParam("IntegralIntervs", integralIntervs);
        nh_priv.getParam("RelCostTol", relCostTol);
        nh_priv.getParam("Debug", debug);
        nh_priv.getParam("TotalIterNum", total_iter_num);
        nh_priv.getParam("Step", step);
        nh_priv.getParam("endStep", endStep);
        nh_priv.getParam("RhoInitial", rho);
        nh_priv.getParam("FastStep", FastStep);
        nh_priv.getParam("z_goal",z_goal);
        nh_priv.getParam("DebugTime",debugTime);
        nh_priv.getParam("logPath", logPath);
        nh_priv.getParam("splitSeg", splitSeg);
        nh_priv.getParam("ratio", ratio);
    }
};

class GlobalPlanner
{
private:
    Config config;
    std::shared_ptr<spdlog::logger> logger;

    ros::NodeHandle nh;
    ros::Subscriber mapSub;
    ros::Subscriber targetSub;
    ros::Subscriber odomSub;
    ros::Subscriber pathSub;

    bool mapInitialized =  false;
    bool odomInitialized = false;
    voxel_map::VoxelMap voxelMap;
    Visualizer visualizer;
    std::vector<Eigen::Vector3d> startGoal;

    Trajectory<5> traj;
    double trajStamp;

    Eigen::Vector4d start_quat;

    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud;

public:
    GlobalPlanner(const Config &conf,
                  ros::NodeHandle &nh_)
        : config(conf),
          nh(nh_),
          mapInitialized(false),
          odomInitialized(false),
          visualizer(nh)
    {
        const Eigen::Vector3i xyz((config.mapBound[1] - config.mapBound[0]) / config.voxelWidth,
                                  (config.mapBound[3] - config.mapBound[2]) / config.voxelWidth,
                                  (config.mapBound[5] - config.mapBound[4]) / config.voxelWidth);

        const Eigen::Vector3d offset(config.mapBound[0], config.mapBound[2], config.mapBound[4]);

        voxelMap = voxel_map::VoxelMap(xyz, offset, config.voxelWidth);

        mapSub = nh.subscribe(config.mapTopic, 1, &GlobalPlanner::mapCallBack, this,
                              ros::TransportHints().tcpNoDelay());

        // targetSub = nh.subscribe(config.targetTopic, 1, &GlobalPlanner::targetCallBack, this,
        //                          ros::TransportHints().tcpNoDelay());

        odomSub = nh.subscribe("/ekf/odometry", 1, &GlobalPlanner::odomCallBack, this,
                              ros::TransportHints().tcpNoDelay());

        pathSub = nh.subscribe("/path_topic", 1, &GlobalPlanner::pathCallback, this,
                              ros::TransportHints().tcpNoDelay());
        auto getCurrentTime = []()->std::string
        {
            auto now = std::chrono::system_clock::now();
            auto now_time_t = std::chrono::system_clock::to_time_t(now);

            std::tm tm = *std::localtime(&now_time_t);

            std::ostringstream oss;
            oss << std::put_time(&tm, "%Y-%m-%d-%H-%M-%S");  // 年-月-日 时-分-秒

            return oss.str();
        };

        logger = (spdlog::basic_logger_mt("benchmark", config.logPath + "benchmark-" + getCurrentTime() + ".txt"));
        logger->set_level(spdlog::level::info); 
        logger->flush_on(spdlog::level::info);
    }

    inline void mapCallBack(const sensor_msgs::PointCloud2::ConstPtr &msg)
    {
        if (!mapInitialized)
        {
            ROS_WARN("map intialized");
            size_t cur = 0;
            const size_t total = msg->data.size() / msg->point_step;
            float *fdata = (float *)(&msg->data[0]);
            for (size_t i = 0; i < total; i++)
            {
                cur = msg->point_step / sizeof(float) * i;

                if (std::isnan(fdata[cur + 0]) || std::isinf(fdata[cur + 0]) ||
                    std::isnan(fdata[cur + 1]) || std::isinf(fdata[cur + 1]) ||
                    std::isnan(fdata[cur + 2]) || std::isinf(fdata[cur + 2]))
                {
                    continue;
                }
                voxelMap.setOccupied(Eigen::Vector3d(fdata[cur + 0],
                                                     fdata[cur + 1],
                                                     fdata[cur + 2]));
            }

            voxelMap.dilate(std::ceil(config.dilateRadius / voxelMap.getScale()));

            mapInitialized = true;
            cloud.reset(new pcl::PointCloud<pcl::PointXYZ>);
            pcl::fromROSMsg(*msg, *cloud);
            kdtree.setInputCloud(cloud);
        }
    }

    inline void pathCallback(nav_msgs::PathConstPtr msg)
    {
        std::vector<Eigen::Vector3d> route;
        for (auto &p : msg->poses)
        {
            route.emplace_back(p.pose.position.x, p.pose.position.y, p.pose.position.z);
        }

            const Trajectory<5> traj1;
            const std::vector<Eigen::Vector3d> waypoints1;

            //! visualize path from RRT*
            visualizer.visualize(traj1,waypoints1,route,0);
            std::vector<Eigen::MatrixX4d> hPolys;
            std::vector<Eigen::Vector3d> pc;
            std::vector<Eigen::Vector3d> bs;//未删减过的waypoints
            ROS_WARN_STREAM("RRT finished with size of routes:" << route.size());
            bs.push_back(route.front());
            voxelMap.getSurf(pc);

            sfc_gen::convexCover(route,
                                 pc,
                                 
                                 voxelMap.getOrigin(),
                                 voxelMap.getCorner(),
                                 3.0,
                                 3.0,
                                 hPolys);
            sfc_gen::shortCut(hPolys);
            // 把相邻hpoly重叠区域的中点加入bs，当做路点的初始值
            sfc_gen::addMidPoint(hPolys,bs);
            bs.push_back(route.back());

            if (route.size() > 1)
            {
                visualizer.visualizePolytope(hPolys);

                Eigen::Matrix3d iniState;
                Eigen::Matrix3d finState;
                Eigen::Matrix3Xd shortPath;
                iniState << route.front(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();
                finState << route.back(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();

                std::cout<<"bs size:"<<bs.size()<<std::endl;
                std::cout<<"route size:"<<route.size()<<std::endl;
                std::cout<<"hpolys size:"<<hPolys.size()<<std::endl;

                //! get shortpath from minco
                setup(iniState, finState, hPolys, config.smoothingEps,shortPath);
                // 把shortPath坐标的每一列用VECTOR3D类型的变量存储
                std::vector<Eigen::Vector3d> shortPathVec;
                for (int i = 0; i < shortPath.cols(); i++)
                {
                    shortPathVec.push_back(shortPath.col(i));
                    //std::cout << "shortPath[" << i << "]: " << shortPath.col(i).transpose() << std::endl;
                }

                //! visualize the short path
                visualizer.visualize(traj, route,shortPathVec,1);
                
                std::cout<<"shortPathVec size:"<<shortPathVec.size()<<std::endl;

                // 打印routh， 为了验证resplit对于优化的影响
                // for (int i = 0; i < shortPathVec.size(); i++)
                // {
                //     std::cout << "shortPathVec[" << i << "]: " << shortPathVec[i].transpose() << std::endl;
                // }

                // //adminco.visualize();
                gcopter::GCOPTER_PolytopeSFC gcopter;
                // magnitudeBounds = [v_max, omg_max, theta_max, thrust_min, thrust_max]^T
                // penaltyWeights = [pos_weight, vel_weight, omg_weight, theta_weight, thrust_weight]^T
                // physicalParams = [vehicle_mass, gravitational_acceleration, horitonral_drag_coeff,
                //                   vertical_drag_coeff, parasitic_drag_coeff, speed_smooth_factor]^T
                // initialize some constraint parameters
                Eigen::VectorXd magnitudeBounds(5);
                Eigen::VectorXd penaltyWeights(5);
                Eigen::VectorXd physicalParams(6);
                magnitudeBounds(0) = config.maxVelMag;
                magnitudeBounds(1) = config.maxBdrMag;
                magnitudeBounds(2) = config.maxTiltAngle;
                magnitudeBounds(3) = config.minThrust;
                magnitudeBounds(4) = config.maxThrust;
                penaltyWeights(0) = (config.chiVec)[0];
                penaltyWeights(1) = (config.chiVec)[1];
                penaltyWeights(2) = (config.chiVec)[2];
                penaltyWeights(3) = (config.chiVec)[3];
                penaltyWeights(4) = (config.chiVec)[4];
                physicalParams(0) = config.vehicleMass;
                physicalParams(1) = config.gravAcc;
                physicalParams(2) = config.horizDrag;
                physicalParams(3) = config.vertDrag;
                physicalParams(4) = config.parasDrag;
                physicalParams(5) = config.speedEps;
                const int quadratureRes = config.integralIntervs;

                traj.clear();

                if (!gcopter.setup(config.weightT,
                                   iniState, finState,
                                   hPolys, INFINITY,
                                   config.smoothingEps,
                                   quadratureRes,
                                   magnitudeBounds,
                                   penaltyWeights,
                                   physicalParams))
                {
                    return;
                }

                if (std::isinf(gcopter.optimize(traj, config.relCostTol)))
                {
                    return;
                }

                if (traj.getPieceNum() > 0)
                {
                    trajStamp = ros::Time::now().toSec();
                    visualizer.visualize(traj, route);

                    adminco::ADMMMinCO adminco(shortPathVec,hPolys,config.debug,config.rho,config.debugTime);
                    adminco.run_new();

                }
            }
    }

    // odom callback
    inline void odomCallBack(const nav_msgs::Odometry::ConstPtr &msg)
    {
        Eigen::Vector3d start_pos(msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z);
        // start_quat = Eigen::Vector4d(msg->pose.pose.orientation.x, msg->pose.pose.orientation.y, msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
        // Eigen::Vector3d start_vel(msg->twist.twist.linear.x, msg->twist.twist.linear.y, msg->twist.twist.linear.z);
        
        if(!odomInitialized){
            startGoal.emplace_back(start_pos);
            visualizer.visualizeStartGoal(start_pos, 0.5, startGoal.size());
            ROS_WARN("odomInitialized OVER~~~");
        }
        odomInitialized = true;

        return;
        
    }

    inline void process()
    {
        Eigen::VectorXd physicalParams(6);
        physicalParams(0) = config.vehicleMass;
        physicalParams(1) = config.gravAcc;
        physicalParams(2) = config.horizDrag;
        physicalParams(3) = config.vertDrag;
        physicalParams(4) = config.parasDrag;
        physicalParams(5) = config.speedEps;

        flatness::FlatnessMap flatmap;
        flatmap.reset(physicalParams(0), physicalParams(1), physicalParams(2),
                      physicalParams(3), physicalParams(4), physicalParams(5));

        if (traj.getPieceNum() > 0)
        {
            const double delta = ros::Time::now().toSec() - trajStamp;
            if (delta > 0.0 && delta < traj.getTotalDuration())
            {
                double thr;
                Eigen::Vector4d quat;
                Eigen::Vector3d omg;

                flatmap.forward(traj.getVel(delta),
                                traj.getAcc(delta),
                                traj.getJer(delta),
                                0.0, 0.0,
                                thr, quat, omg);
                // double speed = traj.getVel(delta).norm();
                double speed = traj.getJer(delta).norm();
                double bodyratemag = omg.norm();
                double tiltangle = acos(1.0 - 2.0 * (quat(1) * quat(1) + quat(2) * quat(2)));
                std_msgs::Float64 speedMsg, thrMsg, tiltMsg, bdrMsg;
                speedMsg.data = speed;
                thrMsg.data = thr;
                tiltMsg.data = tiltangle;
                bdrMsg.data = bodyratemag;
                visualizer.speedPub.publish(speedMsg);
                visualizer.thrPub.publish(thrMsg);
                visualizer.tiltPub.publish(tiltMsg);
                visualizer.bdrPub.publish(bdrMsg);

                visualizer.visualizeSphere(traj.getPos(delta),
                                           config.dilateRadius);
            }
        }
    }
};

int main(int argc, char **argv)
{
    ros::init(argc, argv, "global_planning_node");
    ros::NodeHandle nh_;

    GlobalPlanner global_planner(Config(ros::NodeHandle("~")), nh_);

    ros::Rate lr(1000);
    while (ros::ok())
    {
        global_planner.process();
        ros::spinOnce();
        lr.sleep();
    }


    return 0;
}
