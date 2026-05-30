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

                    /* ************** */
                    /*  test old code */
                    /* ************** */
                    // adminco::ADMMMinCO adminco_old(shortPathVec,hPolys,config.debug,config.rho,config.debugTime);
                    // adminco_old.run();


                    /* ****** */
                    /*   my   */
                    /* ****** */
                    spdlog::info("------------------Adminco with no resplit------------------");
                    adminco::ADMMMinCO adminco(shortPathVec,hPolys,config.debug,config.rho,config.debugTime);
                    Print_split("No split:");
                    adminco.run_new();
                    spdlog::info("---------------Adminco with no resplit Over----------------");


                    /* ************************* */
                    /* Traj Split before running */
                    /* ************************* */
#ifdef TRAJ_SPLIT
                    // for (double ratio_=0.1; ratio_<=0.9; ratio_+=0.1)
                    // {
                    //     adminco::ADMMMinCO adminco_test(shortPathVec,hPolys,config.debug,config.rho,config.debugTime);
                    //     adminco_test.split(config.splitSeg,ratio_);
                    //     adminco.run_new();
                    //     std::cout<<"adminco_resplit over"<<std::endl;
                    // }

                    spdlog::info("------------------Adminco with resplit on Config------------------");
                    adminco::ADMMMinCO adminco_test(shortPathVec,hPolys,config.debug,config.rho,config.debugTime);
                    Print_split("Split on config.ratio:");
                    adminco_test.split(config.splitSeg,config.ratio);
                    adminco_test.run_new();
                    spdlog::info("---------------Adminco with resplit Over----------------");

                    spdlog::info("------------------Adminco with resplit at 0.5------------------");
                    adminco::ADMMMinCO adminco_test2(shortPathVec,hPolys,config.debug,config.rho,config.debugTime);
                    Print_split("Split on 0.5:");
                    adminco_test2.split(config.splitSeg,0.5);
                    adminco_test2.run_new();
                    spdlog::info("---------------Adminco with resplit Over----------------");

#endif
                    
                    /* ************* */
                    /*   yjj test   */
                    /* *********** */
#ifdef YJJ_TEST
                    {
                        // 在shortPathVec的起点和第二点之间插入k个点
                        int k = 3;
                        Eigen::Vector3d split_start = shortPathVec[0];
                        Eigen::Vector3d split_end = shortPathVec[1];
                        Eigen::Vector3d split_step = (split_end - split_start) / (k + 1);
                        std::vector<Eigen::Vector3d> split_shortPathVec;
                        split_shortPathVec.push_back(split_start);
                        for (int i = 0; i < k; i++)
                        {
                            split_shortPathVec.push_back(split_start + split_step * (i + 1));
                        }
                        split_shortPathVec.push_back(split_end);
                        
                        for (int i = 2; i < shortPathVec.size(); i++)
                        {
                            split_shortPathVec.push_back(shortPathVec[i]);
                        }
                        std::cout<<"split_shortPathVec size:"<<split_shortPathVec.size()<<std::endl;
                        std::vector<Eigen::MatrixX4d> hPolys_split;
                        sfc_gen::convexCover(split_shortPathVec,
                                    pc,
                                    voxelMap.getOrigin(),
                                    voxelMap.getCorner(),
                                    3.0,
                                    3.0,
                                    hPolys_split);
                        sfc_gen::shortCut(hPolys_split);

                        std::cout<<"hPolys_split size:"<<hPolys_split.size()<<std::endl;

                        Eigen::Matrix3Xd shortPath_split;

                        adminco::ADMMMinCO adminco_2(split_shortPathVec,hPolys_split,config.debug);
                        adminco_2.setup(iniState, finState, hPolys_split, config.smoothingEps,shortPath_split);
                        // 把shortPath坐标的每一列用VECTOR3D类型的变量存储
                        std::vector<Eigen::Vector3d> shortPathVec_split;
                        for (int i = 0; i < shortPath_split.cols(); i++)
                        {
                            shortPathVec_split.push_back(shortPath_split.col(i));
                            //std::cout << "shortPath[" << i << "]: " << shortPath.col(i).transpose() << std::endl;
                        }
                        
                        std::cout<<"shortPathVec_split size:"<<shortPathVec_split.size()<<std::endl;

                        adminco::ADMMMinCO adminco_test(shortPathVec_split,hPolys_split,config.debug);
                        adminco_test.setParameters(config.rho,config.debugTime);
                        adminco_test.run(config.total_iter_num,config.step,config.endStep,config.FastStep,1,0);
                        std::cout<<"adminco_resplit"<<std::endl;
                    }
#endif              
                }
            }
    }
    // inline void logConfigs(adminco::ADMMMinCO& adminco)
    // {
    //     logger->info("|**************** GCOPTER Configs ****************|");
    //     logger->info("max velocity: {}", config.maxVelMag);
    //     logger->info("max bdr: {}", config.maxBdrMag);
    //     logger->info("max tilt: {}", config.maxTiltAngle);
    //     logger->info("min thrust: {}", config.minThrust);
    //     logger->info("max thrust: {}", config.maxThrust);
    //     logger->info("penalty weights: {}, {}, {}, {}, {}", (config.chiVec)[0],
    //                                                         (config.chiVec)[1],
    //                                                         (config.chiVec)[2],
    //                                                         (config.chiVec)[3],
    //                                                         (config.chiVec)[4]);
    //     logger->info("weightT: {}", config.weightT);
    //     logger->info("inner pts num: {}", config.integralIntervs);
    //     logger->info("rel Cost Tol: {}", config.relCostTol);

    //     logger->info("|**************** ADMM Configs ****************|");
    //     logger->info("RhoInitial", config.rho);
    //     logger->info("max vel: {}", adminco.getMaxVel());
    //     logger->info("max acc: {}", adminco.getMaxAcc());
    //     logger->info("num wps: {}", adminco.getNumOfWPs());
    //     logger->info("seg num: {}", adminco.getSegNum());
    //     logger->info("primal residual tolerance: {}", adminco.getPrimalResidualTol());
    //     logger->info("boyd: {}, {}", adminco.getBoydParam().first, adminco.getBoydParam().second);
    // }

    // inline void plan()
    // {
    //     if (startGoal.size() == 2)
    //     {
    //         logger->info("start: {}, {}, {}", startGoal[0].x(), startGoal[0].y(), startGoal[0].z());
    //         logger->info("goal: {}, {}, {}", startGoal[1].x(), startGoal[1].y(), startGoal[1].z());

    //         std::vector<Eigen::Vector3d> route;
    //         bool flag = false;
    //         while (!flag)
    //         {            
    //             sfc_gen::planPath<voxel_map::VoxelMap>(startGoal[0],
    //                                                startGoal[1],
    //                                                voxelMap.getOrigin(),
    //                                                voxelMap.getCorner(),
    //                                                &voxelMap, config.timeoutRRT,
    //                                                route, kdtree);
    //             ROS_WARN_STREAM("RRT finished with size of routes:" << route.size());
    //             for(int i=1; i<route.size(); i++)
    //             {
    //                 auto& wp = route[i];
    //                 auto& prev_wp = route[i-1];

    //                 if(prev_wp.z() == wp.z())
    //                     wp.z() += config.voxelWidth;

    //                 auto len = (prev_wp - wp).norm();
    //                 auto dire = (wp - prev_wp).normalized();
    //                 constexpr double step = 0.1;

    //                 const auto collisionCheck=[&](Eigen::Vector3d pos)
    //                 {
    //                     std::vector<int> point_indices;
    //                     std::vector<float> point_distances;
    //                     pcl::PointXYZ search_point;
    //                     search_point.x = pos.x();
    //                     search_point.y = pos.y();
    //                     search_point.z = pos.z();
    //                     if (this->kdtree.nearestKSearch(search_point, 1, point_indices, point_distances) > 0)
    //                     {
    //                         // If the nearest neighbor is far enough from the goal point, consider it valid
    //                         if (point_distances[0] >  config.dilateRadius)  // Adjust the threshold for collision detection
    //                         {
    //                             return false;
    //                         }
    //                     }
    //                     return true;
    //                 };

    //                 for (double tmp = step; tmp < len; tmp += step)
    //                 {
    //                     Eigen::Vector3d pos = prev_wp + tmp * dire;
    //                     if (collisionCheck(pos))
    //                     {
    //                         flag = false;
    //                         break;
    //                     }
    //                     else {
    //                         flag = true;
    //                     }
    //                 }

    //                 if (collisionCheck(wp))
    //                     flag = false;
                    
    //                 if (collisionCheck(prev_wp))
    //                     flag =false;

    //             }
    //             ROS_ERROR("illegal path, replan");
    //         }
                
    //         const Trajectory<5> traj1;
    //         const std::vector<Eigen::Vector3d> waypoints1;
    //         visualizer.visualize(traj1,waypoints1,route,0);
    //         std::vector<Eigen::MatrixX4d> hPolys;
    //         std::vector<Eigen::Vector3d> pc;
    //         std::vector<Eigen::Vector3d> bs;//未删减过的waypoints
    //         ROS_WARN_STREAM("RRT finished with size of routes:" << route.size());
    //         bs.push_back(route.front());
    //         voxelMap.getSurf(pc);

    //         sfc_gen::convexCover(route,
    //                              pc,
                                 
    //                              voxelMap.getOrigin(),
    //                              voxelMap.getCorner(),
    //                              3.0,
    //                              3.0,
    //                              hPolys);
    //         sfc_gen::shortCut(hPolys);
    //         // 把相邻hpoly重叠区域的中点加入bs，当做路点的初始值
    //         sfc_gen::addMidPoint(hPolys,bs);
    //         bs.push_back(route.back());
    //         //把bs坐标全部打印出来
    //         // for (int i = 0; i < bs.size(); i++)
    //         // {
    //         //     std::cout << "bs[" << i << "]: " << bs[i].transpose() << std::endl;
    //         // }
    //         if (route.size() > 1)
    //         {
    //             visualizer.visualizePolytope(hPolys);

    //             Eigen::Matrix3d iniState;
    //             Eigen::Matrix3d finState;
    //             Eigen::Matrix3Xd shortPath;
    //             iniState << route.front(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();
    //             finState << route.back(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();

    //             std::cout<<"bs size:"<<bs.size()<<std::endl;
    //             std::cout<<"route size:"<<route.size()<<std::endl;
    //             std::cout<<"hpolys size:"<<hPolys.size()<<std::endl;
    //             adminco::ADMMMinCO adminco_1(bs,hPolys,config.debug);
    //             adminco_1.setup(iniState, finState, hPolys, config.smoothingEps,shortPath);
    //             // 把shortPath坐标的每一列用VECTOR3D类型的变量存储
    //             std::vector<Eigen::Vector3d> shortPathVec;
    //             for (int i = 0; i < shortPath.cols(); i++)
    //             {
    //                 shortPathVec.push_back(shortPath.col(i));
    //                 //std::cout << "shortPath[" << i << "]: " << shortPath.col(i).transpose() << std::endl;
    //             }
    //             visualizer.visualize(traj, route,shortPathVec,1);
    //             std::cout<<"shortPathVec size:"<<shortPathVec.size()<<std::endl;

    //             // //adminco.visualize();
    //             gcopter::GCOPTER_PolytopeSFC gcopter;
    //             // magnitudeBounds = [v_max, omg_max, theta_max, thrust_min, thrust_max]^T
    //             // penaltyWeights = [pos_weight, vel_weight, omg_weight, theta_weight, thrust_weight]^T
    //             // physicalParams = [vehicle_mass, gravitational_acceleration, horitonral_drag_coeff,
    //             //                   vertical_drag_coeff, parasitic_drag_coeff, speed_smooth_factor]^T
    //             // initialize some constraint parameters
    //             Eigen::VectorXd magnitudeBounds(5);
    //             Eigen::VectorXd penaltyWeights(5);
    //             Eigen::VectorXd physicalParams(6);
    //             magnitudeBounds(0) = config.maxVelMag;
    //             magnitudeBounds(1) = config.maxBdrMag;
    //             magnitudeBounds(2) = config.maxTiltAngle;
    //             magnitudeBounds(3) = config.minThrust;
    //             magnitudeBounds(4) = config.maxThrust;
    //             penaltyWeights(0) = (config.chiVec)[0];
    //             penaltyWeights(1) = (config.chiVec)[1];
    //             penaltyWeights(2) = (config.chiVec)[2];
    //             penaltyWeights(3) = (config.chiVec)[3];
    //             penaltyWeights(4) = (config.chiVec)[4];
    //             physicalParams(0) = config.vehicleMass;
    //             physicalParams(1) = config.gravAcc;
    //             physicalParams(2) = config.horizDrag;
    //             physicalParams(3) = config.vertDrag;
    //             physicalParams(4) = config.parasDrag;
    //             physicalParams(5) = config.speedEps;
    //             const int quadratureRes = config.integralIntervs;

    //             traj.clear();

    //             if (!gcopter.setup(config.weightT,
    //                                iniState, finState,
    //                                hPolys, INFINITY,
    //                                config.smoothingEps,
    //                                quadratureRes,
    //                                magnitudeBounds,
    //                                penaltyWeights,
    //                                physicalParams))
    //             {
    //                 return;
    //             }

    //             {
    //                 // auto start = ros::Time::now();
    //                 auto start = std::chrono::high_resolution_clock::now();
    //                 if (std::isinf(gcopter.optimize(traj, config.relCostTol)))
    //                 {
    //                     return;
    //                 }
    //                 // auto end = ros::Time::now();
    //                 auto end = std::chrono::high_resolution_clock::now();
    //                 // logger->info("gcopter time cost: {}ms", (end - start).toSec() * 1e3);
    //                 logger->info("gcopter time cost: {}ms", 
    //                     std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
    //                 logger->info("gcopter smooth cost: {}", gcopter.getEnergy());
    //             }

    //             {
    //                 // auto start = ros::Time::now();
    //                 auto start = std::chrono::high_resolution_clock::now();
    //                 if (std::isinf(gcopter.optimizeTBB(traj, config.relCostTol)))
    //                 {
    //                     return;
    //                 }
    //                 // auto end = ros::Time::now();
    //                 auto end = std::chrono::high_resolution_clock::now();
    //                 // logger->info("gcopter time cost: {}ms", (end - start).toSec() * 1e3);
    //                 logger->info("gcopter TBB time cost: {}ms", 
    //                     std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
    //                 logger->info("gcopter TBB smooth cost: {}", gcopter.getEnergy());
    //             }

    //             if (traj.getPieceNum() > 0)
    //             {
    //                 trajStamp = ros::Time::now().toSec();
    //                 visualizer.visualize(traj, route);
                    
    //                 {
    //                 std::cout<<"start adminco_1\n";
    //                 adminco::ADMMMinCO adminco(shortPathVec,hPolys,config.debug);
    //                 adminco.setParameters(config.rho,config.debugTime);
    //                 // adminco.run(config.total_iter_num,config.step,config.endStep,config.FastStep,1);
    //                 adminco.run();
                    
    //                 std::cout<<"adminco_1 over"<<std::endl;
                    
    //                 adminco::ADMMMinCO adminco_lbfgs(shortPathVec,hPolys,config.debug);
    //                 adminco_lbfgs.setParameters(config.rho,config.debugTime);
    //                 // adminco_lbfgs.run(config.total_iter_num,config.step,config.endStep,config.FastStep,0);
    //                 adminco.run();
    //                 }

    //             }
    //         }
    //     }
    // }

    // inline void targetCallBack(const geometry_msgs::PoseStamped::ConstPtr &msg)
    // {
    //     if (mapInitialized&&odomInitialized)
    //     {
    //         ROS_WARN("mapInitialized and odomInitialized!!!!");
    //         if (startGoal.size() >= 2)
    //         {
    //             startGoal.clear();
    //         }
    //         double zGoal = config.mapBound[4] + config.dilateRadius +
    //                              fabs(msg->pose.orientation.z) *
    //                                  (config.mapBound[5] - config.mapBound[4] - 2 * config.dilateRadius);
    //         zGoal = config.z_goal;
    //         const Eigen::Vector3d goal(msg->pose.position.x, msg->pose.position.y, zGoal);
    //         if (voxelMap.query(goal) == 0)
    //         {
    //             visualizer.visualizeStartGoal(goal, 0.5, startGoal.size());
    //             startGoal.emplace_back(goal);
    //         }
    //         else
    //         {
    //             ROS_WARN("Infeasible Position Selected !!!\n");
    //         }

    //         plan();
    //     }
    //     return;
    // }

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
