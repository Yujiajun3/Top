      
#pragma once

#define USING_CPU

#ifdef USING_CPU
#include <Eigen/Eigen>
using namespace Eigen;

#elif defined(USING_GPU)
#include <EigenGPU.h>
#endif

#include <bits/stdc++.h>

#include "matplotlibcpp.h"

#include <ros/ros.h>
#include <std_msgs/Float64.h>

#include <chrono>
#include <thread>
#include <functional>
#include <string>


namespace plt = matplotlibcpp;

/**
 * @brief callback function trigger
 * @param f callback function with a parameter for a time
*/
inline void trigger(std::function<void(Matrix<double,18,1>,double)> f, std::vector<Eigen::Matrix<double,18,1>> cs,std::vector<double> seq){

    for(int i =0;i < seq.size();++i){
        double s = seq[i];
        Matrix<double,18,1> c = cs[i];
        for(double t = 0;t<s;t+=fmin(0.05,s-t)){
            f(c,t);
            auto milliseconds = std::chrono::duration<double, std::milli>(fmin(0.05,s-t));
            std::this_thread::sleep_for(milliseconds);
        }
    }
}

class Visualizer1D {

public:
    enum Type{
        POSITION,
        VELOCITY,
        ACCELERATION,
        JERK,
        SNAP,
        RHO,
        PRIMAL_RESIDUAL,
        DUAL_RESIDUAL,
        COST
    };

private:

    std::vector<std::string> _type = {
        "position",
        "velocity",
        "acceleration",
        "jerk",
        "snap",
        "rho",
        "primal_residual",
        "dual_residual",
        "cost"
    };

    using Vector6d = Matrix<double,6,1>;
    using Vector18d = Matrix<double,18,1>;
    using Matrix6d = Matrix<double,6,6>;

    std::vector<double> px,vx,ax,jx,sx,T;
    std::vector<int> cnt;
    std::vector<double> cost_val;

    Matrix6d _mapping;
    Vector6d c;

    // ros::Publisher pos_pub;
    // ros::Publisher vel_pub;
    // ros::Publisher accel_pub;
    // ros::Publisher jerk_pub;
    // ros::Publisher snap_pub;
    // ros::Publisher custom_pub;

    // ros::Publisher rho_pub;
    // ros::Publisher prime_residual_pub;
    // ros::Publisher dual_residual_pub;

    std::vector<ros::Publisher> pubs;

    std::thread th;
    
    double get_position(Vector6d c,double t){
        return c(0)+c(1)*t+c(2)*t*t+c(3)*t*t*t+c(4)*t*t*t*t+c(5)*t*t*t*t*t;
    }

    double get_velocity(Vector18d c,double t){
        double v_x = 0*c(0)+1*c(1)+2*c(2)*t+3*c(3)*t*t+4*c(4)*t*t*t+5*c(5)*t*t*t*t;
        double v_y = 0*c(6)+1*c(7)+2*c(8)*t+3*c(9)*t*t+4*c(10)*t*t*t+5*c(11)*t*t*t*t;
        double v_z = 0*c(12)+1*c(13)+2*c(14)*t+3*c(15)*t*t+4*c(16)*t*t*t+5*c(17)*t*t*t*t;
        return sqrt(v_x*v_x+v_y*v_y+v_z*v_z);
    }

    double get_acceleration(Vector18d c,double t){
        double a_x = 2*c(2)+6*c(3)*t+12*c(4)*t*t+20*c(5)*t*t*t;
        double a_y = 2*c(8)+6*c(9)*t+12*c(10)*t*t+20*c(11)*t*t*t;
        double a_z = 2*c(14)+6*c(15)*t+12*c(16)*t*t+20*c(17)*t*t*t;
        return sqrt(a_x*a_x+a_y*a_y+a_z*a_z);
    }


    double get_jerk(Vector6d c,double t){
        return 6*c(3)+24*c(4)*t+60*c(5)*t*t;
    }

    double get_snap(Vector6d c,double t){
        return 24*c(4)+120*c(5)*t;
    }

public:

    // Initialize the visualizer
    Visualizer1D(ros::NodeHandle& nh,Matrix6d mapping = Matrix6d::Identity()) : _mapping(mapping){

        for(int i=0;i<_type.size();++i){
            pubs.push_back(nh.advertise<std_msgs::Float64>("/visualizer1d/"+_type[i], 1000));
        }
        // NOTE: no matplotlib (plt::) call here on purpose, so matplotlib is only
        // loaded when convergence plotting is explicitly requested.
    }

    // Plot the ADMM convergence curves (primal/dual residual on a log scale and
    // the cost) in an interactive matplotlib window. Only called when the
    // PlotConvergence option is enabled.
    void plotConvergence(const std::vector<double>& primal,
                         const std::vector<double>& dual,
                         const std::vector<double>& cost) {
        std::vector<int> iters(cost.size());
        std::iota(iters.begin(), iters.end(), 0);

        plt::figure();
        plt::figure_size(1280, 960);

        plt::subplot(2, 1, 1);
        plt::semilogy(iters, primal, {{"label", "primal residual"}});
        plt::semilogy(iters, dual,   {{"label", "dual residual"}});
        plt::title("ADMM residual convergence");
        plt::xlabel("iteration");
        plt::ylabel("residual (log)");
        plt::legend();
        plt::grid(true);

        plt::subplot(2, 1, 2);
        plt::plot(iters, cost, {{"label", "cost"}});
        plt::title("cost convergence");
        plt::xlabel("iteration");
        plt::ylabel("cost");
        plt::legend();
        plt::grid(true);

        plt::show();
    }

    void pack(double* x,int n,const std::vector<double>& deltaT){
        for(int i=0;i<n;++i){
            Map<Vector18d> c(x+i*6*3);
            update(c,deltaT, i);
        }

        std::vector<Vector18d> c(n);
        for(int i=0;i<n;++i){
            c[i] = Map<Vector18d>(x+i*6*3);
        }
         th = std::thread(trigger, std::bind(&Visualizer1D::emit_pvaj,this,std::placeholders::_1,std::placeholders::_2),c,deltaT);
    }

    /**
     * @brief if idx == 0 update will manage incremental index counter 
    */
    void update(Vector18d c, const std::vector<double>& deltaT, size_t idx=0) {
        // Update the visualizer
        // if(idx == 0)idx = _idx_counter++;

        auto time_base = 0.0;
        for (int i=0; i<idx; i++)
            time_base+= deltaT[i];
        
        Vector6d c_x = c.head(6);
        for(double t=0;t<deltaT[idx];t+=0.05){
            T.push_back(time_base + t);
            px.push_back(get_position(c_x,t));
            vx.push_back(get_velocity(c,t));
            ax.push_back(get_acceleration(c,t));
            // jx.push_back(get_jerk(c,t));
            // sx.push_back(get_snap(c,t));
        }
    }

    /**
     * @brief emit each sampling plot p v a j s per 50 milliseconds
    */
    void emit_pvaj(Vector18d c,double t){

        std_msgs::Float64 p,v,a,j,s;
        Vector6d c_x = c.head(6);
        p.data = get_position(c_x,t);
        v.data = get_velocity(c,t);
        a.data = get_acceleration(c,t);
        j.data = get_jerk(c_x,t);
        s.data = get_snap(c_x,t);

        pubs[POSITION].publish(p);
        pubs[VELOCITY].publish(v);
        pubs[ACCELERATION].publish(a);
        pubs[JERK].publish(j);
        pubs[SNAP].publish(s);
    }

    /**
     * @brief emit each waypoints p v a j s per iteration
    */
    // void emit_consensus_variable(Matrix<double,5,3> z){
    //     std_msgs::Float64 p,v,a,j,s;
    //     p.data = z(0,0);
    //     v.data = z(1,0);
    //     a.data = z(2,0);
    //     j.data = z(3,0);
    //     s.data = z(4,0);

    //     pubs[POSITION].publish(p);
    //     pubs[VELOCITY].publish(v);
    //     pubs[ACCELERATION].publish(a);
    //     pubs[JERK].publish(j);
    //     pubs[SNAP].publish(s);
    // }

    void emit(Type type,double num){
        std_msgs::Float64 dat;
        dat.data = num;
        pubs[type].publish(dat);
    }

    void show() {
        // Show the visualizer
        // a matplotlib plot window is created
        plt::figure_size(2560, 1280);
        plt::plot(T,px,{{"label", "pos"}});
        plt::plot(T,vx,{{"label", "vel"}});
        plt::plot(T,ax,{{"label", "acc"}});
        // plt::plot(T,jx,{{"label", "jerk"}});
        // plt::plot(T,sx,{{"label", "snap"}});
        plt::legend();
        plt::show();
    }

    void showCost(const std::vector<std::pair<double ,int>>& cost){

        for(auto& c:cost){
            cost_val.push_back(c.first);
            cnt.push_back(c.second);
        }
        plt::figure();
        plt::figure_size(2560, 1280);
        plt::plot(cnt,cost_val,{{"label", "cost"}});
        plt::show();
    }

    void showResidual(const std::vector<double>& primal_r,const std::vector<int>& primal_cnt,const std::string& type="primal")
    {
        static int i = 1;
        //plt::figure();
        
        plt::subplot(1, 4, i);
        i >= 4 ? i = 1 : i++;
        plt::plot(primal_cnt,primal_r,{{"label", type}});
        plt::legend();

        // add a text annotation to the figure
        for (size_t i = 0 , n = primal_r.size(); i < n; ++i) {
                    std::ostringstream oss;
                    oss << std::fixed << std::setprecision(2) << primal_r[i];
                    plt::annotate(oss.str(), primal_cnt[i], primal_r[i]);
                }       
        // plt::show();
    }

    void show_all(){plt::show();}

    void close() {
        // Close the visualizer
        px.clear();
        vx.clear();
        ax.clear();
        jx.clear();
        sx.clear();
        T.clear();
        cnt.clear();
        cost_val.clear();
    }

    ~Visualizer1D() {
        // Destroy the visualizer
    }
};


// class Queue