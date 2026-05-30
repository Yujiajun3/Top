#include <Eigen/Eigen>
#include <bits/stdc++.h>
#include <tbb/tbb.h>
#include "gcopter/debug.hpp"
#include "gcopter/visualizer1d.hpp"
#include "gcopter/problem_cpu.h"
#include "gcopter/visualizer3d.hpp"
#include "gcopter/lbfgs.hpp"
#include <spdlog/spdlog.h>

using namespace Eigen;

#define DEBUG_FLAG 0
#define USE_FAST_ADMM 0


#if DEBUG_FLAG == 1
#define Print_t(...) print_helper(__VA_ARGS__)

template<typename... Args>
void print_helper(Args... args) {
    (std::cout << ... << args) << std::endl;
}

std::ofstream os("/home/yjj/ADMM_minco/log.txt");
template<typename... T>
void Print_f(const T&... str){
    (os <<...<< str) << std::endl;
}

#else
#define Print_t(...)
#define Print_f(...)


// void Print_Matrix(Matrix<double,5,3> M) \
//     {\
//         for(int i = 0; i < M.rows(); i++){ \
//                 std::cout<<M[i]<<std::endl; \
//             } \
//             std::cout << std::endl; \
//     }
    

#endif

#define WAYPOINTS_MAPPING_BEGIN(_T) \
    { \
        {1 ,pow(_T,1),pow(_T,2),pow(_T,3),pow(_T,4),pow(_T,5)}, \
        {0 ,1 ,2*pow(_T,1),3*pow(_T,2),4*pow(_T,3),5*pow(_T,4)}, \
        {0 ,0 ,2, 6*pow(_T,1),12*pow(_T,2),20*pow(_T,3)}, \
        {1 ,0 ,0, 0, 0, 0}, \
        {0 ,1 ,0, 0, 0, 0}, \
        {0 ,0 ,2, 0, 0, 0} \
    }

#define WAYPOINTS_MAPPING(_T) \
    { \
        {1 ,0 ,0, 0, 0, 0}, \
        {0 ,1 ,0, 0, 0, 0}, \
        {0 ,0 ,2, 0, 0, 0}, \
        {1 ,pow(_T,1),pow(_T,2),pow(_T,3),pow(_T,4),pow(_T,5)}, \
        {0 ,1 ,2*pow(_T,1),3*pow(_T,2),4*pow(_T,3),5*pow(_T,4)}, \
        {0 ,0 ,2, 6*pow(_T,1),12*pow(_T,2),20*pow(_T,3)} \
    }
#define Initial_A(_T) \
    { \
        {1 ,pow(_T,1),pow(_T,2),pow(_T,3),pow(_T,4),pow(_T,5)} \
    }
#define Initial_A_DERIVATIVE(_T) \
    { \
        {0 ,1 ,2*pow(_T,1),3*pow(_T,2),4*pow(_T,3),5*pow(_T,4)} \
    }
#define Initial_Vec(_T) \
    { \
        {0 ,1 ,2*pow(_T,1),3*pow(_T,2),4*pow(_T,3),5*pow(_T,4)} \
    }
#define Initial_Vec_DERIVATIVE(_T) \
    { \
        {0 ,0 ,2, 6*pow(_T,1),12*pow(_T,2),20*pow(_T,3)} \
    }
#define f_f(x,y) factorial(x)/factorial(y)

#define C2PVAJS(_T) \
    { \
        {pow(_T,0) ,pow(_T,1) ,pow(_T,2)         , pow(_T,3)         , pow(_T,4)         ,pow(_T,5)          }, \
        {0         ,pow(_T,0) ,f_f(2,1)*pow(_T,1), f_f(3,2)*pow(_T,2), f_f(4,3)*pow(_T,3), f_f(5,4)*pow(_T,4)}, \
        {0         ,0         ,f_f(2,0)*pow(_T,0), f_f(3,1)*pow(_T,1), f_f(4,2)*pow(_T,2), f_f(5,3)*pow(_T,3)}, \
        {0         ,0         ,0                 , f_f(3,0)*pow(_T,0), f_f(4,1)*pow(_T,1), f_f(5,2)*pow(_T,2)}, \
        {0         ,0         ,0                 , 0                 , f_f(4,0)*pow(_T,0), f_f(5,1)*pow(_T,1)} \
    }

#define C2PVAJS_DERIVATIVE(_T) \
    {\
        {0, 1, 2*pow(_T,1)  , 3*pow(_T,2)           , 4*pow(_T,3)           , 5*pow(_T,4)},\
        {0, 0, f_f(2,1)     , 2*f_f(3,2)*pow(_T,1)  , 3*f_f(4,3)*pow(_T,2)  , 4*f_f(5,4)*pow(_T,3)},\
        {0, 0, 0            , f_f(3,1)              , 2*f_f(4,2)*pow(_T,1)  , 3*f_f(5,3)*pow(_T,2)},\
        {0, 0, 0            , 0                     , f_f(4,1)              , 2*f_f(5,2)*pow(_T,1)},\
        {0, 0, 0            , 0                     , 0                     , f_f(5,1)}\
    }
#define C2PVA(_T) \
    { \
        {1,pow(_T,1),pow(_T,2),pow(_T,3),pow(_T,4),pow(_T,5)}, \
        {0,1,2*pow(_T,1),3*pow(_T,2),4*pow(_T,3),5*pow(_T,4)}, \
        {0,0,2,6*pow(_T,1),12*pow(_T,2),20*pow(_T,3)} \
    }

namespace adminco 
{
    class ADMMMinCO
    {
        public:
            typedef Eigen::Matrix3Xd PolyhedronV;
            typedef Eigen::MatrixX4d PolyhedronH;
            typedef std::vector<PolyhedronV> PolyhedraV;
            typedef std::vector<PolyhedronH> PolyhedraH;
        private:
            using Vector5d = Matrix<double,5,1>;
            using Vector6d = Matrix<double,6,1>;
            using Vector9d = Matrix<double,9,1>;
            using Vector15d = Matrix<double,15,1>;
            using Vector18d = Matrix<double,18,1>;
            using Vector30d = Matrix<double,30,1>;
            using Matrix6d = Matrix<double,6,6>;
            using Matrix18d = Matrix<double,18,18>;
            using Matrix5_3d = Matrix<double,5,3>;
            using Matrix6_3d = Matrix<double,6,3>;
            using Matrix10_3d = Matrix<double,10,3>;
            using Matrix3_18d = Matrix<double,3,18>;
            using Matrixnk_18d = Matrix<double,-1,18>;
            using Matrixn_6d = Matrix<double,-1,6>;
            using Vector10d = Matrix<double,10,1>;
            using Vector12d = Matrix<double,12,1>;
            
            double deltaT_0 = 1.0;
            double Rho = 3000;
            int Num_of_waypoints = 11;
            int iter_num_;
            double primal_residual_tolerance_ = 0.02;
            double boyd_scale_ = 10;
            double boyd_tau_ = 1.1;
            double _tolerance = 1e-10;
            const double v_max = 10;
            const double v_max_2 = 100;
            const int acc_max = 10;
            std::vector<Eigen::Vector3d> route;
            Eigen::Matrix3Xd m_shortPath;
            std::vector<Eigen::MatrixX4d> hPolys;
    
            const size_t SEG_NUM;
            const size_t LOCAL_VAR_NUM ;
            const size_t GLOBAL_VAR_NUM ;
            const size_t DUAL_VAR_NUM ;
            size_t SLACK_VAR_NUM ;

            static constexpr size_t NLOCAL = 6;
            static constexpr size_t NBEGIN_END = 3;

            ros::NodeHandle nh;

            Vector3d P_start,P_goal;
            // local variables storage
            std::vector<double> x;
            // global variables storage
            std::vector<double> z;
            // dual variables storage
            std::vector<double> u;

            // primal residual storage
            tbb::combinable<double> primal_residual_sum;
            tbb::combinable<double> dual_residual_sum;
            std::vector<double> primal_residual;
            std::vector<double> dual_residual;

            std::vector<double> rho_vec;

            VectorXd primal_residual_vec;
            VectorXd dual_residual_vec;
            std::vector<int> primal_cnt;

            VectorXd gap_z_vec;
            std::vector<double> gap_z;

            // slack variables storage
            std::vector<VectorXd> s;
            // euqality dual variables storage
            std::vector<VectorXd> v;
            // 避碰不等式约束系数矩阵A,及其导数A_d
            std::vector<Matrixnk_18d> A;
            std::vector<Matrixnk_18d> A_d;
            // 避碰不等式约束右端项b
            std::vector<VectorXd> b;


            // Dynamics Feasibility inequality constraints cofficient matrix
            std::vector<std::vector<Matrix3_18d>> A_vec;
            std::vector<std::vector<double>> Vec_2_waypoints;
            std::vector<std::vector<Matrix3_18d>> A_vec_d;
            std::vector<Matrixn_6d> A_acc;

            std::vector<Vector30d> u_i;
            std::vector<Vector30d> z_i;
            std::vector<std::vector<double>> w;
            std::vector<std::vector<double>> s_dy;
            
            // cost function value
            std::vector<double> m_cost_value;
            std::vector<std::pair<double, int>> m_cost_value_pair;

            // 每段的时间分配间隔
            std::vector<double> delta_T;

            std::vector<Matrix<double,5,6>> C_S1;
            std::vector<Matrix<double,5,6>> C_S2;
            std::vector<Matrix<double,10,6>> C_S;
            std::vector<Matrix<double, 30, 18>> C_S_3;

            std::vector<Matrix<double, 5, 6>> C_S1_d;
            std::vector<Matrix<double, 5, 6>> C_S2_d;
            std::vector<Matrix<double, 10, 6>> C_S_d;
            std::vector<Matrix<double, 30, 18>> C_S_3_d;

            std::vector<Matrix6d> Q0;
            std::vector<Matrix18d> Q;

            std::vector<Matrix6d> Q0_d;
            std::vector<Matrix18d> Q_d;

            Matrix6d PVA2C;
            Matrix<double, 5, 6> M_C2PVAJS;

            Visualizer1D visualizer;
            Visualizer3D visualizer3d;

            bool DEBUG_FLAG_;
            std::ostream& os1 = std::cout;


        public:
            ADMMMinCO(std::vector<Eigen::Vector3d> route,std::vector<Eigen::MatrixX4d> hPolys,bool DEBUG_FLAG_):
            route(route),hPolys(hPolys),DEBUG_FLAG_(DEBUG_FLAG_),
            SEG_NUM(route.size()-1),LOCAL_VAR_NUM(SEG_NUM*6),GLOBAL_VAR_NUM((SEG_NUM-1)*5),DUAL_VAR_NUM((SEG_NUM-1)*10),
            P_start(route.front()),P_goal(route.back()),
            x(LOCAL_VAR_NUM*3),z(GLOBAL_VAR_NUM*3),u(DUAL_VAR_NUM*3),
            C_S1(SEG_NUM, Matrix<double, 5, 6>::Zero()), C_S2(SEG_NUM, Matrix<double, 5, 6>::Zero()),
            C_S(SEG_NUM,Matrix<double, 10, 6>::Zero()),
            C_S_3(SEG_NUM,Eigen::Matrix<double, 30, 18>::Zero()),
            C_S1_d(SEG_NUM, Matrix<double, 5, 6>::Zero()), C_S2_d(SEG_NUM, Matrix<double, 5, 6>::Zero()),
            C_S_d(SEG_NUM,Matrix<double, 10, 6>::Zero()),
            C_S_3_d(SEG_NUM,Eigen::Matrix<double, 30, 18>::Zero()),
            Q0(SEG_NUM,Matrix6d::Zero()),Q(SEG_NUM,Matrix18d::Zero()),
            Q0_d(SEG_NUM,Matrix6d::Zero()),Q_d(SEG_NUM,Matrix18d::Zero()),
            PVA2C(Matrix6d(WAYPOINTS_MAPPING(deltaT_0)).inverse()),
            M_C2PVAJS(C2PVAJS(deltaT_0)),visualizer(nh,(Matrix6d::Identity())),visualizer3d(nh),
            primal_residual_sum([] { return 0.0; } ) ,
            dual_residual_sum([] { return 0.0; })
           
            {};
            
            ADMMMinCO() = delete;

            double getMaxVel()
            {
                return v_max;
            }

            double getMaxAcc()
            {
                return acc_max;
            }

            double getNumOfWPs()
            {
                return Num_of_waypoints;
            }

            double getSegNum()
            {
                return SEG_NUM;
            }

            double getPrimalResidualTol()
            {
                return primal_residual_tolerance_;
            }

            std::pair<double, double> getBoydParam()
            {
                return std::make_pair(boyd_scale_, boyd_tau_);
            }

            void setParameters(const double& rho)
            {
                Rho = rho;
                spdlog::info("Using Fixed Rho: rho = {}", Rho);
            }

            void initialize()
            {
                //std::cout<<"seg num: "<<SEG_NUM<<std::endl;
                Print_t("seg num: ",SEG_NUM);
                Print_t("hpolys size: ", hPolys.size());

                primal_residual_vec.resize(SEG_NUM - 1);
                dual_residual_vec.resize(SEG_NUM - 1);
                gap_z_vec.resize(SEG_NUM - 1);

                // assign the size of A,A_d,b,s,v
                A.resize(SEG_NUM);
                A_d.resize(SEG_NUM);
                b.resize(SEG_NUM);
                s.resize(SEG_NUM);
                v.resize(SEG_NUM);

                // 

                // assign the size of A_vec,A_vec_d,A_acc
                A_vec.resize(SEG_NUM, std::vector<Matrix3_18d>(Num_of_waypoints,Matrix3_18d::Zero()));
                A_vec_d.resize(SEG_NUM, std::vector<Matrix3_18d>(Num_of_waypoints,Matrix3_18d::Zero()));
                Vec_2_waypoints.resize(SEG_NUM);
                // A_acc.resize(SEG_NUM);

                // assign the size of u_i,z_i
                u_i.resize(SEG_NUM);
                z_i.resize(SEG_NUM);

                // assign the size of w, u_dy
                w.resize(SEG_NUM, std::vector<double>(Num_of_waypoints,0.0));
                s_dy.resize(SEG_NUM, std::vector<double>(Num_of_waypoints,0.0));

                // assign the size of delta_T
                delta_T.resize(SEG_NUM,deltaT_0);

                // assign the size of m_cost_value
                m_cost_value.resize(SEG_NUM,0.0);

                // adviod Matrix is ill-conditioned
                adviod_ill_conditioned();

                for (int i=0; i<SEG_NUM; i++) {

                    // Uav Trajectory Time Allocation using trapezoid rule
                    double distance = (route[i+1]-route[i]).norm();
                    update_delta_T_(distance,delta_T[i]);

                    // initialize Q0 and Q
                    Q0[i] =Eigen::Matrix<double, 6, 6>( MINIMUM_JERK(delta_T[i]));
                    Q[i].block(0,0,6,6) = Q0[i];
                    Q[i].block(6,6,6,6) = Q0[i];
                    Q[i].block(12,12,6,6) = Q0[i];

                    // initialize C_S1,C_S2,C_S,C_S_3
                    C_S1[i] = Eigen::Matrix<double, 5, 6>(C2PVAJS(0));
                    C_S2[i] = Eigen::Matrix<double, 5, 6>(C2PVAJS(delta_T[i]));
                    C_S[i].block<5,6>(0,0) = C_S1[i];
                    C_S[i].block<5,6>(5,0) = C_S2[i];
                    C_S_3[i].block<10,6>(0,0) = C_S[i];
                    C_S_3[i].block<10,6>(10,6) = C_S[i];
                    C_S_3[i].block<10,6>(20,12) = C_S[i];

                    // initialize A_vec
                    for (int j=0; j<Num_of_waypoints; j++) {
                        double _T = j*delta_T[i]/(Num_of_waypoints-1);
                        for (int k=0; k<3; k++) {
                            //对角矩阵,Initial_V初始化
                            A_vec[i][j].block<1,6>(k,6*k) = Matrix<double, 1,6>(Initial_Vec(_T));
                        }
                    }

                    // print all hpolys
                    Print_f("hpolys:",hPolys[i]);
                    // initialize x
                    Map<Matrix6_3d> x_map(x.data()+i*6*3);
                    Matrix6_3d start_goal;
                    start_goal<<route[i](0),route[i](1),route[i](2),
                                0,0,0,
                                0,0,0,
                                route[i+1](0),route[i+1](1),route[i+1](2),
                                0,0,0,
                                0,0,0;
                    PVA2C=Matrix6d(WAYPOINTS_MAPPING(delta_T[i])).inverse();
                    x_map=PVA2C*start_goal;
                    // Matrix6_3d x_map_test = x_map;
                    // std::cout << "start_goal" << i << ": " << start_goal << std::endl;
                    // std::cout << "delta_T" << i << ": " << delta_T[i] << std::endl;
                    // std::cout << "x_map" << i << ": " << x_map_test << std::endl;
                    
                    //initialize z
                    if (i==SEG_NUM-1) {
                        continue;
                    }
                    else {
                        Print_t("x_map:",x_map);
                        Map<Matrix5_3d> z_map(z.data()+i*5*3);
                        M_C2PVAJS=Matrix<double, 5, 6>(C2PVAJS(delta_T[i]));
                        z_map=M_C2PVAJS*x_map;
                        Print_f("z_map:",z_map);
                        
                    }
                }
            }

            // Uav Trajectory Time Allocation using trapezoid rule
            void update_delta_T_(const double& Distance, double& delta_T_i)
            {
                // 计算加速和减速阶段的时间及位移
                double t_accel = v_max / acc_max;
                double d_accel = 0.5 * acc_max * t_accel * t_accel; // 加速阶段位移

                double t_decel = t_accel; // 减速时间等于加速时间
                double d_decel = d_accel; // 减速阶段位移等于加速阶段位移

                // 判断是否存在匀速阶段
                double d_remaining = Distance - (d_accel + d_decel);
                if (d_remaining > 0) {
                    // 存在匀速阶段
                    double t_cruise = d_remaining / v_max;
                    double t_total = t_accel + t_cruise + t_decel;
                    delta_T_i = t_total;
                } else {
                    // 不存在匀速阶段，调整最大速度
                    double v_peak = sqrt(acc_max * Distance);
                    t_accel = v_peak / acc_max;
                    double t_total = 2 * t_accel;
                    delta_T_i = t_total;
                }
            }

            // set all variables of hpoly which is less than _tolerance to be zero
            void adviod_ill_conditioned(){
                for (int i=0; i<SEG_NUM; i++) {
                    for (int j=0; j<hPolys[i].rows(); j++) {
                        for (int k=0; k<hPolys[i].cols(); k++) {
                            if (fabs(hPolys[i](j,k)) < _tolerance) {
                                hPolys[i](j,k) = 0;
                            }
                        }
                    }
                }
            }

            void run(const int total_iter = 20000, const int step = 100, const int endStep = 10, const double FastStep = 0.1, const int ablation = 0){
                initialize();
                // visualizer.pack(x.data(),SEG_NUM,delta_T);
                // visualizer.show();
                // visualizer.close();

                auto start = std::chrono::high_resolution_clock::now();

#ifdef USE_FAST_ADMM
                // auto x_hat = x;
                auto z_hat = z;
                auto u_hat = u;

                auto prev_u_hat = u;
                auto prev_z_hat = z;

                spdlog::info("Using Fast ADMM");
#ifdef WITH_RESTART
                std::vector<double> c;
                double ita = 0.5;
#endif

                std::vector<double> alpha = {1.0, 1.0};
#endif

                Print_t ( "Initialized over " );
                // start ADMM consensus optimization
                // TICK(CPU)
                for(int cnt=0;cnt<total_iter;cnt++){
                    iter_num_ = cnt;

                    Print_t("Executing step: ",cnt);
                    // update the first x
                    update_x_first(x.data(),u.data(),z.data(),cnt,delta_T[0]);

                    // update x
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++)
                        {
                            if (ablation != 2)
                                update_x(x.data(),u.data(),z.data(),i,SEG_NUM,cnt,delta_T[i]);
                            else
                                update_x_lbfgs(x.data(),u.data(),z.data(),i,SEG_NUM,cnt,delta_T[i]);
                        }
                    });

                    

                    // update the last x
                    update_x_last(x.data(),u.data(),z.data(),SEG_NUM,cnt,delta_T[SEG_NUM-1]);

#ifdef USE_FAST_ADMM
                    // memcpy(x_hat.data(), x.data(), x.size() * sizeof(double));
                    Eigen::Map<Eigen::VectorXd> z_k(z.data(), z.size());
#endif

                    Print_t("update x over");

                    Map<Vector6d> x1_0(&(x.data()[0]));
                    Print_t("x[0]:",x1_0.transpose());

                    Map<Vector6d> x1_1(&(x.data()[18]));
                    Print_t("x[1]:",x1_1.transpose());

                    // update z
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM-1), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_z(x.data(),z.data(),i,delta_T[i],cnt);
                        }
                    });
                    // double total_primal_residual_sum = primal_residual_sum.combine(std::plus<double>());
                    // double total_dual_residual_sum = dual_residual_sum.combine(std::plus<double>());
                    // primal_residual.push_back(total_primal_residual_sum);
                    if (primal_residual.size()>=step) {
                        primal_residual.erase(primal_residual.begin());
                        dual_residual.erase(dual_residual.begin());
                        primal_cnt.erase(primal_cnt.begin());
                        rho_vec.erase(rho_vec.begin());
                        gap_z.erase(gap_z.begin());
                    }
                    primal_residual.push_back(primal_residual_vec.sum());
                    dual_residual.push_back(dual_residual_vec.sum());
                    primal_cnt.push_back(cnt);
                    gap_z.push_back(gap_z_vec.sum());
                    // dual_residual.push_back(total_dual_residual_sum);

#ifdef USE_FAST_ADMM
                    memcpy(z_hat.data(), z.data(), z.size() * sizeof(double));
                    Eigen::Map<Eigen::VectorXd> z_hat_k(z_hat.data(), z_hat.size());
                    // spdlog::info("Using Fast ADMM2");
#endif

                            

                    // spdlog::info("The {}th iteration",cnt);
                    // std::cout<<"The dual residual is: "<<dual_residual_vec.transpose()<<std::endl;
                    // maximum z_k+1 - zk
                    // get the index of the maximum element
                    // int max_index = std::distance(dual_residual_vec.begin(), std::max_element(dual_residual_vec.begin(), dual_residual_vec.end()));
                    // visualizer.emit_consensus_variable(Map<Matrix5_3d>(z.data() + 15 * max_index));

                    // int min_index = std::distance(primal_residual_vec.begin(), std::min_element(primal_residual_vec.begin(), primal_residual_vec.end()));
                    // visualizer.emit_consensus_variable(Map<Matrix5_3d>(z.data() + 15 * min_index));

                    

                    // update s
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_s(x.data(), s[i], i);
                        }
                    });

#ifdef USE_FAST_ADMM
                    // auto u_k = Eigen::VectorXd::Map(u.data(), u.size());
                    Eigen::Map<Eigen::VectorXd> u_k(u.data(), u.size());
#endif

                    // update u
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){ 
                            update_u(x.data(),u.data(),z.data(),i,SEG_NUM);
                        // test 1d update_u
                            //update_u_1d(x_1d.data(),u_1d.data(),z_1d.data(),i,SEG_NUM);
                        }
                    });
                    // update the first u
                    update_u_begin(x.data(),u.data(),z.data(),delta_T[0]);
                    // update the end u
                    update_u_end(x.data(),u.data(),z.data(),SEG_NUM);

#ifdef USE_FAST_ADMM
                    memcpy(u_hat.data(), u.data(), u.size() * sizeof(double));
                    // auto u_hat_k = Eigen::VectorXd::Map(u_hat.data(), u_hat.size());
                    Eigen::Map<Eigen::VectorXd> u_hat_k(u_hat.data(), u_hat.size());

#ifdef WITH_RESTART
                    auto c_k = 1.0 / Rho * (u_hat_k - u_k).squaredNorm() +
                            Rho * (z_hat_k - z_k).squaredNorm();
                    c.push_back(c_k);
                    if (c.size() < 2 || c.back() < ita * c[c.size() - 2])
                    {
#endif 
                        alpha.push_back(0.5 * (1 + sqrt(1 + 4 * alpha.back() * alpha.back())));

                        auto prev_z_hat_k = Eigen::VectorXd::Map(prev_z_hat.data(), prev_z_hat.size());
                        auto prev_u_hat_k = Eigen::VectorXd::Map(prev_u_hat.data(), prev_u_hat.size());
                        auto step_fast = (alpha[alpha.size() - 3] / alpha.back());
                        z_k = z_hat_k + FastStep * step_fast * (z_hat_k - prev_z_hat_k);
                        // z_k = z_hat_k;
                        u_k = u_hat_k + FastStep * step_fast * (u_hat_k - prev_u_hat_k);
                        // u_k = u_hat_k;

                        // spdlog::info("prev_z_hat_k norm: {}", prev_z_hat_k.norm());
                        // spdlog::info("prev_u_hat_k norm: {}", prev_u_hat_k.norm());
                        // spdlog::info("z_hat_k norm: {}", z_hat_k.norm());
                        // spdlog::info("u_hat_k norm: {}", u_hat_k.norm());
                        // spdlog::info("step_fast: {}", step_fast);
                        // spdlog::info("z_residual: {}", (z_hat_k - prev_z_hat_k).norm());
                        // spdlog::info("u_residual: {}", (u_hat_k - prev_u_hat_k).norm());

                        prev_z_hat = z_hat;
                        prev_u_hat = u_hat;
#ifdef WITH_RESART             
                    }
                    else
                    {
                        alpha.push_back(1.0);
                        z = prev_z_hat;
                        u = prev_u_hat;
                        c.back() = 1.0 / ita * c[c.size() - 2];
                    }
#endif
#endif

                    // update v
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_v(x.data(),v[i],i);
                        }
                    });
                    // update w
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_w(x.data(),w[i],i);
                        }
                    });

                    // calculate the cost function
                    m_cost_value_pair.push_back(std::make_pair(std::accumulate(m_cost_value.begin(), m_cost_value.end(), 0.0), cnt));
// #ifndef USE_FAST_ADMM
                    if (ablation != 1)
                    {
                        // Boyd ADMM Rhos update
                        if (primal_residual.back() > boyd_scale_ * dual_residual.back()) {
                            Rho *= boyd_tau_;
                        } else if (dual_residual.back() > boyd_scale_ * primal_residual.back()) {
                            Rho /= boyd_tau_;
                        
                        }

                        Rho=std::min(Rho,1e20);
                        Rho=std::max(Rho,1e-20); 
                    }

                    rho_vec.push_back(Rho);
// #endif
                    //visualizer.emit_num()

                    // Bilevel optimization
                    // update the time allocation delta_T
                    // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    // [&] (tbb::blocked_range<size_t> r){

                    //     for(size_t i = r.begin(); i < r.end();i++){
                    //         update_delta_T(x.data(),i,delta_T[i]);
                    //     }
                    // });
                    
                    if (cnt % step == 0) {
                    // //     // Print_t("The ",cnt,"th iteration");
                        spdlog::info("The {}th iteration",cnt);
                    // //     // std::ostringstream oss;
                    // //     // oss << "[";
                    // //     // for (size_t i = 0; i < delta_T.size(); ++i) {
                    // //     //     oss << delta_T[i];
                    // //     //     if (i != delta_T.size() - 1) {
                    // //     //         oss << ", ";
                    // //     //     }
                    // //     // }
                    // //     // oss << "]";
                    // //     // spdlog::info("The time allocation is:{} ",oss.str());
                    // //     for (size_t i = 0; i < Vec_2_waypoints.size(); ++i) {
                    // //         if (!Vec_2_waypoints[i].empty()) {
                    // //             std::cout << "Non-zero vector at index: " << i << std::endl;
                    // //             for (const auto& val : Vec_2_waypoints[i]) {
                    // //                 std::cout << val << " ";
                    // //             }
                    // //             std::cout << std::endl;
                    // //             // 把对应的飞行走廊hPoly打印出来
                    // //             std::cout << "hPoly: " << hPolys[i] << std::endl;
                    // //         }
                    // //     }
                    // //     spdlog::info("Primal_residual:{}",primal_residual.back());
                        // visualize();
                    //     visualizer3d.visualize(x, route, delta_T);
                    //     ///ros::Duration(1).sleep();
                    }

                    
                    // double last_residual = primal_residual[primal_residual.size() - 1];
                    // double second_last_residual = primal_residual[primal_residual.size() - 2];
                    // if (fabs(last_residual - second_last_residual) < 1e-2) {
                    //     // visualize();
                    //     auto end = std::chrono::high_resolution_clock::now();
                    //     std::chrono::duration<double> elapsed = end - start;
                    //     std::cout << "Optimization took " << elapsed.count() << " seconds." << std::endl;

                    //     break;
                    // }
                    // visualizer.emit(Visualizer1D::PRIMAL_RESIDUAL, primal_residual.back());
                    // visualizer.emit(Visualizer1D::DUAL_RESIDUAL, dual_residual.back());
                    // visualizer.emit(Visualizer1D::RHO, Rho);

                    if (cnt > endStep || 
                        (primal_residual.back()<pow(SEG_NUM*primal_residual_tolerance_,2)
                        && (dual_residual.back() < pow(SEG_NUM*primal_residual_tolerance_, 2)))) {

                        auto end = std::chrono::high_resolution_clock::now();
                        std::chrono::duration<double> elapsed = end - start;
                        std::cout << "Optimization took " << elapsed.count() << " seconds." << std::endl;
                        for (size_t i = 0; i < Vec_2_waypoints.size(); ++i) {
                            if (!Vec_2_waypoints[i].empty()) {
                                std::cout << "Non-zero vector at index: " << i << std::endl;
                                for (const auto& val : Vec_2_waypoints[i]) {
                                    std::cout << val << " ";
                                }
                                std::cout << std::endl;
                                // 把对应的飞行走廊hPoly打印出来
                                std::cout << "hPoly: " << hPolys[i] << std::endl;
                            }
                        }
                        spdlog::info("The {}th iteration",cnt);
                        spdlog::info("Primal_residual:{}",primal_residual.back());
                        spdlog::info("Dual_residual:{}",dual_residual.back());
                        spdlog::info("The cost value is:{}",m_cost_value_pair.back().first);

                        // visualize();
                        break;
                    }
                }
                // visualize the result in rviz
                // visualizer3d.visualize(x, route, delta_T);
            }

void run_single(const int total_iter = 20000, const int step = 100, const int endStep = 10, const double FastStep = 0.1, const int ablation = 0){
                initialize();
                // visualizer.pack(x.data(),SEG_NUM,delta_T);
                // visualizer.show();
                // visualizer.close();

                auto start = std::chrono::high_resolution_clock::now();

#ifdef USE_FAST_ADMM
                // auto x_hat = x;
                auto z_hat = z;
                auto u_hat = u;

                auto prev_u_hat = u;
                auto prev_z_hat = z;

                spdlog::info("Using Fast ADMM");
#ifdef WITH_RESTART
                std::vector<double> c;
                double ita = 0.5;
#endif

                std::vector<double> alpha = {1.0, 1.0};
#endif

                Print_t ( "Initialized over " );
                // start ADMM consensus optimization
                // TICK(CPU)
                for(int cnt=0;cnt<total_iter;cnt++){
                    iter_num_ = cnt;

                    Print_t("Executing step: ",cnt);
                    // update the first x
                    update_x_first(x.data(),u.data(),z.data(),cnt,delta_T[0]);

                    // update x
                    for(size_t i=0 ;i<SEG_NUM;i++)
                    {
                        if (ablation != 2)
                            update_x(x.data(),u.data(),z.data(),i,SEG_NUM,cnt,delta_T[i]);
                        else
                            update_x_lbfgs(x.data(),u.data(),z.data(),i,SEG_NUM,cnt,delta_T[i]);
                    }
                    // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    // [&] (tbb::blocked_range<size_t> r){

                    //     for(size_t i = r.begin(); i < r.end();i++)
                    //     {
                    //         if (ablation != 2)
                    //             update_x(x.data(),u.data(),z.data(),i,SEG_NUM,cnt,delta_T[i]);
                    //         else
                    //             update_x_lbfgs(x.data(),u.data(),z.data(),i,SEG_NUM,cnt,delta_T[i]);
                    //     }
                    // });

                    

                    // update the last x
                    update_x_last(x.data(),u.data(),z.data(),SEG_NUM,cnt,delta_T[SEG_NUM-1]);

#ifdef USE_FAST_ADMM
                    // memcpy(x_hat.data(), x.data(), x.size() * sizeof(double));
                    Eigen::Map<Eigen::VectorXd> z_k(z.data(), z.size());
#endif

                    Print_t("update x over");

                    Map<Vector6d> x1_0(&(x.data()[0]));
                    Print_t("x[0]:",x1_0.transpose());

                    Map<Vector6d> x1_1(&(x.data()[18]));
                    Print_t("x[1]:",x1_1.transpose());

                    for (int i=0; i<SEG_NUM-1; i++) {
                        // update z
                        update_z(x.data(),z.data(),i,delta_T[i],cnt);
                    }

                    // update z
                    // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM-1), 
                    // [&] (tbb::blocked_range<size_t> r){

                    //     for(size_t i = r.begin(); i < r.end();i++){
                    //         update_z(x.data(),z.data(),i,delta_T[i],cnt);
                    //     }
                    // });
                    // double total_primal_residual_sum = primal_residual_sum.combine(std::plus<double>());
                    // double total_dual_residual_sum = dual_residual_sum.combine(std::plus<double>());
                    // primal_residual.push_back(total_primal_residual_sum);
                    if (primal_residual.size()>=step) {
                        primal_residual.erase(primal_residual.begin());
                        dual_residual.erase(dual_residual.begin());
                        primal_cnt.erase(primal_cnt.begin());
                        rho_vec.erase(rho_vec.begin());
                        gap_z.erase(gap_z.begin());
                    }
                    primal_residual.push_back(primal_residual_vec.sum());
                    dual_residual.push_back(dual_residual_vec.sum());
                    primal_cnt.push_back(cnt);
                    gap_z.push_back(gap_z_vec.sum());
                    // dual_residual.push_back(total_dual_residual_sum);

#ifdef USE_FAST_ADMM
                    memcpy(z_hat.data(), z.data(), z.size() * sizeof(double));
                    Eigen::Map<Eigen::VectorXd> z_hat_k(z_hat.data(), z_hat.size());
                    // spdlog::info("Using Fast ADMM2");
#endif

                            

                    // spdlog::info("The {}th iteration",cnt);
                    // std::cout<<"The dual residual is: "<<dual_residual_vec.transpose()<<std::endl;
                    // maximum z_k+1 - zk
                    // get the index of the maximum element
                    // int max_index = std::distance(dual_residual_vec.begin(), std::max_element(dual_residual_vec.begin(), dual_residual_vec.end()));
                    // visualizer.emit_consensus_variable(Map<Matrix5_3d>(z.data() + 15 * max_index));

                    // int min_index = std::distance(primal_residual_vec.begin(), std::min_element(primal_residual_vec.begin(), primal_residual_vec.end()));
                    // visualizer.emit_consensus_variable(Map<Matrix5_3d>(z.data() + 15 * min_index));

                    

                    for (int i=0; i<SEG_NUM; i++) {
                        // update s
                        update_s(x.data(), s[i], i);
                    }
                    // // update s
                    // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    // [&] (tbb::blocked_range<size_t> r){

                    //     for(size_t i = r.begin(); i < r.end();i++){
                    //         update_s(x.data(), s[i], i);
                    //     }
                    // });

#ifdef USE_FAST_ADMM
                    // auto u_k = Eigen::VectorXd::Map(u.data(), u.size());
                    Eigen::Map<Eigen::VectorXd> u_k(u.data(), u.size());
#endif

                    // update u
                    // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    // [&] (tbb::blocked_range<size_t> r){

                    //     for(size_t i = r.begin(); i < r.end();i++){ 
                    //         update_u(x.data(),u.data(),z.data(),i,SEG_NUM);
                    //     // test 1d update_u
                    //         //update_u_1d(x_1d.data(),u_1d.data(),z_1d.data(),i,SEG_NUM);
                    //     }
                    // });

                    for (int i=0; i<SEG_NUM; i++) {
                        update_u(x.data(),u.data(),z.data(),i,SEG_NUM);
                    }
                    // update the first u
                    update_u_begin(x.data(),u.data(),z.data(),delta_T[0]);
                    // update the end u
                    update_u_end(x.data(),u.data(),z.data(),SEG_NUM);

#ifdef USE_FAST_ADMM
                    memcpy(u_hat.data(), u.data(), u.size() * sizeof(double));
                    // auto u_hat_k = Eigen::VectorXd::Map(u_hat.data(), u_hat.size());
                    Eigen::Map<Eigen::VectorXd> u_hat_k(u_hat.data(), u_hat.size());

#ifdef WITH_RESTART
                    auto c_k = 1.0 / Rho * (u_hat_k - u_k).squaredNorm() +
                            Rho * (z_hat_k - z_k).squaredNorm();
                    c.push_back(c_k);
                    if (c.size() < 2 || c.back() < ita * c[c.size() - 2])
                    {
#endif 
                        alpha.push_back(0.5 * (1 + sqrt(1 + 4 * alpha.back() * alpha.back())));

                        auto prev_z_hat_k = Eigen::VectorXd::Map(prev_z_hat.data(), prev_z_hat.size());
                        auto prev_u_hat_k = Eigen::VectorXd::Map(prev_u_hat.data(), prev_u_hat.size());
                        auto step_fast = (alpha[alpha.size() - 3] / alpha.back());
                        z_k = z_hat_k + FastStep * step_fast * (z_hat_k - prev_z_hat_k);
                        // z_k = z_hat_k;
                        u_k = u_hat_k + FastStep * step_fast * (u_hat_k - prev_u_hat_k);
                        // u_k = u_hat_k;

                        // spdlog::info("prev_z_hat_k norm: {}", prev_z_hat_k.norm());
                        // spdlog::info("prev_u_hat_k norm: {}", prev_u_hat_k.norm());
                        // spdlog::info("z_hat_k norm: {}", z_hat_k.norm());
                        // spdlog::info("u_hat_k norm: {}", u_hat_k.norm());
                        // spdlog::info("step_fast: {}", step_fast);
                        // spdlog::info("z_residual: {}", (z_hat_k - prev_z_hat_k).norm());
                        // spdlog::info("u_residual: {}", (u_hat_k - prev_u_hat_k).norm());

                        prev_z_hat = z_hat;
                        prev_u_hat = u_hat;
#ifdef WITH_RESART             
                    }
                    else
                    {
                        alpha.push_back(1.0);
                        z = prev_z_hat;
                        u = prev_u_hat;
                        c.back() = 1.0 / ita * c[c.size() - 2];
                    }
#endif
#endif

                    for (int i=0; i<SEG_NUM; i++) {
                        // update v
                        update_v(x.data(),v[i],i);
                    }
                    // // update v
                    // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    // [&] (tbb::blocked_range<size_t> r){

                    //     for(size_t i = r.begin(); i < r.end();i++){
                    //         update_v(x.data(),v[i],i);
                    //     }
                    // });
                    for (int i =0; i<SEG_NUM; i++) {
                        // update w
                        update_w(x.data(),w[i],i);
                    }
                    // update w
                    // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    // [&] (tbb::blocked_range<size_t> r){

                    //     for(size_t i = r.begin(); i < r.end();i++){
                    //         update_w(x.data(),w[i],i);
                    //     }
                    // });

                    // calculate the cost function
                    m_cost_value_pair.push_back(std::make_pair(std::accumulate(m_cost_value.begin(), m_cost_value.end(), 0.0), cnt));
// #ifndef USE_FAST_ADMM
                    if (ablation != 1)
                    {
                        // Boyd ADMM Rhos update
                        if (primal_residual.back() > boyd_scale_ * dual_residual.back()) {
                            Rho *= boyd_tau_;
                        } else if (dual_residual.back() > boyd_scale_ * primal_residual.back()) {
                            Rho /= boyd_tau_;
                        
                        }

                        Rho=std::min(Rho,1e20);
                        Rho=std::max(Rho,1e-20); 
                    }

                    rho_vec.push_back(Rho);
// #endif
                    //visualizer.emit_num()

                    // Bilevel optimization
                    // update the time allocation delta_T
                    // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    // [&] (tbb::blocked_range<size_t> r){

                    //     for(size_t i = r.begin(); i < r.end();i++){
                    //         update_delta_T(x.data(),i,delta_T[i]);
                    //     }
                    // });
                    
                    if (cnt % step == 0) {
                    // //     // Print_t("The ",cnt,"th iteration");
                        spdlog::info("The {}th iteration",cnt);
                    // //     // std::ostringstream oss;
                    // //     // oss << "[";
                    // //     // for (size_t i = 0; i < delta_T.size(); ++i) {
                    // //     //     oss << delta_T[i];
                    // //     //     if (i != delta_T.size() - 1) {
                    // //     //         oss << ", ";
                    // //     //     }
                    // //     // }
                    // //     // oss << "]";
                    // //     // spdlog::info("The time allocation is:{} ",oss.str());
                    // //     for (size_t i = 0; i < Vec_2_waypoints.size(); ++i) {
                    // //         if (!Vec_2_waypoints[i].empty()) {
                    // //             std::cout << "Non-zero vector at index: " << i << std::endl;
                    // //             for (const auto& val : Vec_2_waypoints[i]) {
                    // //                 std::cout << val << " ";
                    // //             }
                    // //             std::cout << std::endl;
                    // //             // 把对应的飞行走廊hPoly打印出来
                    // //             std::cout << "hPoly: " << hPolys[i] << std::endl;
                    // //         }
                    // //     }
                    // //     spdlog::info("Primal_residual:{}",primal_residual.back());
                        // visualize();
                    //     visualizer3d.visualize(x, route, delta_T);
                    //     ///ros::Duration(1).sleep();
                    }

                    
                    // double last_residual = primal_residual[primal_residual.size() - 1];
                    // double second_last_residual = primal_residual[primal_residual.size() - 2];
                    // if (fabs(last_residual - second_last_residual) < 1e-2) {
                    //     // visualize();
                    //     auto end = std::chrono::high_resolution_clock::now();
                    //     std::chrono::duration<double> elapsed = end - start;
                    //     std::cout << "Optimization took " << elapsed.count() << " seconds." << std::endl;

                    //     break;
                    // }
                    // visualizer.emit(Visualizer1D::PRIMAL_RESIDUAL, primal_residual.back());
                    // visualizer.emit(Visualizer1D::DUAL_RESIDUAL, dual_residual.back());
                    // visualizer.emit(Visualizer1D::RHO, Rho);

                    if (cnt > endStep || 
                        (primal_residual.back()<pow(SEG_NUM*primal_residual_tolerance_,2)
                        && (dual_residual.back() < pow(SEG_NUM*primal_residual_tolerance_, 2)))) {

                        auto end = std::chrono::high_resolution_clock::now();
                        std::chrono::duration<double> elapsed = end - start;
                        std::cout << "Optimization took " << elapsed.count() << " seconds." << std::endl;
                        for (size_t i = 0; i < Vec_2_waypoints.size(); ++i) {
                            if (!Vec_2_waypoints[i].empty()) {
                                std::cout << "Non-zero vector at index: " << i << std::endl;
                                for (const auto& val : Vec_2_waypoints[i]) {
                                    std::cout << val << " ";
                                }
                                std::cout << std::endl;
                                // 把对应的飞行走廊hPoly打印出来
                                std::cout << "hPoly: " << hPolys[i] << std::endl;
                            }
                        }
                        spdlog::info("The {}th iteration",cnt);
                        spdlog::info("Primal_residual:{}",primal_residual.back());
                        spdlog::info("Dual_residual:{}",dual_residual.back());
                        spdlog::info("The cost value is:{}",m_cost_value_pair.back().first);

                        // visualize();
                        break;
                    }
                }
                // visualize the result in rviz
                // visualizer3d.visualize(x, route, delta_T);
            }

            void visResult()
            {
                visualizer3d.visualize(x, route, delta_T);
            }

            std::pair<int, std::vector<double>> getResults()
            {
                std::vector<double> tmp = {primal_residual.back(), dual_residual.back(), m_cost_value_pair.back().first};
                return std::make_pair(iter_num_, tmp);
            }

            void visualize(){
                // visualizer.pack(x.data(), SEG_NUM,delta_T);
                // visualizer.show();
                //visualizer.showCost(m_cost_value_pair);
                visualizer.showResidual(rho_vec, primal_cnt,"Rho");
                visualizer.showResidual(primal_residual, primal_cnt,"Primal Residual");
                visualizer.showResidual(dual_residual, primal_cnt,"Dual Residual");
                visualizer.showResidual(gap_z, primal_cnt,"Gap z");
                visualizer.show_all();
                visualizer.close();
            }
            inline bool setup(
                    const Eigen::Matrix3d &initialPVA,
                    const Eigen::Matrix3d &terminalPVA,
                    const PolyhedraH &safeCorridor,
                    const double &smoothingFactor,
                    Eigen::Matrix3Xd &shortPath
                    )
                {

                    Eigen::Matrix3d headPVA = initialPVA;
                    Eigen::Matrix3d tailPVA = terminalPVA;
                    
                    PolyhedraH hPolytopes = safeCorridor;
                    PolyhedraV vPolytopes;

                    for (size_t i = 0; i < hPolytopes.size(); i++)
                    {
                        const Eigen::ArrayXd norms =
                            hPolytopes[i].leftCols<3>().rowwise().norm();
                        hPolytopes[i].array().colwise() /= norms;
                    }
                    if (!processCorridor(hPolytopes, vPolytopes))
                    {
                        return false;
                    }

                    double smoothEps = smoothingFactor;

                    getShortestPath(headPVA.col(0), tailPVA.col(0),
                                    vPolytopes, smoothEps, shortPath);//shortPath就是我们要的路径
                    //std::cout<<"shortPath:"<<shortPath.size()<<std::endl;

                
                    return true;
                }
                static inline bool processCorridor(const PolyhedraH &hPs,
                                           PolyhedraV &vPs)
                {
                    const int sizeCorridor = hPs.size() - 1;

                    vPs.clear();
                    vPs.reserve(2 * sizeCorridor + 1);

                    int nv;
                    PolyhedronH curIH;
                    PolyhedronV curIV, curIOB;
                    for (int i = 0; i < sizeCorridor; i++)
                    {
                        if (!geo_utils::enumerateVs(hPs[i], curIV))
                        {
                            return false;
                        }
                        nv = curIV.cols();
                        curIOB.resize(3, nv);
                        curIOB.col(0) = curIV.col(0);
                        curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
                        vPs.push_back(curIOB);

                        curIH.resize(hPs[i].rows() + hPs[i + 1].rows(), 4);
                        curIH.topRows(hPs[i].rows()) = hPs[i];
                        curIH.bottomRows(hPs[i + 1].rows()) = hPs[i + 1];
                        if (!geo_utils::enumerateVs(curIH, curIV))
                        {
                            return false;
                        }
                        nv = curIV.cols();
                        curIOB.resize(3, nv);
                        curIOB.col(0) = curIV.col(0);
                        curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
                        vPs.push_back(curIOB);
                    }

                    if (!geo_utils::enumerateVs(hPs.back(), curIV))
                    {
                        return false;
                    }
                    nv = curIV.cols();
                    curIOB.resize(3, nv);
                    curIOB.col(0) = curIV.col(0);
                    curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
                    vPs.push_back(curIOB);

                    return true;
                }

            static inline void getShortestPath(const Eigen::Vector3d &ini,
                                           const Eigen::Vector3d &fin,
                                           const PolyhedraV &vPolys,
                                           const double &smoothD,
                                            Eigen::Matrix3Xd &path)
                {
                    const int overlaps = vPolys.size() / 2;
                    Eigen::VectorXi vSizes(overlaps);
                    for (int i = 0; i < overlaps; i++)
                    {
                        vSizes(i) = vPolys[2 * i + 1].cols();
                    }
                    Eigen::VectorXd xi(vSizes.sum());
                    for (int i = 0, j = 0; i < overlaps; i++)
                    {
                        xi.segment(j, vSizes(i)).setConstant(sqrt(1.0 / vSizes(i)));
                        j += vSizes(i);
                    }

                    double minDistance;
                    void *dataPtrs[4];
                    dataPtrs[0] = (void *)(&smoothD);
                    dataPtrs[1] = (void *)(&ini);
                    dataPtrs[2] = (void *)(&fin);
                    dataPtrs[3] = (void *)(&vPolys);
                    lbfgs::lbfgs_parameter_t shortest_path_params;
                    shortest_path_params.past = 3;
                    shortest_path_params.delta = 1.0e-3;
                    shortest_path_params.g_epsilon = 1.0e-5;

                    lbfgs::lbfgs_optimize(xi,
                                        minDistance,
                                        &ADMMMinCO::costDistance,
                                        nullptr,
                                        nullptr,
                                        dataPtrs,
                                        shortest_path_params);

                    path.resize(3, overlaps + 2);
                    path.leftCols<1>() = ini;
                    path.rightCols<1>() = fin;
                    Eigen::VectorXd r;
                    for (int i = 0, j = 0, k; i < overlaps; i++, j += k)
                    {
                        k = vPolys[2 * i + 1].cols();
                        Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                        r = q.normalized().head(k - 1);
                        path.col(i + 1) = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
                                        vPolys[2 * i + 1].col(0);
                    }

                    return;
                }
                static inline double costDistance(void *ptr,
                                          const Eigen::VectorXd &xi,
                                          Eigen::VectorXd &gradXi)
                {
                    void **dataPtrs = (void **)ptr;
                    const double &dEps = *((const double *)(dataPtrs[0]));
                    const Eigen::Vector3d &ini = *((const Eigen::Vector3d *)(dataPtrs[1]));
                    const Eigen::Vector3d &fin = *((const Eigen::Vector3d *)(dataPtrs[2]));
                    const PolyhedraV &vPolys = *((PolyhedraV *)(dataPtrs[3]));

                    double cost = 0.0;
                    const int overlaps = vPolys.size() / 2;

                    Eigen::Matrix3Xd gradP = Eigen::Matrix3Xd::Zero(3, overlaps);
                    Eigen::Vector3d a, b, d;
                    Eigen::VectorXd r;
                    double smoothedDistance;
                    for (int i = 0, j = 0, k = 0; i <= overlaps; i++, j += k)
                    {
                        a = i == 0 ? ini : b;
                        if (i < overlaps)
                        {
                            k = vPolys[2 * i + 1].cols();
                            Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                            r = q.normalized().head(k - 1);
                            b = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
                                vPolys[2 * i + 1].col(0);
                        }
                        else
                        {
                            b = fin;
                        }

                        d = b - a;
                        smoothedDistance = sqrt(d.squaredNorm() + dEps);
                        cost += smoothedDistance;

                        if (i < overlaps)
                        {
                            gradP.col(i) += d / smoothedDistance;
                        }
                        if (i > 0)
                        {
                            gradP.col(i - 1) -= d / smoothedDistance;
                        }
                    }

                    Eigen::VectorXd unitQ;
                    double sqrNormQ, invNormQ, sqrNormViolation, c, dc;
                    for (int i = 0, j = 0, k; i < overlaps; i++, j += k)
                    {
                        k = vPolys[2 * i + 1].cols();
                        Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                        Eigen::Map<Eigen::VectorXd> gradQ(gradXi.data() + j, k);
                        sqrNormQ = q.squaredNorm();
                        invNormQ = 1.0 / sqrt(sqrNormQ);
                        unitQ = q * invNormQ;
                        gradQ.head(k - 1) = (vPolys[2 * i + 1].rightCols(k - 1).transpose() * gradP.col(i)).array() *
                                            unitQ.head(k - 1).array() * 2.0;
                        gradQ(k - 1) = 0.0;
                        gradQ = (gradQ - unitQ * unitQ.dot(gradQ)).eval() * invNormQ;

                        sqrNormViolation = sqrNormQ - 1.0;
                        if (sqrNormViolation > 0.0)
                        {
                            c = sqrNormViolation * sqrNormViolation;
                            dc = 3.0 * c;
                            c *= sqrNormViolation;
                            cost += c;
                            gradQ += dc * 2.0 * q;
                        }
                    }

                    return cost;
                }


                    //不等式系数A框架的构建,行数为n*NUM_K+NUM_K_LAST+NUM_K_NEXT，列数为18
            void INEQUALITY_A(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j){
                if (j==0) {
                    for (int m=0; m<NUM_K_LAST; m++) {
                        A.block<1,6>(m,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,0);
                        A.block<1,6>(m,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,1);
                        A.block<1,6>(m,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,2);
                    }
                }
                for(int i=0;i<NUM_K;i++){
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,0);
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,1);
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,2);
                }
                if (j==Num_of_waypoints-1) {
                    for (int n=0; n<NUM_K_NEXT; n++) {
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,0);
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,1);
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,2);
                    }
                
                }

            }
            void INEQUALITY_A_D(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j){
                if (j==0) {
                    for (int m=0; m<NUM_K_LAST; m++) {
                        A.block<1,6>(m,0) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly_LAST(m,0);
                        A.block<1,6>(m,6) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly_LAST(m,1);
                        A.block<1,6>(m,12) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly_LAST(m,2);
                    }
                }
                for(int i=0;i<NUM_K;i++){
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,0) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly(i,0);
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,6) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly(i,1);
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,12) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly(i,2);
                }
                if (j==Num_of_waypoints-1) {
                    for (int n=0; n<NUM_K_NEXT; n++) {
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,0) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly_NEXT(n,0);
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,6) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly_NEXT(n,1);
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,12) = Matrix<double, 1, 6>(Initial_A_DERIVATIVE(_T))*hpoly_NEXT(n,2);
                    }
                
                }

            }
            void INEQUALITY_A_0(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_NEXT,int j){

                for(int i=0;i<NUM_K;i++){
                    A.block<1,6>(i+j*NUM_K,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,0);
                    A.block<1,6>(i+j*NUM_K,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,1);
                    A.block<1,6>(i+j*NUM_K,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,2);
                }
                if (j==Num_of_waypoints-1) {
                    for (int n=0; n<NUM_K_NEXT; n++) {
                        A.block<1,6>(n+Num_of_waypoints*NUM_K,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,0);
                        A.block<1,6>(n+Num_of_waypoints*NUM_K,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,1);
                        A.block<1,6>(n+Num_of_waypoints*NUM_K,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,2);
                    }
                
                }

            }
            void INEQUALITY_A_N(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,double _T,int NUM_K,int NUM_K_LAST,int j){
                if (j==0) {
                    for (int m=0; m<NUM_K_LAST; m++) {
                        A.block<1,6>(m,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,0);
                        A.block<1,6>(m,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,1);
                        A.block<1,6>(m,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,2);
                    }
                }
                for(int i=0;i<NUM_K;i++){
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,0);
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,1);
                    A.block<1,6>(i+j*NUM_K+NUM_K_LAST,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(i,2);
                }

            }
            //不等式约束右端项b的构建，行数为n*NUM_K+NUM_K_LAST+NUM_K_NEXT，列数为1
            void INEQUALITY_B(VectorXd& b,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j){
                if (j==0) {
                    b.block(0,0,NUM_K_LAST,1) = hpoly_LAST.col(3);
                }

                b.block(j*NUM_K+NUM_K_LAST,0,NUM_K,1) = hpoly.col(3);

                if (j==Num_of_waypoints-1) {
                    b.block(Num_of_waypoints*NUM_K+NUM_K_LAST,0,NUM_K_NEXT,1) = hpoly_NEXT.col(3); 
                }
            }
            void INEQUALITY_B_0(VectorXd& b,const MatrixX4d& hpoly,const MatrixX4d& hpoly_NEXT,int NUM_K,int NUM_K_NEXT,int j){

                b.block(j*NUM_K,0,NUM_K,1) = hpoly.col(3);

                if (j==Num_of_waypoints-1) {
                    b.block(Num_of_waypoints*NUM_K,0,NUM_K_NEXT,1) = hpoly_NEXT.col(3); 
                }
            }
            void INEQUALITY_B_N(VectorXd& b,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,int NUM_K,int NUM_K_LAST,int j){
                if (j==0) {
                    b.block(0,0,NUM_K_LAST,1) = hpoly_LAST.col(3);
                }

                b.block(j*NUM_K+NUM_K_LAST,0,NUM_K,1) = hpoly.col(3);

            }

            // Dynamics Feasibility inequality constraints cofficient matrix A_vec
            void INEQUALITY_A_VEC(Matrixn_6d& A_vec,int _T,int j){

                //    A_vec.block<1,6>(j,0) = Matrix<double, 1, 6>(Initial_Vec(_T));

            }

            // Dynamics Feasibility inequality constraints cofficient matrix A_acc
            void INEQUALITY_A_ACC(Matrixn_6d& A_acc,int _T,int j){

                   // A_acc.block<1,6>(j,0) = Matrix<double, 1, 6>(Initial_Acc(_T));

            }

    private:
            // update x_first_segment
            void update_x_first(double* x,double* u,double* z,const int& cnt,const double& deltaT_i){

                // get quadratic item J 
                static const Matrix6d Q0(MINIMUM_JERK(deltaT_i));
                static const Matrix<double,5,6> C_S0(C2PVAJS(deltaT_i));
                static const Matrix<double,3,6> C_T0(C2PVA(0));
                Matrix18d Q = Matrix18d::Zero();
                Matrix<double, 15, 18>C_S = Matrix<double, 15, 18>::Zero();
                Matrix<double, 9, 18>C_T = Matrix<double, 9, 18>::Zero();
                // 对角分块矩阵
                Q.block<6,6>(0,0) = Q0;
                Q.block<6,6>(6,6) = Q0;
                Q.block<6,6>(12,12) = Q0;

                C_S.block(0,0,5,6) = C_S0;
                C_S.block(5,6,5,6) = C_S0;
                C_S.block(10,12,5,6) = C_S0;

                C_T.block(0,0,3,6) = C_T0;
                C_T.block(3,6,3,6) = C_T0;
                C_T.block(6,12,3,6) = C_T0;

                // initialize the first A[0] and b[0]
                int NUM_K=hPolys[0].rows();
                int NUM_K_NEXT=hPolys[1].rows();
                A[0].resize(NUM_K*Num_of_waypoints+NUM_K_NEXT,18);
                b[0].resize(NUM_K*Num_of_waypoints+NUM_K_NEXT,1);
                v[0].resize(NUM_K*Num_of_waypoints+NUM_K_NEXT,1);
                s[0].resize(NUM_K*Num_of_waypoints+NUM_K_NEXT,1);
                //std::cout<<"initialize A and b begin"<<std::endl;

                //if cnt=0,then v[0]=0,s[0]=0
                if (cnt==0){
                    v[0].setZero();
                    s[0].setZero();
                }

                for (int j=0;j<Num_of_waypoints;j++){

                    double _T=j*deltaT_i/(Num_of_waypoints-1);
                    
                    INEQUALITY_A_0(A[0], hPolys[0],hPolys[1], _T, NUM_K,NUM_K_NEXT,j);
                    //std::cout<<"initialize A over"<<std::endl;
                    INEQUALITY_B_0(b[0], hPolys[0],hPolys[1], NUM_K,NUM_K_NEXT,j);

                }

                //std::cout<<"initialize A and b over"<<std::endl;
                // get the current local variable value
                Map<Vector18d> _c(&x[0]);
                // get the current dual variable value
                Map<Vector15d> u_i(&u[0]);
                // get the related global variable value
                Map<Vector15d> z_i(&z[0]);
                // get the first slack variable value
                VectorXd s_i = s[0];
                // get the first inequality dual variable value
                VectorXd v_i = v[0];
                Print_f("s_i_0:",s_i.transpose());
                // now construct linear system
                Matrix<double,Dynamic,Dynamic> m;
                //SparseMatrix<double> _m;
                m.resize(3*(NLOCAL+NBEGIN_END),3*(NLOCAL+NBEGIN_END));
                //_m.resize(3*(NLOCAL+NBEGIN_END)+row_num,3*(NLOCAL+NBEGIN_END)+row_num);
                m.setZero();
                //Matrix<double,3*(NLOCAL+NBEGIN_END),3*(NLOCAL+NBEGIN_END)> M=Matrix<double,3*(NLOCAL+NBEGIN_END),3*(NLOCAL+NBEGIN_END)>::Zero();
                m.block<18,18>(0,0) = 2*Q + Rho*C_S.transpose()*C_S+Rho*A[0].transpose()*A[0];
                m.block<18,9>(0,18) = C_T.transpose();
                m.block<9,18>(18,0) = C_T;

                Print_f(m);

                Vector9d start;
                start<<P_start(0),0,0,P_start(1),0,0,P_start(2),0,0;
                Matrix<double,Dynamic,1> _b;
                _b.resize(3*(NLOCAL+NBEGIN_END),1);
                _b.block<18,1>(0,0) = Rho*C_S.transpose()*(z_i-u_i)+Rho*A[0].transpose()*(-b[0]-s_i-v_i);
                _b.block<9,1>(18,0) = start;
                //_b.block(27,0,row_num,1) = b[0]-s_i;
                // now get the close form solution
                Matrix<double,Dynamic,1> xy_star;
                xy_star.resize(3*(NLOCAL+NBEGIN_END),1);
                xy_star = m.inverse()*_b;
                // 使用稀疏LU分解求解
                // SimplicialLDLT<SparseMatrix<double>> solver;
                // _m=m.sparseView();
                // VectorXd xy_star = solver.compute(_m).solve(_b);
                // Print_f("xy_star:",xy_star.transpose());
                // Print_f("_b:",_b.transpose());
                // Print_f("m:",m);
                // // Print_f("m.inverse:",m.inverse());
                // // Print_f("m*m.inverse:",m*m.inverse());
                // Print_f("s_i:",s[0].transpose());
                // Print_f("b[0]:",b[0].transpose());
                // set the value back to x
                Print_f("m:",m);
                Print_f("b:",_b);
                Print_f("xy_star:",xy_star.transpose());
                _c = xy_star.block<18,1>(0,0);
                VectorXd x_0 = _c;
                Print_t("first x[0]:",_c.transpose());
                // std::cout << "Before first x[0]:" << _c.transpose() << std::endl;
                // //梯度投影法，||A_vec*x_i||^2<=v_max^2
                //     Vec_2_waypoints[0].clear();
                //     for (int j = 0; j<Num_of_waypoints; j++) {
                //         double v_waypoint = (A_vec[0][j]*_c).squaredNorm();
                //         if (v_waypoint > v_max_2) {
                //             Vec_2_waypoints[0].push_back(v_waypoint);
                //         }
                //     }
                //     if (Vec_2_waypoints[0].size() > 0) {
                //         std::cout<<"Vec_2_waypoints[0]:";
                //         std::for_each(Vec_2_waypoints[0].begin(), Vec_2_waypoints[0].end(), [](double v){std::cout << v << " ";});
                //         double vec_2_waypoint_max = *std::max_element(Vec_2_waypoints[0].begin(), Vec_2_waypoints[0].end());
                //         _c = sqrt(v_max_2/vec_2_waypoint_max)*_c;
                //         std::cout << "After first x[0]:" << _c.transpose() << std::endl;
                //     }

                m_cost_value[0] = CostFunction(x_0,0);
            }

            // update x_last_segment
             void update_x_last(double* x,double* u,double* z,const int& n,const int& cnt,const double& deltaT_i){

                // get quadratic item J 
                static const Matrix6d Q0(MINIMUM_JERK(deltaT_i));
                static const Matrix<double,5,6> C_S0(C2PVAJS(0));
                static const Matrix<double,3,6> C_T0(C2PVA(deltaT_i));
                Matrix18d Q = Matrix18d::Zero();
                Matrix<double, 15, 18>C_S = Matrix<double, 15, 18>::Zero();
                Matrix<double, 9, 18>C_T = Matrix<double, 9, 18>::Zero();
                // 对角分块矩阵
                Q.block<6,6>(0,0) = Q0;
                Q.block<6,6>(6,6) = Q0;
                Q.block<6,6>(12,12) = Q0;

                C_S.block(0,0,5,6) = C_S0;
                C_S.block(5,6,5,6) = C_S0;
                C_S.block(10,12,5,6) = C_S0;

                C_T.block(0,0,3,6) = C_T0;
                C_T.block(3,6,3,6) = C_T0;
                C_T.block(6,12,3,6) = C_T0;

                // initialize the last A[n-1] and b[n-1]
                int NUM_K=hPolys[n-1].rows();
                int NUM_K_LAST=hPolys[n-2].rows();
                A[n-1].resize(NUM_K*Num_of_waypoints+NUM_K_LAST,18);
                b[n-1].resize(NUM_K*Num_of_waypoints+NUM_K_LAST,1);
                v[n-1].resize(NUM_K*Num_of_waypoints+NUM_K_LAST,1);
                s[n-1].resize(NUM_K*Num_of_waypoints+NUM_K_LAST,1);

                //if cnt=0,then v[n-1]=0,s[n-1]=0
                if (cnt==0){
                    v[n-1].setZero();
                    s[n-1].setZero();
                }
                for (int j=0;j<Num_of_waypoints;j++){

                    double _T=j*deltaT_i/(Num_of_waypoints-1);
                    
                    INEQUALITY_A_N(A[n-1], hPolys[n-1],hPolys[n-2], _T, NUM_K,NUM_K_LAST,j);
                    INEQUALITY_B_N(b[n-1], hPolys[n-1],hPolys[n-2], NUM_K,NUM_K_LAST,j);

                }

                // get the current local variable value
                Map<Vector18d> _c(&x[3*6*(n-1)]);
                // get the current dual variable value
                Map<Vector15d> u_i(&u[3*(5+10*(n-2))]);
                // get the related global variable value
                Map<Vector15d> z_i(&z[3*5*(n-1-1)]);
                // get the last slack variable value，change the s_i equals to the last s[n-1]
                VectorXd s_i = s[n-1];
                // get the last inequality dual variable value
                VectorXd v_i = v[n-1];


                // now construct linear system
                Matrix<double,Dynamic,Dynamic> m;
                SparseMatrix<double> _m;
                m.resize(3*(NLOCAL+NBEGIN_END),3*(NLOCAL+NBEGIN_END));
                //_m.resize(3*(NLOCAL+NBEGIN_END)+row_num,3*(NLOCAL+NBEGIN_END)+row_num);
                m.setZero();
                m.block<18,18>(0,0) = 2*Q + Rho*C_S.transpose()*C_S+Rho*A[n-1].transpose()*A[n-1];
                m.block<18,9>(0,18) = C_T.transpose();
                m.block<9,18>(18,0) = C_T;

                Vector9d goal;
                goal<<P_goal(0),0,0,P_goal(1),0,0,P_goal(2),0,0;
                Matrix<double,Dynamic,1> _b;
                _b.resize(3*(NLOCAL+NBEGIN_END),1);
                _b.block<18,1>(0,0) = Rho*C_S.transpose()*(z_i-u_i)+Rho*A[n-1].transpose()*(-b[n-1]-s_i-v_i);
                _b.block<9,1>(18,0) = goal;
                // _b.block(27,0,row_num,1) = b[n-1]-s_i;
                // now get the close form solution
                Matrix<double,Dynamic,1> xy_star ;
                xy_star.resize(3*(NLOCAL+NBEGIN_END),1);
                xy_star = m.inverse()*_b;
                // 使用稀疏LU分解求解
                // SimplicialLDLT<SparseMatrix<double>> solver;
                // _m=m.sparseView();
                // VectorXd xy_star = solver.compute(_m).solve(_b);

                // set the value back to x
                _c = xy_star.block<18,1>(0,0);
                VectorXd x_n = _c;
                Print_f("x[n-1]:",_c.transpose());
                // // 梯度投影法，||A_vec*x_i||^2<=v_max^2

                // for (int j = 0; j<Num_of_waypoints; j++) {
                //     double v_waypoint = (A_vec[n-1][j]*_c).squaredNorm();
                //     if (v_waypoint > v_max_2) {
                //         Vec_2_waypoints[n-1].push_back(v_waypoint);
                //     }
                // }
                // if(Vec_2_waypoints[n-1].size() > 0){
                //     std::cout<<"Vec_2_waypoints[n-1]:";
                //     std::for_each(Vec_2_waypoints[n-1].begin(), Vec_2_waypoints[n-1].end(), [](double v){std::cout<<v<<" ";});
                //     double vec_2_waypoint_max = *std::max_element(Vec_2_waypoints[n-1].begin(), Vec_2_waypoints[n-1].end());
                //     _c = sqrt(v_max_2/vec_2_waypoint_max)*_c;
                //     Vec_2_waypoints[n-1].clear();
                // }

                m_cost_value[n-1] = CostFunction(x_n,n-1);
                
            }
            void update_x(double* x,
                          double* u,
                          double* z,
                          const int& i,
                          const int& n,
                          const int& cnt,
                          const double& deltaT_i){
            
                if(i==0 || i == n-1)return;
                //std::cout<<"initialize A and b begin"<<std::endl;
                // initialize A[i] and b[i] using the hPolys[i]'s left cols three and right one col respectively.
                // 对Num_of_waypoints个点分别使用INEQUALITY_A，并且按行存储在A[i]中

                // 可以放在外面进行//???
                static thread_local int NUM_K;
                static thread_local int NUM_K_LAST;
                static thread_local int NUM_K_NEXT;

                NUM_K=hPolys[i].rows();
                NUM_K_LAST=hPolys[i-1].rows();
                NUM_K_NEXT=hPolys[i+1].rows();

                A[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,18);
                b[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                v[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                s[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                // s_V_X[i].resize(Num_of_waypoints,1);
                // s_V_Y[i].resize(Num_of_waypoints,1);
                // s_V_Z[i].resize(Num_of_waypoints,1);

                // s_A_X[i].resize(Num_of_waypoints,1);
                // s_A_Y[i].resize(Num_of_waypoints,1);
                // s_A_Z[i].resize(Num_of_waypoints,1);

               // A_vec[i].resize(Num_of_waypoints,6);
                // A_acc[i].resize(Num_of_waypoints,6);
                // if cnt=0,then v[i]=0,s[i]=0
                if(cnt==0){
                    v[i].setZero();
                    s[i].setZero();
                }

                for (int j=0;j<Num_of_waypoints;j++){

                    double _T=j*deltaT_i/(Num_of_waypoints-1);
                    INEQUALITY_A(A[i], hPolys[i],hPolys[i-1],hPolys[i+1], _T, NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                    //std::cout<<"initialize A over"<<std::endl;
                    if (cnt==0)
                        INEQUALITY_B(b[i], hPolys[i],hPolys[i-1],hPolys[i+1],NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                    // 这里可以改进
                    // INEQUALITY_A_VEC(A_vec[i],_T,j);
                    // INEQUALITY_A_ACC(A_acc[i],_T,j);

                }
                //std::cout<<"initialize A and b over"<<std::endl;
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                Map<Vector6d> x_i_X(&x[3*6*i]);
                Map<Vector6d> x_i_Y(&x[3*6*i+6]);
                Map<Vector6d> x_i_Z(&x[3*6*i+12]);
                // get the current slack variable value
                VectorXd s_i = s[i];
                // get the current inequality dual variable value
                VectorXd v_i = v[i];

                // get the right dual variable value
                Map<Vector5d> u_i_x(&u[3*(5+10*(i-1))]);
                Map<Vector5d> u_i_y(&u[3*(5+10*(i-1))+5]);
                Map<Vector5d> u_i_z(&u[3*(5+10*(i-1))+10]);

                Map<Vector5d> u_i_x_plus_1(&u[3*(5+10*(i-1))+15]);
                Map<Vector5d> u_i_y_plus_1(&u[3*(5+10*(i-1))+20]);
                Map<Vector5d> u_i_z_plus_1(&u[3*(5+10*(i-1))+25]);
                //merge the u_i
                Vector30d u_i_temp;
                u_i[i]<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                u_i_temp<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                Print_t("u_i_temp:",u_i_temp.transpose());

                // get the right global variable value
                Map<Vector5d> z_i_x(&z[3*5*(i-1)]);
                Map<Vector5d> z_i_y(&z[3*5*(i-1)+5]);
                Map<Vector5d> z_i_z(&z[3*5*(i-1)+10]);

                Map<Vector5d> z_i_x_plus_1(&z[3*5*(i-1)+15]);
                Map<Vector5d> z_i_y_plus_1(&z[3*5*(i-1)+20]);
                Map<Vector5d> z_i_z_plus_1(&z[3*5*(i-1)+25]);
                //merge the z_i
                Vector30d z_i_temp;
                z_i[i]<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                z_i_temp<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                Print_t("z_i_temp:",z_i_temp.transpose());
                
                if(i==1){
                    Print_f("x_i: ",x_i.transpose());
                    Print_f("u_i: ",u_i[i].transpose());
                    Print_f("z_i: ",z_i[i].transpose());
                    Print_f("A[1]: ",A[i]);
                    Print_f("hPolys[1]: ",hPolys[i]);
                    // Print_f("b[i]: ",b[i]);
                    
                }
                
                // print the size of A[i] and b[i]

                Print_t("A[",i,"]'s size:",A[i].rows(),"*",A[i].cols());
                Print_t("b[",i,"]'s size:",b[i].rows(),"*",b[i].cols());
                // now construct P and q
                Matrix18d P = 2*Q[i] + Rho*C_S_3[i].transpose()*C_S_3[i]+Rho*A[i].transpose()*A[i];
                Print_t("P initialized");
                Vector18d q = Rho*(C_S_3[i].transpose()*(z_i_temp-u_i_temp)+A[i].transpose()*(-s_i-b[i]-v_i));
                Print_t("q initialized");
                if(i==1){
                    Print_f("Q: ",Q,"\n");
                    Print_f("C_T*C: ",Rho*C_S_3.transpose()*C_S_3,"\n");
                }
                if(i==1)Print_f("P: ",P,"\n");
                if(i==1)Print_f("q: ",q.transpose(),"\n");
                
                // get close form solution of x
                Vector18d x_i_plus = P.inverse()*q;

                if (i==1) {
                    Print_f("final x_i_plus: ",x_i_plus.transpose());
                    Print_f("final cost: ",finalCost);
                    //Print_f("final x_i_plus_2: ",x_i_plus_2.transpose());
                }
                
                // 梯度投影法，||A_vec*x_i||^2<=v_max^2
                {
                    Vec_2_waypoints[i].clear();
                    for (int j = 0; j<Num_of_waypoints; j++) {
                        double v_waypoint = (A_vec[i][j]*x_i_plus).squaredNorm();
                        if (v_waypoint > v_max_2) {
                            Vec_2_waypoints[i].push_back(v_waypoint);
                        }
                    }
                    if (Vec_2_waypoints[i].size() > 0) {
                        // if (i==1) {
                        //     std::cout<<"Vec_2_waypoints[i]: ";
                        //     std::for_each(Vec_2_waypoints[i].begin(), Vec_2_waypoints[i].end(), [](double v) {
                        //         std::cout << v << " ";
                        //     });
                        //     std::cout << std::endl;
                        // }
                        double vec_2_waypoint_max = *std::max_element(Vec_2_waypoints[i].begin(), Vec_2_waypoints[i].end());
                        x_i_plus = sqrt(v_max_2/vec_2_waypoint_max)*x_i_plus;
                    
                    }
                }
                //set the value back to x
                x_i = x_i_plus;

                m_cost_value[i]=CostFunction(x_i_plus,i);

            }
            void update_x_lbfgs(double* x,double* u,double* z,const int& i,const int& n,const int& cnt,const double& deltaT_i){
            
                if(i==0 || i == n-1)return;
                //std::cout<<"initialize A and b begin"<<std::endl;
                // initialize A[i] and b[i] using the hPolys[i]'s left cols three and right one col respectively.
                // 对Num_of_waypoints个点分别使用INEQUALITY_A，并且按行存储在A[i]中

                // 可以放在外面进行//???
                static thread_local int NUM_K;
                static thread_local int NUM_K_LAST;
                static thread_local int NUM_K_NEXT;

                NUM_K=hPolys[i].rows();
                NUM_K_LAST=hPolys[i-1].rows();
                NUM_K_NEXT=hPolys[i+1].rows();

                A[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,18);
                b[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                v[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                s[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                // s_V_X[i].resize(Num_of_waypoints,1);
                // s_V_Y[i].resize(Num_of_waypoints,1);
                // s_V_Z[i].resize(Num_of_waypoints,1);

                // s_A_X[i].resize(Num_of_waypoints,1);
                // s_A_Y[i].resize(Num_of_waypoints,1);
                // s_A_Z[i].resize(Num_of_waypoints,1);

               // A_vec[i].resize(Num_of_waypoints,6);
                // A_acc[i].resize(Num_of_waypoints,6);
                // if cnt=0,then v[i]=0,s[i]=0
                if(cnt==0){
                    v[i].setZero();
                    s[i].setZero();

                }

                for (int j=0;j<Num_of_waypoints;j++){

                    double _T=j*deltaT_i/(Num_of_waypoints-1);
                    INEQUALITY_A(A[i], hPolys[i],hPolys[i-1],hPolys[i+1], _T, NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                    //std::cout<<"initialize A over"<<std::endl;
                    if (cnt==0)
                        INEQUALITY_B(b[i], hPolys[i],hPolys[i-1],hPolys[i+1],NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                    // 这里可以改进
                    // INEQUALITY_A_VEC(A_vec[i],_T,j);
                    // INEQUALITY_A_ACC(A_acc[i],_T,j);

                }
                //std::cout<<"initialize A and b over"<<std::endl;
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                Eigen::VectorXd x_i_plus = x_i;
                Map<Vector6d> x_i_X(&x[3*6*i]);
                Map<Vector6d> x_i_Y(&x[3*6*i+6]);
                Map<Vector6d> x_i_Z(&x[3*6*i+12]);
                // get the current slack variable value
                VectorXd s_i = s[i];
                // get the current inequality dual variable value
                VectorXd v_i = v[i];

                // get the right dual variable value
                Map<Vector5d> u_i_x(&u[3*(5+10*(i-1))]);
                Map<Vector5d> u_i_y(&u[3*(5+10*(i-1))+5]);
                Map<Vector5d> u_i_z(&u[3*(5+10*(i-1))+10]);

                Map<Vector5d> u_i_x_plus_1(&u[3*(5+10*(i-1))+15]);
                Map<Vector5d> u_i_y_plus_1(&u[3*(5+10*(i-1))+20]);
                Map<Vector5d> u_i_z_plus_1(&u[3*(5+10*(i-1))+25]);
                //merge the u_i
                Vector30d u_i_temp;
                u_i[i]<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                u_i_temp<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                Print_t("u_i_temp:",u_i_temp.transpose());

                // get the right global variable value
                Map<Vector5d> z_i_x(&z[3*5*(i-1)]);
                Map<Vector5d> z_i_y(&z[3*5*(i-1)+5]);
                Map<Vector5d> z_i_z(&z[3*5*(i-1)+10]);

                Map<Vector5d> z_i_x_plus_1(&z[3*5*(i-1)+15]);
                Map<Vector5d> z_i_y_plus_1(&z[3*5*(i-1)+20]);
                Map<Vector5d> z_i_z_plus_1(&z[3*5*(i-1)+25]);
                //merge the z_i
                Vector30d z_i_temp;
                z_i[i]<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                z_i_temp<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                Print_t("z_i_temp:",z_i_temp.transpose());
                

                if(i==1&&cnt>1000){
                    Print_f("x_i: ",x_i.transpose());
                    Print_f("u_i: ",u_i[i].transpose());
                    Print_f("z_i: ",z_i[i].transpose());
                    Print_f("A[1]: ",A[i]);
                    Print_f("hPolys[1]: ",hPolys[i]);
                    // Print_f("b[i]: ",b[i]);
                    
                }
                
                /* Set the minimization parameters */
                lbfgs::lbfgs_parameter_t params;
                params.g_epsilon = 1.0e-8;
                params.past = 3;
                params.delta = 1.0e-8;

                double finalCost;
                //auto t1=std::chrono::steady_clock::now();
                /* Start minimization */
                lbfgs::lbfgs_optimize(  x_i_plus,
                                        finalCost,
                                        CostFunction,
                                        nullptr,
                                        nullptr,
                                        this,
                                        params,
                                        i
                                        );
                //auto t2=std::chrono::steady_clock::now();

                // print the A[i] and b[i]
                //std::cout<<"A["<<i<<"]:"<<A[i]<<std::endl;
                //std::cout<<"b["<<i<<"]:"<<b[i]<<std::endl;
                // print the size of A[i] and b[i]
                ///*  ****************************************************
                Print_t("A[",i,"]'s size:",A[i].rows(),"*",A[i].cols());
                Print_t("b[",i,"]'s size:",b[i].rows(),"*",b[i].cols());
                // // now construct P and q
                // Matrix18d P = 2*Q + Rho*C_S_3.transpose()*C_S_3+Rho*A[i].transpose()*A[i];
                // Print_t("P initialized");
                // Vector18d q = Rho*(C_S_3.transpose()*(z_i_temp-u_i_temp)+A[i].transpose()*(-s_i-b[i]-v_i));
                // Print_t("q initialized");
                if(i==1){
                    Print_f("Q: ",Q,"\n");
                    
                }
                // if(i==1)Print_f("P: ",P,"\n");
                // if(i==1)Print_f("q: ",q.transpose(),"\n");
                
                // // get close form solution of x
                // Vector18d x_i_plus_2 = P.inverse()*q;
                //*/
                if (i==1&&cnt>1000) {
                    //std::cout<<"Optimization finished in "<<std::chrono::duration<double,std::milli>(t2-t1).count()<<"ms"<<std::endl;
                    Print_f("final x_i_plus: ",x_i_plus.transpose());
                    Print_f("final cost: ",finalCost);
                    //Print_f("final x_i_plus_2: ",x_i_plus_2.transpose());
                }
                // set the value back to x
                x_i = x_i_plus;
            }
            /*#region update_x*/
            // update s
            // s^k+1=max(0,-A[i]*ci-b[i]-v[i])
            void update_s(double* x,VectorXd& s,const int& i)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                Map<Vector18d> x_i_plus(&x[3*6*(i+1)]);
                // get the row number of s
                size_t row_num = s.rows();
                // VectorXd min_vector(row_num,1e-4);
                VectorXd _Zero = VectorXd::Zero(row_num);
                // update the slack variable
                s = (-(A[i]*x_i+b[i]+v[i])).cwiseMax(_Zero);
                if (i==0) {
                    Print_f("A[0]:",A[i]);
                    Print_f("A[1]:",A[i+1]);
                    Print_f("x[0]:",x_i.transpose());
                    Print_f("x[1]:",x_i_plus.transpose());
                    Print_f("b[0]:",b[i].transpose());
                    Print_f("b[1]:",b[i+1].transpose());
                    Print_f("v[0]:",v[i].transpose());
                    Print_f("v[1]:",v[i+1].transpose());
                    Print_f("s[0]:",s.transpose());
                }
            }

            // update s_dy
            // 


            // update z
            void update_z(double* x,double* z,const int& i,const double& deltaT_i,const int& cnt){
                    
                Matrix<double,5,6> PVAJS0(C2PVAJS(0));
                Matrix<double,5,6> PVAJSf(C2PVAJS(deltaT_i));

                Map<Matrix6_3d> x_i(&x[3*6*i]);
                Map<Matrix6_3d> x_i_plus_1(&x[3*6*(i+1)]);
                Matrix5_3d x_i_pvajsf = PVAJSf*x_i;
                Matrix5_3d x_i_plus_1_pvajs0 = PVAJS0*x_i_plus_1;

                Map<Matrix5_3d> z_i(&z[3*5*i]);
                Matrix5_3d z_i_pre = z_i;
                z_i = 0.5*(x_i_pvajsf+x_i_plus_1_pvajs0);

                // primal_residual_sum.local()=0.5*((x_i_plus_1_pvajs0-x_i_pvajsf).col(0).squaredNorm()
                //                                 +(x_i_plus_1_pvajs0-x_i_pvajsf).col(1).squaredNorm()
                //                                 +(x_i_plus_1_pvajs0-x_i_pvajsf).col(2).squaredNorm());
                primal_residual_vec(i) = 0.5*((x_i_plus_1_pvajs0-x_i_pvajsf).col(0).squaredNorm()
                                                    +(x_i_plus_1_pvajs0-x_i_pvajsf).col(1).squaredNorm()
                                                    +(x_i_plus_1_pvajs0-x_i_pvajsf).col(2).squaredNorm());

                Eigen::Matrix<double, 12, 5> A_T_ = 
                        0.5 * (Eigen::Matrix<double, 12, 5>() << PVAJSf.transpose(), PVAJS0.transpose()).finished();

                // dual_residual_sum.local() = Rho*Rho * ((A_T_ * (z_i - z_i_pre).col(0)).squaredNorm()
                //                           + (A_T_ * (z_i - z_i_pre).col(1)).squaredNorm()
                //                           + (A_T_ * (z_i - z_i_pre).col(2)).squaredNorm());
                dual_residual_vec(i) = Rho*Rho * ((A_T_ * (z_i - z_i_pre).col(0)).squaredNorm()
                                          + (A_T_ * (z_i - z_i_pre).col(1)).squaredNorm()
                                          + (A_T_ * (z_i - z_i_pre).col(2)).squaredNorm());

                gap_z_vec(i) = (z_i - z_i_pre).col(0).squaredNorm()
                                    + (z_i - z_i_pre).col(1).squaredNorm()
                                    + (z_i - z_i_pre).col(2).squaredNorm();

                
                //     //print the x_i_pvajsf and x_i_plus_1_pvajs0
                //     std::cout<<"x_i_pvajsf:"<<x_i_pvajsf<<std::endl;
                //     std::cout<<"x_i_plus_1_pvajs0:"<<x_i_plus_1_pvajs0<<std::endl;
                //     // check the storage way of z_i
                //     std::cout<<"z_i:"<<z_i<<std::endl;
                    
                //     std::cout<<"z3"<<z[0+3]<<std::endl;
                //     std::cout<<"z4"<<z[0+4]<<std::endl;
                //     std::cout<<"z5"<<z[0+5]<<std::endl;
                //     std::cout<<"z6"<<z[0+6]<<std::endl;

                // }

                // if (i==2&&cnt>100&&cnt%2 ==0) {

                //     std::cout<<"z_i_pre:"<<z_i_pre<<std::endl;
                // }

            }

            void update_u_begin(double* x,double* u,double* z,const double& deltaT_i){

                static const Matrix<double,5,6> C_S(C2PVAJS(deltaT_i));

                // get the current local variable value
                Map<Matrix6_3d> x_i(&x[0]);

                // get the current dual variable value
                Map<Matrix5_3d> u_i(&u[0]);

                // get the global variable
                Map<Matrix5_3d> z_i(&z[0]);

                // update the dual variable
                u_i += C_S*x_i - z_i;
            }

            void update_u_end(double* x,double* u,double* z,int n){

                static const Matrix<double,5,6> C_S(C2PVAJS(0));
                
                // get the current local variable value
                Map<Matrix6_3d> x_i(&x[3*6*(n-1)]);

                // get the current dual variable value
                Map<Matrix5_3d> u_i(&u[3*(5+10*(n-1-1))]);

                // get the global variable
                Map<Matrix5_3d> z_i(&z[3*5*(n-1-1)]);

                // update the dual variable
                u_i += C_S*x_i - z_i;
            }   

            void update_u(double* x,double* u,double* z,int i,int n){

                if(i==0 || i==n-1)return ;
                // get the current local variable value
                Map<Matrix6_3d> x_i(&x[3*6*i]);

                // get the right dual variable value
                Map<Vector5d> u_i_x(&u[3*(5+10*(i-1))]);
                Map<Vector5d> u_i_y(&u[3*(5+10*(i-1))+5]);
                Map<Vector5d> u_i_z(&u[3*(5+10*(i-1))+10]);

                Map<Vector5d> u_i_x_plus_1(&u[3*(5+10*(i-1))+15]);
                Map<Vector5d> u_i_y_plus_1(&u[3*(5+10*(i-1))+20]);
                Map<Vector5d> u_i_z_plus_1(&u[3*(5+10*(i-1))+25]);
                //merge the u_i
                Matrix10_3d u_i;
                u_i<<u_i_x,u_i_y,u_i_z,u_i_x_plus_1,u_i_y_plus_1,u_i_z_plus_1;

                // get the right global variable value
                Map<Vector5d> z_i_x(&z[3*5*(i-1)]);
                Map<Vector5d> z_i_y(&z[3*5*(i-1)+5]);
                Map<Vector5d> z_i_z(&z[3*5*(i-1)+10]);

                Map<Vector5d> z_i_x_plus_1(&z[3*5*(i-1)+15]);
                Map<Vector5d> z_i_y_plus_1(&z[3*5*(i-1)+20]);
                Map<Vector5d> z_i_z_plus_1(&z[3*5*(i-1)+25]);
                // merge the z_i
                Matrix10_3d z_i;
                z_i<<z_i_x,z_i_y,z_i_z,z_i_x_plus_1,z_i_y_plus_1,z_i_z_plus_1;
                // update the dual variable
                u_i += C_S[i]*x_i - z_i;
                //back to the u
                u_i_x = u_i.block<5, 1>(0, 0);
                u_i_y = u_i.block<5, 1>(0, 1);
                u_i_z = u_i.block<5, 1>(0, 2);

                u_i_x_plus_1 = u_i.block<5, 1>(5, 0);
                u_i_y_plus_1 = u_i.block<5, 1>(5, 1);
                u_i_z_plus_1 = u_i.block<5, 1>(5, 2);
                // if (i==1) {
                //     std::cout<<"u_i:"<<u_i<<std::endl;
                //     std::cout<<"u_i_x:"<<u_i_x<<std::endl;
                //     std::cout<<"u_i_y:"<<u_i_y<<std::endl;
                //     std::cout<<"u_i_z:"<<u_i_z<<std::endl;
                //     std::cout<<"u_i_x_plus_1:"<<u_i_x_plus_1<<std::endl;
                // }
                

            }

            // update v
            // v^k+1 = v^k + A*x^k+1+s^k+1+b
            void update_v(double* x,VectorXd& v,const int& i)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);

                // update the inequality dual variable
                v += A[i]*x_i+s[i]+b[i];
                Print_t("v over");
            }

            // update w
            // w^k+1 = w^k + rho*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^2
            void update_w(double* x,std::vector<double>& w,const int& i)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                
                // update the inequality dual variable
                tbb::parallel_for(tbb::blocked_range<size_t>(0, Num_of_waypoints), 
                [&] (tbb::blocked_range<size_t> r){
                    for(size_t j = r.begin(); j < r.end(); j++){
                        double max_item = std::max(0.0, (A_vec[i][j] * x_i).squaredNorm() -  v_max_2);
                        w[j] += Rho * std::pow(max_item, 2);
                    }
                });
            }
            /*#endregion*/ 
            /**
                * @brief Cost Function : J = x_i^T*Q*x_i + (rpo/2)*||C_S*x_i-z_i+u_i||^2+(rho/2)*||A_i*x_i+b_i+s_i+v_i||^2
                * @param instance : the pointer of the optimization instance
                * @param x : the optimization variable
                * @param grad : the gradient of the cost function
                * @param iterator ：the segment iterator number
                * @return the value of the cost function
             */
            static inline double CostFunction(  void *instance,
                                                const Eigen::VectorXd &x,
                                                Eigen::VectorXd &g,
                                                const int& iterator)
            {
                double fx = 0.0;

                auto& obj = *static_cast<ADMMMinCO*>(instance);

                // compute the cost function
                // J = x_i^T*Q*x_i + (rpo/2)*||C_S*x_i-z_i+u_i||^2+(rho/2)*||A_i*x_i+b_i+s_i+v_i||^2
                fx += x.transpose()*obj.Q[iterator]*x+obj.Rho/2*(obj.C_S_3[iterator]*x-obj.z_i[iterator]+obj.u_i[iterator]).squaredNorm()+obj.Rho/2*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]).squaredNorm();

                // J += (rho/2)*||(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^2||^2   +   w[i][j]*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^2
                for (int j = 0; j<obj.Num_of_waypoints; j++) {
                    double max_item = std::max(0.0,(obj.A_vec[iterator][j]*x).squaredNorm() - obj. v_max_2);
                    fx += obj.Rho/2*std::pow(max_item, 4);
                    fx += obj.w[iterator][j]*std::pow(max_item, 2);
                }
                // compute the gradient
                g = 2*obj.Q[iterator]*x+obj.Rho*obj.C_S_3[iterator].transpose()*(obj.C_S_3[iterator]*x-obj.z_i[iterator]+obj.u_i[iterator])+obj.Rho*obj.A[iterator].transpose()*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]);
                // g += (rho/2)*4*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^3*(2*A_vec[iterator][j]^T*A_vec[iterator][j]^*x)   +   2*w[i][j]*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})*2*A_vec[iterator][j]^T*A_vec[iterator][j]^*x
                for (int j = 0; j<obj.Num_of_waypoints; j++) {
                    double max_item = std::max(0.0,(obj.A_vec[iterator][j]*x).squaredNorm() - obj. v_max_2);
                    g += 4*obj.Rho*std::pow(max_item, 3)*(obj.A_vec[iterator][j].transpose()*obj.A_vec[iterator][j]*x);
                    g += 4*obj.w[iterator][j]*max_item*(obj.A_vec[iterator][j].transpose()*obj.A_vec[iterator][j]*x);
                }
                return fx;

            }

            /**
                * @brief Cost Function : J = x_i^T*Q*x_i
                * @param x : the optimization variable
                * @param iterator ：the segment iterator number
                * @return the value of the cost function
             */
            double CostFunction(const Eigen::VectorXd &x,const int& iterator)
            {
                double fx = 0.0;

                // compute the cost function
                // J = x_i^T*Q*x_i 
                fx += x.transpose()*Q[iterator]*x;

                return fx;

            }
    };
}