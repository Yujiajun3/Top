#pragma once

#include <Eigen/Eigen>
#include <bits/stdc++.h>
#include <limits>
#include <numeric>
#include <tbb/tbb.h>
#include "gcopter/visualizer1d.hpp"
#include "gcopter/problem_cpu.h"
#include "gcopter/visualizer3d.hpp"
#include "gcopter/lbfgs.hpp"
#include <spdlog/spdlog.h>
#include <traj_utils/PolyTraj.h>
#include <gcopter/PolyTrajSer.h>
#include <gcopter/debug.hpp>


#include <unsupported/Eigen/KroneckerProduct>
using namespace Eigen;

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

#define C2P(_T) \
    { \
        {pow(_T,0) ,pow(_T,1) ,pow(_T,2)         , pow(_T,3)         , pow(_T,4)         ,pow(_T,5)          } \
    }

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

template <typename Func,typename Value, typename... Args>
void update_for(Value begin,Value end,Func func, Args&&... args)
#ifdef USE_PARALLEL
{
    tbb::parallel_for(tbb::blocked_range<Value>(begin, end), 
    [&] (tbb::blocked_range<Value> r){
        for(Value i = r.begin(); i < r.end();i++){
            func(i,std::forward<Args>(args)...);
        }
    });
}
#else
{
    for(Value i = begin;i < end; i++){
        func(i,std::forward<Args>(args)...);
    }
}
#endif

namespace adminco 
{
    class 
    ADMMMinCO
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
            using Matrix12d = Matrix<double,12,12>;
            using Matrix18d = Matrix<double,18,18>;
            using Matrix5_3d = Matrix<double,5,3>;
            using Matrix6_3d = Matrix<double,6,3>;
            using Matrix10_3d = Matrix<double,10,3>;
            using Matrix12_3d = Matrix<double,12,3>;
            using Matrix3_6d = Matrix<double,3,6>;
            using Matrix5_6d = Matrix<double,5,6>;
            using Matrix3_18d = Matrix<double,3,18>;
            using Matrixnk_18d = Matrix<double,-1,18>;
            using Matrixn_6d = Matrix<double,-1,6>;
            using Vector10d = Matrix<double,10,1>;
            using Vector12d = Matrix<double,12,1>;

            template<typename Scalar = double, int rows = Eigen::Dynamic, int cols = Eigen::Dynamic>
            class MatrixView{
                public:
                    MatrixView(Scalar* data, int total_matrices = std::numeric_limits<int>::max()):data_(data), total_matrices_(total_matrices) {}

                    Eigen::Map<Eigen::Matrix<Scalar, rows, cols>> operator[](int index) const {
                        if (index < 0 || index >= total_matrices_) {
                            throw std::out_of_range("Index out of range");
                        }
                        return Eigen::Map<Eigen::Matrix<Scalar, rows, cols>>(data_ + index * rows * cols);
                    }

                    // const Eigen::Matrix<Scalar, rows, cols>& operator()(int index) const {
                    //     if (index < 0 || index >= total_matrices_) {
                    //         throw std::out_of_range("Index out of range");
                    //     }
                    //     return Eigen::Map<const Eigen::Matrix<Scalar, rows, cols>>(data_ + index * rows * cols);
                    // }

                private:
                    Scalar* data_;
                    int total_matrices_;
            };

            using VecView15d = MatrixView<double, 15,1>;
            using VecView18d = MatrixView<double, 18,1>;
            using VecView30d = MatrixView<double, 30,1>;
            using MatView6_3d = MatrixView<double, 6, 3>;
            using MatView18_3d = MatrixView<double, 18, 3>;
            using MatView5_3d = MatrixView<double, 5, 3>;
            using MatView10_3d = MatrixView<double, 10, 3>;
            using MatView3_18d = MatrixView<double, 3, 18>;
            using MatViewnk_18d = MatrixView<double, Eigen::Dynamic, 18>;
            using MatViewn_6d = MatrixView<double, Eigen::Dynamic, 6>;

            double deltaT_0 = 1.0;
            double Rho = 3000;
            int Num_of_waypoints = 11;
            int Num_of_waypoints_dy = 11;
            double _tolerance = 1e-10;
            const double v_max = 10;
            const double v_max_2 = 100;
            const int acc_max = 10;
            std::vector<Eigen::Vector3d> route;
            Eigen::Matrix3Xd m_shortPath;
            std::vector<Eigen::MatrixX4d> hPolys;
    
            size_t SEG_NUM;
            const size_t LOCAL_VAR_NUM ;
            const size_t GLOBAL_VAR_NUM ;
            const size_t DUAL_VAR_NUM ;

            static constexpr size_t NLOCAL = 6;
            static constexpr size_t NBEGIN_END = 3;

            ros::NodeHandle nh;
            ros::Publisher traj_pub;

            Vector3d P_start,P_goal;
           
            std::vector<double> x;

            /* ************************ */
            /*  Minimum Control Efforts */
            /* ************************ */

            std::vector<Matrix6d> Q0;
            std::vector<Matrix18d> Q;

            /* ************************ */
            /*  Continusity Constraints */
            /* ************************ */

            std::vector<Matrix<double,5,6>> C_S1;
            std::vector<Matrix<double,5,6>> C_S2;
            std::vector<Matrix<double,10,6>> C_S;
            std::vector<Matrix<double, 30, 18>> C_S_3;

            // consensus variables
            std::vector<double> z;

            std::vector<double> z_hat;

            // equality dual variables
            std::vector<double> u;

            /* ************************ */
            /*     Safety Constrints    */
            /* ************************ */

            // collision avoidance inequality constraints
            std::vector<Matrixnk_18d> A;
            std::vector<VectorXd> b;

            // slack variables storage
            std::vector<VectorXd> s;

            // inequality dual variables
            std::vector<VectorXd> v;


            /* ************************************* */
            /*     Dynamic Feasibility Constrints    */
            /* ************************************* */

            // Dynamics Feasibility inequality constraints cofficient matrix
            std::vector<std::vector<Matrix3_18d>> A_vec;
            std::vector<Matrixn_6d> A_acc;

            std::vector<std::vector<double>> Vec_2_waypoints;

            // dual variables for dynamic feasibility constraints
            std::vector<std::vector<double>> w;
            std::vector<std::vector<VectorXd>> w_dy;

            std::vector<std::vector<VectorXd>> V_dy;

            std::vector<std::vector<double>> s_dy;


            /* ******************** */
            /*     Stop Critical    */
            /* ******************** */

            // primal residual storage
            tbb::combinable<double> primal_residual_sum;
            tbb::combinable<double> dual_residual_sum;
            std::vector<double> primal_residual;
            std::vector<double> dual_residual;

            std::vector<double> rho_vec;

            std::vector<double> primal_residual_vec;
            std::vector<double> dual_residual_vec;
            std::vector<int> primal_cnt;

            // test for residual
            std::vector<double> primal_residual_test;
            std::vector<double> dual_residual_test;

            std::vector<double> primal_residual_vec_test;
            std::vector<double> dual_residual_vec_test;
            std::vector<double> z_old;

            std::vector<double> pos_gap;
            std::vector<double> vec_gap;

            std::vector<double> gap_z_vec;
            std::vector<double> gap_z;


            /* ************************ */
            /*     Numerical Method     */
            /* ************************ */

            std::vector<Matrix6d> Q0_d;
            std::vector<Matrix18d> Q_d;

            std::vector<Matrix<double, 5, 6>> C_S1_d;
            std::vector<Matrix<double, 5, 6>> C_S2_d;
            std::vector<Matrix<double, 10, 6>> C_S_d;
            std::vector<Matrix<double, 30, 18>> C_S_3_d;

            // 避碰不等式约束系数矩阵A,及其导数A_d
            std::vector<Matrixnk_18d> A_d;

            // std::vector<std::vector<Matrix3_18d>> A_vec_d;

            Matrix6d PVA2C;
            Matrix<double, 5, 6> M_C2PVAJS_0;
            Matrix<double, 5, 6> M_C2PVAJS_T;

            std::vector<Vector30d> u_i;
            std::vector<Vector30d> z_i;
            
            // cost function value
            std::vector<double> m_cost_value;
            std::vector<double> cost_per_iter;
            std::vector<std::pair<double, int>> m_cost_value_pair;

            // 每段的时间分配间隔
            std::vector<double> delta_T;


            Visualizer1D visualizer;
            Visualizer3D visualizer3d;

            bool DEBUG_FLAG_;
            std::ostream& os1 = std::cout;

            double debug_time{};

            double r_p_,r_d_,cost_;


        public:

            int _iter = 0;
            
            ADMMMinCO(std::vector<Eigen::Vector3d> route,std::vector<Eigen::MatrixX4d> hPolys,bool DEBUG_FLAG_,double rho, double deltaT_0):
            route(route),hPolys(hPolys),DEBUG_FLAG_(DEBUG_FLAG_),
            SEG_NUM(route.size()-1),LOCAL_VAR_NUM(SEG_NUM*6),GLOBAL_VAR_NUM((SEG_NUM+1)*5),DUAL_VAR_NUM(SEG_NUM*10),
            P_start(route.front()),P_goal(route.back()),
            x(LOCAL_VAR_NUM*3),z(GLOBAL_VAR_NUM*3),z_old(GLOBAL_VAR_NUM*3),u(DUAL_VAR_NUM*3),
            C_S1(SEG_NUM, Matrix<double, 5, 6>::Zero()), C_S2(SEG_NUM, Matrix<double, 5, 6>::Zero()),
            C_S(SEG_NUM,Matrix<double, 10, 6>::Zero()),
            C_S_3(SEG_NUM,Eigen::Matrix<double, 30, 18>::Zero()),
            C_S1_d(SEG_NUM, Matrix<double, 5, 6>::Zero()), C_S2_d(SEG_NUM, Matrix<double, 5, 6>::Zero()),
            C_S_d(SEG_NUM,Matrix<double, 10, 6>::Zero()),
            C_S_3_d(SEG_NUM,Eigen::Matrix<double, 30, 18>::Zero()),
            Q0(SEG_NUM,Matrix6d::Zero()),Q(SEG_NUM,Matrix18d::Zero()),
            Q0_d(SEG_NUM,Matrix6d::Zero()),Q_d(SEG_NUM,Matrix18d::Zero()),
            PVA2C(Matrix6d(WAYPOINTS_MAPPING(deltaT_0)).inverse()),
            visualizer(nh,(Matrix6d::Identity())),visualizer3d(nh),
            primal_residual_sum([] { return 0.0; } ) ,
            dual_residual_sum([] { return 0.0; }),
            Rho(rho), debug_time(deltaT_0)
            {
                initialize();
            };
            
            ADMMMinCO() = delete;
            
            void initialize();

            void print_state(int i){
                    // Print the state of the trajectory at index i
                    if (i < 0 || i >= SEG_NUM) {
                        print("Index out of range for printing state.");
                        return;
                    }
                    
                    MatView6_3d x_vec(x.data());
                    MatView5_3d z_vec(z.data());
                    MatView10_3d u_vec(u.data());

                    Matrix10_3d z_hat_i;
                    z_hat_i << z_vec[i], z_vec[i+1];

                    print("Segment: ", i);
                    print("rp: ",r_p_,"rd:_",r_d_);
                    print("x: ", x_vec[i]);
                    print("z: ", z_hat_i);
                    print("u: ", u_vec[i]);
                    print("v: ", v[i]);
                    print("s: ", s[i]);
                    print_vec("w: ", w[i]);
                    print_vec("w_dy: ", w_dy[i]);
                    print_vec("V_dy: ", V_dy[i]);

                    print_vec("primal_residual_vec",primal_residual_vec);
                    print_vec("dual_residual_vec",dual_residual_vec);

                    // print("C_S1: ", C_S1[i]);
                    // print("C_S2: ", C_S2[i]);
                    // print("C_S: ", C_S[i]);
                    // print("C_S_3: ", C_S_3[i]);
            }

            void split(int i=0,double ratio = 0.5){

                std::cout << "Splitting trajectory at index: " << i << std::endl;
                std::cout << "Ratio: " << ratio << std::endl;
                double t_i = ratio * delta_T[i];
                double t_i_plus_1 = ratio * delta_T[i];
                
                // Split the trajectory at index i
                if (i < 0 || i > SEG_NUM - 1) {
                    Print_t("Invalid index for splitting trajectory.");
                    return;
                }

                MatView6_3d mx(x.data());
                
                // Mapping from 6x3 -> 3x3 ; 6x3 -> 1x3

                /**
                    px0 py0 pz0
                    vx0 vy0 vz0
                    ax0 ay0 az0
                    pxf pyf pzf
                    vxf vyf vzf
                    axf ayf azf (6x3)
                */
                
                // get D_0^T \in R^{3x3}
                auto F_i_minus_1 = Matrix3_6d(C2PVA(0));
                auto D_i_minus_1 = F_i_minus_1 * mx[i];

                // get D_2^T \in R^{3x3}
                auto E_i_plus_1 = Matrix3_6d(C2PVA(delta_T[i]));
                auto D_i_plus_1 = E_i_plus_1 * mx[i];

                // get D_1^T \in R^{1x3}
                auto D_i = Matrix<double,3,6>(C2PVA(t_i)).topRows(1) * mx[i];

                // construct two new segments
                /**
                    D_{i-1} sx3 (3x3)
                    D_{i}   1x3
                    0       5x3
                    D_{i+1} sx3 (3x3)
                */
                Matrix12_3d B;
                B << D_i_minus_1, 
                     D_i,
                     Matrix<double,5,3>::Zero(),
                     D_i_plus_1;

                // construct mapping M
                /**
                    F_{i-1}     3x6
                    E_i F_i     6x12
                        E_{i+1} 3x6
                */
                Matrix12d M = Matrix12d::Zero();
                M.block<3,6>(0,0) = Matrix3_6d(C2PVA(0));
                M.block<1,6>(3,0) = Matrix<double,1,6>(C2P(t_i));
                M.block<5,6>(4,0) = Matrix<double,5,6>(C2PVAJS(t_i));
                M.block<5,6>(4,6) = - Matrix<double,5,6>(C2PVAJS(0));
                M.block<3,6>(9,6) = Matrix3_6d(C2PVA(delta_T[i]));
                
                // std::cout << "M: " << M << std::endl;
                // get new c_i and c_i_plus_1
                // auto c_vec = M.colPivHouseholderQr().solve(b);
                auto res = M.inverse() * B;

                //extern x
                mx[i] = res.block<6,3>(0,0);
                Matrix6_3d c_i_plus_1 = res.block<6,3>(6,0);
                x.insert(x.begin() + (i + 1) * 6 * 3, c_i_plus_1.data(), c_i_plus_1.data()+c_i_plus_1.size());

                /* *********** */
                /*  Objective  */
                /* *********** */
                
                // initialze Q0 and Q
                Q[i] =  Eigen::kroneckerProduct(Matrix3d::Identity(), 
                    Matrix6d(MINIMUM_JERK(t_i))
                );

                Q.insert(Q.begin() + i + 1, Q[i]);

                /* ************************ */
                /*  Continusity Constraints */
                /* ************************ */

                // add 5x6
                C_S1[i] = Matrix<double, 5, 6>(C2PVAJS(0));
                C_S1.insert(C_S1.begin() + i + 1, C_S1[i]);
                C_S2[i] = Matrix<double, 5, 6>(C2PVAJS(t_i));
                C_S2.insert(C_S2.begin() + i + 1, C_S2[i]);

                // add 10x6
                C_S[i] = Matrix<double, 10, 6>::Zero();
                C_S[i].block<5,6>(0,0) = C_S1[i];
                C_S[i].block<5,6>(5,0) = C_S2[i];
                C_S.insert(C_S.begin() + i + 1, C_S[i]);

                // 30x18
                C_S_3[i] = Eigen::kroneckerProduct(Matrix3d::Identity(), C_S[i]);
                C_S_3.insert(C_S_3.begin() + i + 1, C_S_3[i]);

                // continuous dual variables
                std::vector<double> u_i_plus_1(30,0.0);//?初始化给0合理吗
                u.insert(u.begin() + i + 1, u_i_plus_1.begin(), u_i_plus_1.end());


                // equality consensus variables

                MatView5_3d z_vec(z.data());

                Matrix5_3d z_i_plus_1 = Matrix5_6d(C2PVAJS(t_i)) * mx[i];
                z.insert(z.begin() + (i + 1) * 5 * 3, z_i_plus_1.data(),z_i_plus_1.data()+z_i_plus_1.size());

                /* ************************ */
                /*     Safety Constrints    */
                /* ************************ */

                // initialize A b
                int NUM_K;
                int NUM_K_LAST = 0;
                int NUM_K_NEXT = 0;

                if((i != 0) && (i != SEG_NUM-1)){ 
                    NUM_K_LAST=hPolys[i-1].rows();
                    NUM_K_NEXT=hPolys[i+1].rows();
                }

                if (i == 0) {
                    NUM_K_NEXT=hPolys[i+1].rows();
                }

                if (i == SEG_NUM-1) {
                    NUM_K_LAST=hPolys[i-1].rows();
                }

                NUM_K=hPolys[i].rows();
                
                // Certainly problem here
                Matrixnk_18d A_i_plus_1;
                
                //! wrong NEXT应该在下方
                //! wrong 时间错误
                // Print_split("A_i_raw.rows()",A[i].rows());
                // Print_split("A_i_raw.cols()",A[i].cols());
                // Print_split("A_i_raw\n",A[i]);
                A_i_plus_1.resize(NUM_K*Num_of_waypoints+NUM_K_NEXT,18);
                A_i_plus_1 = A[i].bottomRows(NUM_K*Num_of_waypoints+NUM_K_NEXT);
                //! 对的
                // A[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST,18);
                A[i].conservativeResize(NUM_K*Num_of_waypoints+NUM_K_LAST,18);
                // Print_split("NUM_K",NUM_K);
                // Print_split("NUM_K_LAST",NUM_K_LAST);
                // Print_split("NUM_K_NEXT",NUM_K_NEXT);
                // Print_split("A_i_plus_1.rows()",A_i_plus_1.rows());
                // Print_split("A_i_plus_1.cols()",A_i_plus_1.cols());
                // Print_split("A_i.rows()",A[i].rows());
                // Print_split("A_i.cols()",A[i].cols());
                // Print_split("A_i_plus_1\n",A_i_plus_1);
                // Print_split("A_i\n",A[i]);

                VectorXd b_i_plus_1;
                b_i_plus_1.resize(NUM_K*Num_of_waypoints+NUM_K_NEXT);
                b_i_plus_1 = b[i].bottomRows(NUM_K*Num_of_waypoints+NUM_K_NEXT);
                // b[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST);
                b[i].conservativeResize(NUM_K*Num_of_waypoints+NUM_K_LAST);

                // int sample_i = 0;
                // for (int j=0;j<Num_of_waypoints;j++) {
                //     double _T = j * delta_T[i] / (Num_of_waypoints - 1);
                //     if(_T <= t_i){
                //         if (i == 0) {
                //             INEQUALITY_A_0(A[0], hPolys[0],hPolys[1], _T, NUM_K,0,j);
                //             INEQUALITY_B_0(b[0], hPolys[0],hPolys[1], NUM_K,0,j);
                //         }
                //         else if (i == SEG_NUM-1) {
                //             INEQUALITY_A_N(A[i], hPolys[i],hPolys[i-1], _T, NUM_K,NUM_K_LAST,j);
                //             INEQUALITY_B_N(b[i], hPolys[i],hPolys[i-1], NUM_K,NUM_K_LAST,j);
                //         }
                //         else {
                //             INEQUALITY_A(A[i], hPolys[i], hPolys[i-1],hPolys[i+1], _T, NUM_K,NUM_K_LAST,0,j);
                //             INEQUALITY_B(b[i], hPolys[i], hPolys[i-1],hPolys[i+1], NUM_K,NUM_K_LAST,0,j);
                //         }
                //         sample_i++;
                //     }
                //     else{
                //         if (i == 0) {
                //             INEQUALITY_A_0(A_i_plus_1, hPolys[0],hPolys[1], _T-t_i, NUM_K,NUM_K_NEXT,j);
                //             INEQUALITY_B_0(b_i_plus_1, hPolys[0],hPolys[1], NUM_K,NUM_K_NEXT,j);
                //         }
                //         else if (i == SEG_NUM-1) {
                //             INEQUALITY_A_N(A_i_plus_1,hPolys[i], hPolys[i-1], _T-t_i, NUM_K,0,j);
                //             INEQUALITY_B_N(b_i_plus_1,hPolys[i], hPolys[i-1], NUM_K,0,j);
                //         }
                //         else {
                //             INEQUALITY_A(A_i_plus_1, hPolys[i],hPolys[i-1],hPolys[i+1], _T-t_i, NUM_K,0
                //                 ,NUM_K_NEXT,j-sample_i);
                //             INEQUALITY_B(b_i_plus_1, hPolys[i],hPolys[i-1],hPolys[i+1], NUM_K,0,NUM_K_NEXT,j-sample_i);
                //         }
                //     }
                // }
                // A[i].resize(NUM_K*sample_i+NUM_K_LAST,18);
                // b[i].resize(NUM_K*sample_i+NUM_K_LAST);
                // A_i_plus_1.resize(NUM_K*(Num_of_waypoints - sample_i)+NUM_K_NEXT,18);
                // b_i_plus_1.resize(NUM_K*(Num_of_waypoints - sample_i)+NUM_K_NEXT);

                A.insert(A.begin() + i + 1, A_i_plus_1);

                b.insert(b.begin() + i + 1, b_i_plus_1);
                
                // same for s and v
                // dual variable
                VectorXd v_i_plus_1;
                v[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST);
                v_i_plus_1.resize(NUM_K*(Num_of_waypoints)+NUM_K_NEXT);
                v_i_plus_1.setZero();
                v.insert(v.begin() + i + 1, v_i_plus_1);

                // slack variables
                VectorXd s_i_plus_1;
                s[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST);
                s_i_plus_1.resize(NUM_K*(Num_of_waypoints)+NUM_K_NEXT);
                s_i_plus_1.setZero();
                s.insert(s.begin() + i + 1, s_i_plus_1);
                
                /* ******************************* */
                /* dynamic feasibility constraints */
                /* ******************************* */
                // sample_i = 0;
                A_vec.insert(A_vec.begin() + i + 1, A_vec[i]);
                // for (int j = 0; j < Num_of_waypoints_dy; j++) {
                //     double _T = j * delta_T[i] / (Num_of_waypoints_dy - 1);
                //     if(_T <= t_i){
                //         A_vec[i][j] = Eigen::kroneckerProduct(Matrix3d::Identity(),Matrix<double, 1, 6>(Initial_Vec(_T)));
                //         sample_i ++;
                //     }
                //     else{
                //         A_vec[i+1][j] = Eigen::kroneckerProduct(Matrix3d::Identity(),Matrix<double, 1, 6>(Initial_Vec(_T-t_i)));
                //     }
                // }
                // A_vec[i].resize(sample_i);
                // A_vec[i+1].resize(Num_of_waypoints_dy - sample_i);
                
                // dynamic consensus variables
                // V_dy[i].resize(sample_i);
                V_dy.insert(V_dy.begin() + i + 1, std::vector<VectorXd>(Num_of_waypoints_dy, VectorXd::Zero(3)));

                // dynamic dual variables
                // w[i].resize(sample_i);
                // w_dy[i].resize(sample_i);
                // w.insert(w.begin() + i + 1, std::vector<double>(Num_of_waypoints_dy - sample_i, 0.0));
                w_dy.insert(w_dy.begin() + i + 1, std::vector<VectorXd>(Num_of_waypoints_dy , VectorXd::Zero(3)));

                /* ******** */
                /* duration */
                /* ******** */

                delta_T[i] = t_i;
                delta_T.insert(delta_T.begin() + i + 1, t_i_plus_1);

                /* ************* */
                /* Stop Critical */
                /* ************* */

                primal_residual_vec.insert(primal_residual_vec.begin() + i + 1, 0.0);
                dual_residual_vec.insert(dual_residual_vec.begin() + i + 1, 0.0);
                primal_residual_vec_test.insert(primal_residual_vec_test.begin() + i + 1, 0.0);
                dual_residual_vec_test.insert(dual_residual_vec_test.begin() + i + 1, 0.0);

                /* ***** */
                /* Other */
                /* ***** */

                // gap_z.insert(gap_z.begin()+i+1,0.0);
                // gap_z_vec.insert(gap_z_vec.begin()+i+1,0.0);
                // pos_gap.insert(pos_gap.begin()+i+1,0.0);
                // vec_gap.insert(vec_gap.begin()+i+1,0.0);
                SEG_NUM++;

            }

            void run(bool debug_test,const int total_iter = 20000, const int step = 100, const int endStep = 10, const double FastStep = 0.1,bool debug_lbfgs = 1);
            // void run_new(size_t maximum_step = 10000);
            // void run(size_t maximum_step = 10000);

            void run_new(size_t maximum_step = 10000){
                // timer
                auto start = std::chrono::high_resolution_clock::now();

                bool debug_test = true;
                
                for(;;_iter++){

                    Print_t("Iteration: ", _iter);
                    // update x
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_x(i,x.data(),u.data(),z.data());
                    });

                    // update V-dynamic
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_V_dy(i,x.data(),V_dy[i]);
                    });

                    // update z first and z last here
                    update_z_bound(x.data(), z.data(), z_old.data());

                    // update z
                    update_for((size_t)1, SEG_NUM, [&](size_t i){
                        update_z(i,x.data(),z.data(),z_old.data());
                    });

                    // update residual
                    update_for((size_t)0, SEG_NUM-1, [&](size_t i){
                        update_r_old(i,x.data(),z.data(),z_old.data());
                    });

                    // update_for((size_t)0, SEG_NUM, [&](size_t i){
                    //     update_r(i,x.data(),z.data(),z_old.data());
                    // });

                    r_p_ = std::accumulate(primal_residual_vec.begin(), primal_residual_vec.end()-1, 0.0);
                    r_d_ = std::accumulate(dual_residual_vec.begin(), dual_residual_vec.end()-1, 0.0);
                    if (debug_test){
                        primal_residual.push_back(r_p_);
                        dual_residual.push_back(r_d_);
                    }
                    
                    // Print_split("*************************",_iter,"*************************");
                    // for (size_t i = 0; i < primal_residual_vec.size(); ++i) {
                    //     if (debug_test)
                    //     {
                    //         Print_split("primal_residual_vec[",i,"]:",primal_residual_vec[i]);
                    //         Print_split("dual_residual_vec[",i,"]:",dual_residual_vec[i]);
                    //     }
                    //     else{
                    //         Print_split("primal_residual_test[",i,"]:",primal_residual_vec_test[i]);
                    //         Print_split("dual_residual_test[",i,"]:",dual_residual_vec_test[i]);
                    //     }
                    // }

                    // update s
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_s(i,x.data(),s[i]);
                    });

                    // update u
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_u(i,x.data(),u.data(),z.data());
                    });

                    // update v
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_v(i,x.data(),v[i]);
                    });

                    // update w
                    // update_for((size_t)0, SEG_NUM, [&](size_t i){
                    //     update_w_lbfgs(x.data(),w[i],i);
                    // });

                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_w_close(i,x.data(),w_dy[i]);
                    });

                    // calculate the cost function
                    cost_ = std::accumulate(m_cost_value.begin(), m_cost_value.end(), 0.0);
                    cost_per_iter.push_back(cost_);

                    // Boyd ADMM rhos update
                    if(debug_test){
                        if(r_p_ > 10* r_d_){
                            Rho *= 1.1;
                        }
                        else if(r_d_ > 10 * r_p_){
                            Rho /= 1.1;
                        }
                    }
                    Rho=std::min(Rho,1e20);
                    Rho=std::max(Rho,1e-20); 
                    rho_vec.push_back(Rho);

                    // if(_iter >= 0 && _iter <5)
                    // {
                    //     print("Run new Iteration: ", _iter);
                    //     print_state(SEG_NUM-1);
                    // }

                    if (_iter >= maximum_step||(r_p_<SEG_NUM*pow(0.1,2) && r_d_<SEG_NUM*pow(0.1,2))) {
                        
                        auto end = std::chrono::high_resolution_clock::now();
                        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
                        spdlog::info("optim took {} milliseconds.",duration.count());

                        if(_iter >= maximum_step)
                            spdlog::info("Stop at Max iteration: {}", _iter);
                        else
                            spdlog::info("Converged at iteration: {}", _iter);
                        spdlog::info("primal residual: {}", r_p_);
                        spdlog::info("dual residual: {}", r_d_);
                        spdlog::info("The cost value is: {}", cost_per_iter.back());

                        break;
                    }
                }
            }
            void run(size_t maximum_step = 10000){

                // timer
                auto start = std::chrono::high_resolution_clock::now();

                bool debug_test = true;
                for(;;_iter++){
                    
                    Print_t("Iteration: ", iter_);
                    // update x
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_x(i,x.data(),u.data(),z.data(),SEG_NUM,_iter);
                    });

                    // update V-dynamic
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_V_dy(i,x.data(),V_dy[i]);
                    });

                    // update z
                    update_for((size_t)0, SEG_NUM+1, [&](size_t i){
                        update_z(i,x.data(),z.data(),debug_test);
                    });

                    // update residual
                    // update_for((size_t)0, SEG_NUM, [&](size_t i){
                    //     update_residual(i,x.data(),z.data());
                    // });

                    r_p_ = std::accumulate(primal_residual_vec.begin(), primal_residual_vec.end()-1, 0.0);
                    r_d_ = std::accumulate(dual_residual_vec.begin(), dual_residual_vec.end()-1, 0.0);
                    if (debug_test){
                        primal_residual.push_back(r_p_);
                        dual_residual.push_back(r_d_);
                    }

                    // update s
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_s(i,x.data(),s[i]);
                    });

                    // update u
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_u(i,x.data(),u.data(),z.data(),debug_test);
                    });

                    // update v
                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_v(i,x.data(),v[i]);
                    });

                    // update w
                    // update_for((size_t)0, SEG_NUM, [&](size_t i){
                    //     update_w_lbfgs(x.data(),w[i],i);
                    // });

                    update_for((size_t)0, SEG_NUM, [&](size_t i){
                        update_w_close(i,x.data(),w_dy[i]);
                    });

                    // calculate the cost function
                    cost_ = std::accumulate(m_cost_value.begin(), m_cost_value.end(), 0.0);
                    cost_per_iter.push_back(cost_);

                    // Boyd ADMM rhos update
                    if(debug_test){
                        if(r_p_ > 10* r_d_){
                            Rho *= 1.1;
                        }
                        else if(r_d_ > 10 * r_p_){
                            Rho /= 1.1;
                        }
                    }
                    Rho=std::min(Rho,1e20);
                    Rho=std::max(Rho,1e-20); 
                    rho_vec.push_back(Rho);
                    
                    // if((_iter >= 0 && _iter <= 30) || (_iter >= 300 && _iter <= 310))
                    // if(_iter >= 0 && _iter <5)
                    // {
                    //     print("Run new Iteration: ", _iter);
                    //     print_state(SEG_NUM-1);
                    // }

                    if (_iter >= maximum_step||(r_p_<SEG_NUM*pow(0.1,2) && r_d_<SEG_NUM*pow(0.1,2))) {
                        
                        auto end = std::chrono::high_resolution_clock::now();
                        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
                        std::cout << "optim took " << duration.count() << " milliseconds." << std::endl;

                        spdlog::info("Converged at iteration: {}", _iter);
                        spdlog::info("primal residual: {}", r_p_);
                        spdlog::info("dual residual: {}", r_d_);
                        spdlog::info("The cost value is: {}", cost_per_iter.back());

                        break;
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

                // debug for time allocation
                // delta_T_i = debug_time;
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

            // void run(const int total_iter = 20000, const int step = 100, const int endStep = 10, const double FastStep = 0.1,bool debug_lbfgs = 1,bool debug_test = 1);

            // void run_gen(const int total_iter = 20000, const int step = 100, const int endStep = 10, const double FastStep = 0.1);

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

            //不等式系数A框架的构建,行数为n*NUM_K+NUM_K_LAST+NUM_K_NEXT，列数为18
            //! 第i个polyhedron 第i-1个polyhedron 第i+1个polyhedron
            void INEQUALITY_A(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j);

            void INEQUALITY_A_D(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j);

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
                if (j==0 && NUM_K_LAST>0) {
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

    /* ************* */
    /* update step */
    /* *********** */

            void update_x(const int i,double* x,double* u,double* z,const int& n,const int& cnt);
        
            void update_x(const int i,double* x_ptr,double* u_ptr,double* z_ptr);
            // update V_dy
            void update_V_dy(const int i,double* x,std::vector<VectorXd>& V_dy){
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);

                tbb::parallel_for(0,(int)A_vec[i].size(),[&](int j){
                    auto V_dy_temp = (A_vec[i][j]*x_i+w_dy[i][j]);
                    V_dy[j] = V_dy_temp / std::max(1.0,((V_dy_temp).norm()/v_max));
                });
            }
            /*#region update_x*/
            // update s
            // s^k+1=max(0,-A[i]*ci-b[i]-v[i])
            void update_s(const int i,double* x,VectorXd& s);

            // update z
            void update_z(const int i,double* x,double* z, bool debug_test);

            void update_z(const int i,double* x_ptr,double* z_ptr,double* z_old_ptr);
            void update_z_bound(double* x_ptr,double* z_ptr,double* z_old_ptr);

            void update_u_begin(double* x,double* u,double* z,const double& deltaT_i);

            void update_u_end(double* x,double* u,double* z,int n);

            void update_u(const int i,double* x,double* u,double* z);

            void update_u(const int i,double* x,double* u,double* z,bool);

            // update v
            // v^k+1 = v^k + A*x^k+1+s^k+1+b
            void update_v(const int i,double* x,VectorXd& v)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);

                // update the inequality dual variable
                v += A[i]*x_i+s[i]+b[i];
                Print_t("v over");
            }

            // update w for lbfgs
            // w^k+1 = w^k + rho*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^2
            void update_w_lbfgs(double* x,std::vector<double>& w,const int& i)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                
                // update the inequality dual variable
                tbb::parallel_for(tbb::blocked_range<size_t>(0, A_vec[i].size()), 
                [&] (tbb::blocked_range<size_t> r){
                    for(size_t j = r.begin(); j < r.end(); j++){
                        double max_item = std::max(0.0, (A_vec[i][j] * x_i).squaredNorm() -  v_max_2);
                        w[j] += Rho * std::pow(max_item, 2);
                    }
                });
            }

            // update w for close
            // w^k+1 = w^k + rho*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^2
            void update_w_close(const int i,double* x,std::vector<VectorXd>& w)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                
                // update the inequality dual variable
                tbb::parallel_for(tbb::blocked_range<size_t>(0, A_vec[i].size()), 
                [&] (tbb::blocked_range<size_t> r){
                    for(size_t j = r.begin(); j < r.end(); j++){
                        w[j]+=A_vec[i][j]*x_i-V_dy[i][j];
                    }
                });
            }

            void update_r(const int i,double* x,double* z,double* z_old);

            void update_r_old(const int i,double* x_ptr,double* z_ptr,double* z_old_ptr);

            // [0,SEGMENT]
            void update_residual(const int i,double* x,double* z){
                    
                Matrix<double,5,6> PVAJS0(C2PVAJS(0));
                Matrix<double,5,6> PVAJSf(C2PVAJS(delta_T[i]));
                Matrix<double,10,6> PVAJS;
                PVAJS << PVAJS0,
                        PVAJSf;

                Map<Matrix6_3d> x_i(&x[3*6*i]);
                Matrix<double, 10, 3> x_i_pvajs = PVAJS * x_i;
                Map<Matrix5_3d> z_0(&z[3*5*(i)]);
                Map<Matrix5_3d> z_f(&z[3*5*(i+1)]);

                Map<Matrix5_3d> z_0_old(&z_old[3*5*(i)]);
                Map<Matrix5_3d> z_f_old(&z_old[3*5*(i+1)]);

                Matrix<double, 10, 3> z_i , z_i_old;
                z_i <<  z_0,
                        z_f;

                z_i_old <<  z_0_old,
                            z_f_old;
                            

                primal_residual_vec[i] = (x_i_pvajs-z_i).squaredNorm();

                dual_residual_vec[i] = (-Rho * PVAJS.transpose() * (z_i-z_i_old)).squaredNorm();
                                    
                // gap_z_vec(i) = (z_i - z_i_pre).squaredNorm();
                // pos_gap(i) = (x_i_plus_1_pvajs0.row(0)-x_i_pvajsf.row(0)).norm();
                // vec_gap(i)=(x_i_plus_1_pvajs0.row(1)-x_i_pvajsf.row(1)).norm();
            }

            /* ********* */
            /* numercial */
            /* ********* */
            void update_x_lbfgs(double* x,double* u,double* z,const int& i,const int& n,const int& cnt,const double& deltaT_i);
            
            void update_x_lbfgs_gen(double* x,double* u,double* z,const int& i,const int& n,const int& cnt,const double& deltaT_i);

            /* ******** */
            /* deprated */
            /* ******** */
            void update_x_first(double* x,double* u,double* z,const int& cnt,const double& deltaT_i);
            void update_x_last(double* x,double* u,double* z,const int& n,const int& cnt,const double& deltaT_i);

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
                                                const int& iterator);

            static inline double CostFunction_gen(  void *instance,
                                                const Eigen::VectorXd &x,
                                                Eigen::VectorXd &g,
                                                const int& iterator);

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

            // polyTraj2ROSMsg
            void polyTraj2ROSMsg(gcopter::PolyTrajSer &poly_msg);
            // polyTraj2ROSMsg for gcopter
            void polyTraj2ROSMsg(traj_utils::PolyTraj &poly_msg);
            
    public:
            ~ADMMMinCO(){
                    std::cout << "destroy adminco class" << std::endl;
            }
    };
}