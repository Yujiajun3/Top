#include <Eigen/Eigen>
#include <bits/stdc++.h>
#include <tbb/tbb.h>
#include "gcopter/debug.hpp"
#include "gcopter/visualizer1d.hpp"
#include "gcopter/problem_cpu.h"
#include "gcopter/visualizer3d.hpp"
#include "gcopter/lbfgs.hpp"

using namespace Eigen;

#define DEBUG_FLAG 0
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
#define Initial_V(_T) \
    { \
        {0 ,1 ,2*pow(_T,1),3*pow(_T,2),4*pow(_T,3),5*pow(_T,4)} \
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
            
            double deltaT = 1.0;
            double Rho = 3000;
            int Num_of_waypoints = 11;
            double _tolerance = 1e-10;
            const double v_max = 100;
            std::vector<Eigen::Vector3d> route;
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


            // slack variables storage
            std::vector<VectorXd> s;
            // euqality dual variables storage
            std::vector<VectorXd> v;
            // 避碰不等式约束系数矩阵A
            std::vector<Matrixnk_18d> A;
            // 避碰不等式约束右端项b
            std::vector<VectorXd> b;

            // slack variables storage for Vec,Acc,Jerk
            std::vector<VectorXd> s_V_X;
            std::vector<VectorXd> s_V_Y;
            std::vector<VectorXd> s_V_Z;

            std::vector<VectorXd> s_A_X;
            std::vector<VectorXd> s_A_Y;
            std::vector<VectorXd> s_A_Z;

            std::vector<VectorXd> s_J_X;
            std::vector<VectorXd> s_J_Y;
            std::vector<VectorXd> s_J_Z;

            // Dynamics Feasibility inequality constraints cofficient matrix
            std::vector<Matrix3_18d> A_vec;
            std::vector<Matrixn_6d> A_acc;

            std::vector<Vector30d> u_i;
            std::vector<Vector30d> z_i;
            std::vector<std::vector<double>> w;

            const Matrix<double,5,6> C_S1;
            const Matrix<double,5,6> C_S2;
            Matrix<double,10,6> C_S;
            Matrix<double, 30, 18>C_S_3;

            const Matrix6d Q0;
            Matrix18d Q;


            const Matrix6d PVA2C,C2PVA_test;
            const Matrix<double, 5, 6> M_C2PVAJS;

            Visualizer1D visualizer;
            Visualizer3D visualizer3d;

            std::ofstream os;
            std::ofstream unequality;

        public:
            ADMMMinCO(std::vector<Eigen::Vector3d> route,std::vector<Eigen::MatrixX4d> hPolys):
            route(route),hPolys(hPolys),
            SEG_NUM(route.size()-1),LOCAL_VAR_NUM(SEG_NUM*6),GLOBAL_VAR_NUM((SEG_NUM-1)*5),DUAL_VAR_NUM((SEG_NUM-1)*10),
            P_start(route.front()),P_goal(route.back()),
            x(LOCAL_VAR_NUM*3),z(GLOBAL_VAR_NUM*3),u(DUAL_VAR_NUM*3),
            C_S1(C2PVAJS(0)),C_S2(C2PVAJS(deltaT)),C_S_3(Eigen::Matrix<double, 30, 18>::Zero()),
            Q0(MINIMUM_SNAP(deltaT)),Q(Matrix18d::Zero()),
            PVA2C(Matrix6d(WAYPOINTS_MAPPING(deltaT)).inverse()),
            C2PVA_test(WAYPOINTS_MAPPING(deltaT)),
            M_C2PVAJS(C2PVAJS(deltaT)),visualizer((Matrix6d::Identity())),visualizer3d(nh)
            {};
            
            ADMMMinCO() = delete;

            void initialize()
            {
                
                C_S.block<5,6>(0,0) = C_S1;
                C_S.block<5,6>(5,0) = C_S2;

                //Matrix<double, 30, 18>C_S_3 = Matrix<double, 30, 18>::Zero();
                // 对角分块矩阵
                C_S_3.block<10,6>(0,0) = C_S;
                C_S_3.block<10,6>(10,6) = C_S;
                C_S_3.block<10,6>(20,12) = C_S;

                //对角矩阵Q
                Q.block(0,0,6,6)=Q0;
                Q.block(6,6,6,6)=Q0;
                Q.block(12,12,6,6)=Q0;
                 
                //std::cout<<"seg num: "<<SEG_NUM<<std::endl;
                Print_t("seg num: ",SEG_NUM);
                Print_t("hpolys size: ", hPolys.size());

                // assign the size of A,b,s,v
                A.resize(SEG_NUM);
                b.resize(SEG_NUM);
                s.resize(SEG_NUM);
                v.resize(SEG_NUM);

                // assign the size of s_V_X,s_V_Y,s_V_Z
                s_V_X.resize(SEG_NUM);
                s_V_Y.resize(SEG_NUM);
                s_V_Z.resize(SEG_NUM);

                // assign the size of s_A_X,s_A_Y,s_A_Z
                s_A_X.resize(SEG_NUM);
                s_A_Y.resize(SEG_NUM);
                s_A_Z.resize(SEG_NUM);

                // assign the size of s_J_X,s_J_Y,s_J_Z
                s_J_X.resize(SEG_NUM);
                s_J_Y.resize(SEG_NUM);
                s_J_Z.resize(SEG_NUM);

                // assign the size of A_vec,A_acc
                A_vec.resize(Num_of_waypoints);
                A_acc.resize(SEG_NUM);

                // assign the size of u_i,z_i
                u_i.resize(SEG_NUM);
                z_i.resize(SEG_NUM);

                // assign the size of w
                w.resize(SEG_NUM, std::vector<double>(Num_of_waypoints,0.0));

                // adviod Matrix is ill-conditioned
                adviod_ill_conditioned();
                //initialize A_vec
                for (int i=0; i<Num_of_waypoints; i++) {
                    A_vec[i] = Matrix3_18d::Zero();
                    double _T = i*deltaT/(Num_of_waypoints-1);
                    for (int j=0; j<3; j++) {
                        //对角矩阵,Initial_V初始化
                        A_vec[i].block<1,6>(j,6*j) = Matrix<double, 1,6>(Initial_V(_T));
                    }
                }
                for (int i=0; i<SEG_NUM; i++) {
                    //print all hpolys
                    Print_f("hpolys:",hPolys[i]);
                    //initialize x
                    Map<Matrix6_3d> x_map(x.data()+i*6*3);
                    Matrix6_3d start_goal;
                    start_goal<<route[i](0),route[i](1),route[i](2),
                                0,0,0,
                                0,0,0,
                                route[i+1](0),route[i+1](1),route[i+1](2),
                                0,0,0,
                                0,0,0;
                    x_map=PVA2C*start_goal;

                    Print_f("x_map:",x_map);
                    
                    //initialize z
                    if (i==SEG_NUM-1) {
                        continue;
                    }
                    else {
                        Print_t("x_map:",x_map);
                        Map<Matrix5_3d> z_map(z.data()+i*5*3);
                        z_map=M_C2PVAJS*x_map;
                        Print_f("z_map:",z_map);
                        
                    }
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

            void run(){
                initialize();

                Print_t ( "Initialized over " );
                // start ADMM consensus optimization
                //TICK(CPU)
                for(int cnt=0;cnt<20000;cnt++){

                    Print_t("Executing step: ",cnt);
                    // update the first x
                    update_x_first(x.data(),u.data(),z.data(),cnt);

                    // update x
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++)
                            update_x(x.data(),u.data(),z.data(),i,SEG_NUM,cnt);

                    });

                    // update the last x
                    update_x_last(x.data(),u.data(),z.data(),SEG_NUM,cnt);

                    Print_t("update x over");

                    Map<Vector6d> x1_0(&(x.data()[0]));
                    Print_t("x[0]:",x1_0.transpose());

                    Map<Vector6d> x1_1(&(x.data()[18]));
                    Print_t("x[1]:",x1_1.transpose());

                    // update z
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM-1), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_z(x.data(),z.data(),i);
                        }
                    });

                    // update s
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_s(x.data(), s[i], i);
                        }
                    });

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
                    update_u_begin(x.data(),u.data(),z.data());
                    // update the end u
                    update_u_end(x.data(),u.data(),z.data(),SEG_NUM);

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
                    if (cnt%100==0) {
                        Print_t("The ",cnt,"th iteration");
                        visualize();
                    }

                    if (cnt>1000) {
                        break;
                    
                    }
                    

                }
                // visualize the result in rviz
                visualizer3d.visualize(x, route);

                //TOCK(CPU)

            }

            void visualize(){
                visualizer.pack(x.data(), SEG_NUM);
                visualizer.show();
                visualizer.close();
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

                    A_vec.block<1,6>(j,0) = Matrix<double, 1, 6>(Initial_V(_T));

            }

            // Dynamics Feasibility inequality constraints cofficient matrix A_acc
            void INEQUALITY_A_ACC(Matrixn_6d& A_acc,int _T,int j){

                    A_acc.block<1,6>(j,0) = Matrix<double, 1, 6>(Initial_A(_T));

            }

    private:
            // update x_first_segment
            void update_x_first(double* x,double* u,double* z,int cnt){

                // get quadratic item J 
                static const Matrix6d Q0(MINIMUM_SNAP(deltaT));
                static const Matrix<double,5,6> C_S0(C2PVAJS(deltaT));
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

                    double _T=j*deltaT/(Num_of_waypoints-1);
                    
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
                Print_t("first x[0]:",_c.transpose());
                // set the value back to v[0]
                //v[0] = xy_star.block(27,0,row_num,1);
            }

            // update x_last_segment
             void update_x_last(double* x,double* u,double* z,int n,int cnt){

                // get quadratic item J 
                static const Matrix6d Q0(MINIMUM_SNAP(deltaT));
                static const Matrix<double,5,6> C_S0(C2PVAJS(0));
                static const Matrix<double,3,6> C_T0(C2PVA(deltaT));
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

                    double _T=j*deltaT/(Num_of_waypoints-1);
                    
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
                // set the value back to v[n-1]
                //v[n-1] = xy_star.block(27,0,row_num,1);
                Print_f("x[n-1]:",_c.transpose());
                Print_f("v[n-1]:",v[n-1].transpose());


            }
            void update_x(double* x,double* u,double* z,int i,int n,int cnt){
            
                if(i==0 || i == n-1)return;
                //std::cout<<"initialize A and b begin"<<std::endl;
                // initialize A[i] and b[i] using the hPolys[i]'s left cols three and right one col respectively.
                // 对Num_of_waypoints个点分别使用INEQUALITY_A，并且按行存储在A[i]中

                int NUM_K=hPolys[i].rows();
                int NUM_K_LAST=hPolys[i-1].rows();
                int NUM_K_NEXT=hPolys[i+1].rows();
                A[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,18);
                b[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                v[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);//
                s[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);

                s_V_X[i].resize(Num_of_waypoints,1);
                s_V_Y[i].resize(Num_of_waypoints,1);
                s_V_Z[i].resize(Num_of_waypoints,1);

                s_A_X[i].resize(Num_of_waypoints,1);
                s_A_Y[i].resize(Num_of_waypoints,1);
                s_A_Z[i].resize(Num_of_waypoints,1);

               // A_vec[i].resize(Num_of_waypoints,6);
                A_acc[i].resize(Num_of_waypoints,6);
                // if cnt=0,then v[i]=0,s[i]=0
                if(cnt==0){
                    v[i].setZero();
                    s[i].setZero();
                }

                for (int j=0;j<Num_of_waypoints;j++){

                    double _T=j*deltaT/(Num_of_waypoints-1);
                    INEQUALITY_A(A[i], hPolys[i],hPolys[i-1],hPolys[i+1], _T, NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                    //std::cout<<"initialize A over"<<std::endl;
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
                
                if(i==1){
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

                // print the A[i] and b[i]
                //std::cout<<"A["<<i<<"]:"<<A[i]<<std::endl;
                //std::cout<<"b["<<i<<"]:"<<b[i]<<std::endl;
                // print the size of A[i] and b[i]
                ///*  ****************************************************
                Print_t("A[",i,"]'s size:",A[i].rows(),"*",A[i].cols());
                Print_t("b[",i,"]'s size:",b[i].rows(),"*",b[i].cols());
                // now construct P and q
                Matrix18d P = 2*Q + Rho*C_S_3.transpose()*C_S_3+Rho*A[i].transpose()*A[i];
                Print_t("P initialized");
                Vector18d q = Rho*(C_S_3.transpose()*(z_i_temp-u_i_temp)+A[i].transpose()*(-s_i-b[i]-v_i));
                Print_t("q initialized");
                if(i==1){
                    Print_f("Q: ",Q,"\n");
                    Print_f("C_T*C: ",Rho*C_S_3.transpose()*C_S_3,"\n");
                }
                if(i==1)Print_f("P: ",P,"\n");
                if(i==1)Print_f("q: ",q.transpose(),"\n");
                
                // get close form solution of x
                Vector18d x_i_plus_2 = P.inverse()*q;
                //*/
                if (i==1) {
                    Print_f("final x_i_plus: ",x_i_plus.transpose());
                    Print_f("final cost: ",finalCost);
                    Print_f("final x_i_plus_2: ",x_i_plus_2.transpose());
                }
                // set the value back to x
                x_i = x_i_plus;
            }
            /*#region update_x*/
            // update s
            // s^k+1=max(0,-A[i]*ci-b[i]-v[i])
            void update_s(double* x,VectorXd& s,int i)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                Map<Vector18d> x_i_plus(&x[3*6*(i+1)]);
                // get the row number of s
                size_t row_num = s.rows();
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


            // update z
            void update_z(double* x,double* z,int i){
                    
                static const Matrix<double,5,6> PVAJS0(C2PVAJS(0));
                static const Matrix<double,5,6> PVAJSf(C2PVAJS(deltaT));

                Map<Matrix6_3d> x_i(&x[3*6*i]);
                Map<Matrix6_3d> x_i_plus_1(&x[3*6*(i+1)]);
                Matrix5_3d x_i_pvajsf = PVAJSf*x_i;
                Matrix5_3d x_i_plus_1_pvajs0 = PVAJS0*x_i_plus_1;

                Map<Matrix5_3d> z_i(&z[3*5*i]);
                z_i = 0.5*(x_i_pvajsf+x_i_plus_1_pvajs0);
                // if (i==0) {                  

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

            }

            void update_u_begin(double* x,double* u,double* z){

                static const Matrix<double,5,6> C_S(C2PVAJS(deltaT));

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
                u_i += C_S*x_i - z_i;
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
            void update_v(double* x,VectorXd& v,int i)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);

                // update the inequality dual variable
                v += A[i]*x_i+s[i]+b[i];
                Print_t("v over");
            }

            // update w
            // w^k+1 = w^k + rho*(max{0,||A_vec[j]*x||^2-v_max})^2
            void update_w(double* x,std::vector<double>& w,int i)
            {
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                
                // update the inequality dual variable
                tbb::parallel_for(tbb::blocked_range<size_t>(0, Num_of_waypoints), 
                [&] (tbb::blocked_range<size_t> r){
                    for(size_t j = r.begin(); j < r.end(); j++){
                        double max_item = std::max(0.0, (A_vec[j] * x_i).squaredNorm() - v_max);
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
                                                const int iterator)
            {
                double fx = 0.0;

                auto& obj = *static_cast<ADMMMinCO*>(instance);

                // compute the cost function
                // J = x_i^T*Q*x_i + (rpo/2)*||C_S*x_i-z_i+u_i||^2+(rho/2)*||A_i*x_i+b_i+s_i+v_i||^2
                fx += x.transpose()*obj.Q*x+obj.Rho/2*(obj.C_S_3*x-obj.z_i[iterator]+obj.u_i[iterator]).squaredNorm()+obj.Rho/2*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]).squaredNorm();

                // J += (rho/2)*||(max{0,||A_vec[j]*x||^2-v_max})^2||^2   +   w[i][j]*(max{0,||A_vec[j]*x||^2-v_max})^2
                for (int j = 0; j<obj.Num_of_waypoints; j++) {
                    double max_item = std::max(0.0,(obj.A_vec[j]*x).squaredNorm() - obj.v_max);
                    fx += obj.Rho/2*std::pow(max_item, 4);
                    fx += obj.w[iterator][j]*std::pow(max_item, 2);
                }
                // compute the gradient
                g = 2*obj.Q*x+obj.Rho*obj.C_S_3.transpose()*(obj.C_S_3*x-obj.z_i[iterator]+obj.u_i[iterator])+obj.Rho*obj.A[iterator].transpose()*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]);
                // g += (rho/2)*4*(max{0,||A_vec[j]*x||^2-v_max})^3*(2*A_vec[j]^T*A_vec[j]^*x)   +   2*w[i][j]*(max{0,||A_vec[j]*x||^2-v_max})*2*A_vec[j]^T*A_vec[j]^*x
                for (int j = 0; j<obj.Num_of_waypoints; j++) {
                    double max_item = std::max(0.0,(obj.A_vec[j]*x).squaredNorm() - obj.v_max);
                    g += 4*obj.Rho*std::pow(max_item, 3)*(obj.A_vec[j].transpose()*obj.A_vec[j]*x);
                    g += 4*obj.w[iterator][j]*max_item*(obj.A_vec[j].transpose()*obj.A_vec[j]*x);
                }
                return fx;

            }



    };
}