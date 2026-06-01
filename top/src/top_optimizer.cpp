#include <top/top_optimizer.hpp>
#include <top/geo_utils.hpp>

void top::TopOptimizer::initialize()
            {
                
                traj_pub = nh.advertise<top::PolyTraj>("TOP/trajectory", 1);
                conv_pub = nh.advertise<std_msgs::Float64MultiArray>("top/convergence", 1);

                Print_t("seg num: ",SEG_NUM);
                Print_t("hpolys size: ", hPolys.size());

                primal_residual_vec.resize(SEG_NUM);
                dual_residual_vec.resize(SEG_NUM);
                gap_z_vec.resize(SEG_NUM - 1);

                primal_residual_vec_test.resize(SEG_NUM );
                dual_residual_vec_test.resize(SEG_NUM );

                pos_gap.resize(SEG_NUM - 1);
                vec_gap.resize(SEG_NUM - 1);

                // assign the size of A,A_d,b,s,v
                A.resize(SEG_NUM);
                A_d.resize(SEG_NUM);
                b.resize(SEG_NUM);
                s.resize(SEG_NUM);
                v.resize(SEG_NUM);

                // assign the size of A_vec,A_vec_d,A_acc
                A_vec.resize(SEG_NUM, std::vector<Matrix3_18d>(Num_of_waypoints_dy,Matrix3_18d::Zero()));
                Vec_2_waypoints.resize(SEG_NUM);

                // assign the size of u_i,z_i
                u_i.resize(SEG_NUM);
                z_i.resize(SEG_NUM);

                // assign the size of w, w_dy, u_dy
                w.resize(SEG_NUM, std::vector<double>(Num_of_waypoints_dy,0.0));
                w_dy.resize(SEG_NUM, std::vector<VectorXd>(Num_of_waypoints_dy,VectorXd::Zero(3)));
                V_dy.resize(SEG_NUM, std::vector<VectorXd>(Num_of_waypoints_dy,VectorXd::Zero(3)));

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
                    for (int j=0; j<Num_of_waypoints_dy; j++) {
                        double _T = j*delta_T[i]/(Num_of_waypoints_dy-1);
                        for (int k=0; k<3; k++) {
                            // diagonal matrix, initialized with Initial_V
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

                    //initialize z
                    // z_dim (N+1,5,3)
                    if (i == 0) {
                        M_C2PVAJS_0=Matrix<double, 5, 6>(C2PVAJS(0));
                        Map<Matrix5_3d> z_map_0(z.data());
                        z_map_0=M_C2PVAJS_0*x_map;
                    }
                    M_C2PVAJS_T=Matrix<double, 5, 6>(C2PVAJS(delta_T[i]));
                    Map<Matrix5_3d> z_map_T(z.data()+(i+1)*5*3);
                    z_map_T=M_C2PVAJS_T*x_map;

                    

                    // initialize A[i] and b[i] using the hPolys[i]'s left cols three and right one col respectively.
                    // Apply INEQUALITY_A to each of the Num_of_waypoints points and store them row by row in A[i]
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
                    
                    //! The row count of the inequality matrix A for segment i is: rows of previous polyhedron + rows of next polyhedron + current polyhedron * number of sample points
                    A[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,18);
                    b[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                    v[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                    s[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);

                    v[i].setZero();
                    s[i].setZero();
                    
                    for (int j=0;j<Num_of_waypoints;j++){

                        //! sampling scheme
                        double _T=j*delta_T[i]/(Num_of_waypoints-1);
                        if (i == 0) {
                            INEQUALITY_A_0(A[0], hPolys[0],hPolys[1], _T, NUM_K,NUM_K_NEXT,j);
                            INEQUALITY_B_0(b[0], hPolys[0],hPolys[1], NUM_K,NUM_K_NEXT,j);
                        }
                        else if (i == SEG_NUM-1) {
                            INEQUALITY_A_N(A[SEG_NUM-1], hPolys[SEG_NUM-1],hPolys[SEG_NUM-2], _T, NUM_K,NUM_K_LAST,j);
                            INEQUALITY_B_N(b[SEG_NUM-1], hPolys[SEG_NUM-1],hPolys[SEG_NUM-2], NUM_K,NUM_K_LAST,j);
                        }
                        else {
                            //! fill matrix A
                            INEQUALITY_A(A[i], hPolys[i],hPolys[i-1],hPolys[i+1], _T, NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                            INEQUALITY_B(b[i], hPolys[i],hPolys[i-1],hPolys[i+1],NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                        }
                    }
                    
                }
            }

            // Builds the inequality coefficient matrix A; number of rows is n*NUM_K+NUM_K_LAST+NUM_K_NEXT, number of columns is 18
            //! i-th polyhedron, (i-1)-th polyhedron, (i+1)-th polyhedron
            // j = 0: apply the constraint at the start point of the segment
            // j = N-1: apply the constraint at the end of the segment
void top::TopOptimizer::INEQUALITY_A(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j){
                if (j==0 && NUM_K_LAST>0) {
                    for (int m=0; m<NUM_K_LAST; m++) {
                        A.block<1,6>(m,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,0);
                        A.block<1,6>(m,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,1);
                        A.block<1,6>(m,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_LAST(m,2);
                    }
                }
                for(int k=0;k<NUM_K;k++){
                    A.block<1,6>(k+j*NUM_K+NUM_K_LAST,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(k,0);
                    A.block<1,6>(k+j*NUM_K+NUM_K_LAST,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(k,1);
                    A.block<1,6>(k+j*NUM_K+NUM_K_LAST,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly(k,2);
                }
                if (j==Num_of_waypoints-1) {
                    for (int n=0; n<NUM_K_NEXT; n++) {
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,0) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,0);
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,6) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,1);
                        A.block<1,6>(n+Num_of_waypoints*NUM_K+NUM_K_LAST,12) = Matrix<double, 1, 6>(Initial_A(_T))*hpoly_NEXT(n,2);
                    }
                
                }

            }

void top::TopOptimizer::INEQUALITY_A_D(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j){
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

void top::TopOptimizer::update_x(const int i,double* x_ptr,double* u_ptr,double* z_ptr){

    VecView18d x(x_ptr);
    MatView5_3d z(z_ptr);

    VectorXd s_i = s[i];
    VectorXd v_i = v[i];

    VecView30d u(u_ptr);

    Matrix10_3d z_i;
    z_i << z[i], z[i+1];

    Matrix18d P = 2*Q[i] + Rho*C_S_3[i].transpose()*C_S_3[i]+Rho*A[i].transpose()*A[i];
    Vector18d q = Rho*(C_S_3[i].transpose()*(z_i.reshaped(30,1)-u[i]) + A[i].transpose()*(-s_i-b[i]-v_i));

    for (int j = 0; j<V_dy[i].size(); j++) {
        P = P + Rho*A_vec[i][j].transpose()*A_vec[i][j];
        q = q + Rho*A_vec[i][j].transpose()*(V_dy[i][j]-w_dy[i][j]);
    }

    x[i] = P.inverse()*q;

    m_cost_value[i]=CostFunction(x[i],i);

}


void top::TopOptimizer::update_z_bound(double* x_ptr,double* z_ptr,double* z_old_ptr){

    MatView6_3d x(x_ptr);
    MatView5_3d z(z_ptr);
    MatView5_3d z_old(z_old_ptr);

    z_old[0] = z[0];
    z_old[SEG_NUM] = z[SEG_NUM];

    z[0].block<3,3>(2,0) = (C_S1[0]*x[0]).block<3,3>(2,0);
    z[SEG_NUM].block<3,3>(2,0) = (C_S2[SEG_NUM-1]*x[SEG_NUM-1]).block<3,3>(2,0);

}

void top::TopOptimizer::update_z(const int i,double* x_ptr,double* z_ptr,double* z_old_ptr){
    
    MatView6_3d x(x_ptr);
    MatView5_3d z(z_ptr);
    MatView5_3d z_old(z_old_ptr);

    z_old[i] = z[i];
    z[i] = 0.5 * (C_S2[i-1] * x[i-1] + C_S1[i] * x[i]);

}

void top::TopOptimizer::update_r_old(const int i,double* x_ptr,double* z_ptr,double* z_old_ptr){
    MatView6_3d x(x_ptr);
    MatView5_3d z(z_ptr);
    MatView5_3d z_old(z_old_ptr);
    primal_residual_vec[i] = 0.5 * ((C_S1[i+1] * x[i+1] - C_S2[i] * x[i]).squaredNorm());

    Matrix<double,5,12> A;
    A << C_S2[i], C_S1[i+1];
    A *= 0.5;
    dual_residual_vec[i] = Rho*Rho * ((A.transpose() * (z[i+1] - z_old[i+1])).squaredNorm());
}

void top::TopOptimizer::update_u(const int i,double* x_ptr,double* u_ptr,double* z_ptr){

    MatView6_3d x(x_ptr);
    MatView10_3d u(u_ptr);
    MatView5_3d z(z_ptr);

    Matrix10_3d z_hat_i;
    z_hat_i << z[i], z[i+1];

    u[i] += C_S[i] * x[i] - z_hat_i;

}

    void top::TopOptimizer::update_s(const int i,double* x,VectorXd& s)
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

double top::TopOptimizer::CostFunction(  void *instance,
                                                const Eigen::VectorXd &x,
                                                Eigen::VectorXd &g,
                                                const int& iterator)
            {
                double fx = 0.0;

                auto& obj = *static_cast<TopOptimizer*>(instance);

                int num_waypoints = obj.A_vec[iterator].size();

                // compute the cost function
                // J = x_i^T*Q*x_i + (rpo/2)*||C_S*x_i-z_i+u_i||^2+(rho/2)*||A_i*x_i+b_i+s_i+v_i||^2
                fx += x.transpose()*obj.Q[iterator]*x+obj.Rho/2*(obj.C_S_3[iterator]*x-obj.z_i[iterator]+obj.u_i[iterator]).squaredNorm()+obj.Rho/2*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]).squaredNorm();

                // J += (rho/2)*||A_vec*x_i-V_dy+w_dy||^2
                for (int j = 0; j<num_waypoints; j++) {
                    fx += obj.Rho/2*(obj.A_vec[iterator][j]*x-obj.V_dy[iterator][j]+obj.w_dy[iterator][j]).squaredNorm();
                }
                // compute the gradient
                g = 2*obj.Q[iterator]*x+obj.Rho*obj.C_S_3[iterator].transpose()*(obj.C_S_3[iterator]*x-obj.z_i[iterator]+obj.u_i[iterator])+obj.Rho*obj.A[iterator].transpose()*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]);

                for (int j = 0; j<num_waypoints; j++) {
                    g += obj.Rho*(obj.A_vec[iterator][j].transpose()*(obj.A_vec[iterator][j]*x-obj.V_dy[iterator][j]+obj.w_dy[iterator][j]));
                }
                
                return fx;

            }

void top::TopOptimizer::polyTraj2ROSMsg(top::PolyTrajSer &poly_msg)
            {

                poly_msg.header.stamp = ros::Time::now();
                poly_msg.header.frame_id = "world";

                poly_msg.trajectory_id = 1;

                poly_msg.action = top::PolyTrajSer::ACTION_ADD;
                int piece_num = SEG_NUM;

                poly_msg.num_order = 5; // todo, only support order = 5 now.
                poly_msg.num_segment = piece_num;

                poly_msg.start_yaw = 0;

                poly_msg.final_yaw = 0;
                poly_msg.time.resize(piece_num);
                poly_msg.coef_x.resize(6 * piece_num);
                poly_msg.coef_y.resize(6 * piece_num);
                poly_msg.coef_z.resize(6 * piece_num);
                poly_msg.order.resize(piece_num);
                for (int i = 0; i < piece_num; ++i)
                {
                    poly_msg.time[i] = delta_T[i];
                    for (int j = 0; j < 6; j++) {
                        poly_msg.coef_x[6 * i + j] = x[18 * i + j];
                        poly_msg.coef_y[6 * i + j] = x[18 * i + j + 6];
                        poly_msg.coef_z[6 * i + j] = x[18 * i + j + 12];
                    }

                    poly_msg.order[i] = 5;
                }

                poly_msg.mag_coeff = 1;
                poly_msg.debug_info = "";
            }

// polyTraj2ROSMsg for gcopter
void top::TopOptimizer::polyTraj2ROSMsg(top::PolyTraj &poly_msg)
            {

                poly_msg.drone_id = 1;
                poly_msg.traj_id = 1;

                poly_msg.start_time = ros::Time::now();

                int piece_num = SEG_NUM;

                poly_msg.order = 5; // todo, only support order = 5 now.

                poly_msg.duration.resize(piece_num);
                poly_msg.coef_x.resize(6 * piece_num);
                poly_msg.coef_y.resize(6 * piece_num);
                poly_msg.coef_z.resize(6 * piece_num);

                for (int i = 0; i < piece_num; ++i)
                {
                    poly_msg.duration[i] = delta_T[i];
                    for (int j = 0; j < 6; j++) {
                        poly_msg.coef_x[6 * i + j] = x[18 * i + (5-j)];
                        poly_msg.coef_y[6 * i + j] = x[18 * i + (5-j) + 6];
                        poly_msg.coef_z[6 * i + j] = x[18 * i + (5-j) + 12];
                    }
                }
            }



/* ********** */
/*  deprated  */
/* ********** */



// update x_first_segment
void top::TopOptimizer::update_x_first(double* x,double* u,double* z,const int& cnt,const double& deltaT_i){

                // get quadratic item J 
                static const Matrix6d Q0(MINIMUM_JERK(deltaT_i));
                static const Matrix<double,5,6> C_S0(C2PVAJS(deltaT_i));
                static const Matrix<double,3,6> C_T0(C2PVA(0));
                Matrix18d Q = Matrix18d::Zero();
                Matrix<double, 15, 18>C_S = Matrix<double, 15, 18>::Zero();
                Matrix<double, 9, 18>C_T = Matrix<double, 9, 18>::Zero();
                // block-diagonal matrix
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

                //if cnt=0,then v[0]=0,s[0]=0
                if (cnt==0){
                    v[0].setZero();
                    s[0].setZero();
                }

                for (int j=0;j<Num_of_waypoints;j++){

                    double _T=j*deltaT_i/(Num_of_waypoints-1);
                    
                    INEQUALITY_A_0(A[0], hPolys[0],hPolys[1], _T, NUM_K,NUM_K_NEXT,j);
                    INEQUALITY_B_0(b[0], hPolys[0],hPolys[1], NUM_K,NUM_K_NEXT,j);

                }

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
                m.resize(3*(NLOCAL+NBEGIN_END),3*(NLOCAL+NBEGIN_END));
                m.setZero();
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
                // now get the close form solution
                Matrix<double,Dynamic,1> xy_star;
                xy_star.resize(3*(NLOCAL+NBEGIN_END),1);
                xy_star = m.inverse()*_b;
                // set the value back to x
                Print_f("m:",m);
                Print_f("b:",_b);
                Print_f("xy_star:",xy_star.transpose());
                _c = xy_star.block<18,1>(0,0);
                VectorXd x_0 = _c;
                Print_t("first x[0]:",_c.transpose());

                m_cost_value[0] = CostFunction(x_0,0);
            }

void top::TopOptimizer::update_x_last(double* x,double* u,double* z,const int& n,const int& cnt,const double& deltaT_i){

                // get quadratic item J 
                static const Matrix6d Q0(MINIMUM_JERK(deltaT_i));
                static const Matrix<double,5,6> C_S0(C2PVAJS(0));
                static const Matrix<double,3,6> C_T0(C2PVA(deltaT_i));
                Matrix18d Q = Matrix18d::Zero();
                Matrix<double, 15, 18>C_S = Matrix<double, 15, 18>::Zero();
                Matrix<double, 9, 18>C_T = Matrix<double, 9, 18>::Zero();
                // block-diagonal matrix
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
                // now get the close form solution
                Matrix<double,Dynamic,1> xy_star ;
                xy_star.resize(3*(NLOCAL+NBEGIN_END),1);
                xy_star = m.inverse()*_b;

                // set the value back to x
                _c = xy_star.block<18,1>(0,0);
                VectorXd x_n = _c;
                Print_f("x[n-1]:",_c.transpose());

                m_cost_value[n-1] = CostFunction(x_n,n-1);
                
            }

void top::TopOptimizer::update_u_begin(double* x,double* u,double* z,const double& deltaT_i){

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

void top::TopOptimizer::update_u_end(double* x,double* u,double* z,int n){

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