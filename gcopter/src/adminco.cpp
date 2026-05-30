#include <gcopter/adminco_close_dy.hpp>
#include <gcopter/geo_utils.hpp>

void adminco::ADMMMinCO::initialize()
            {
                
                traj_pub = nh.advertise<traj_utils::PolyTraj>("ADMINCO/trajectory", 1);

                //std::cout<<"seg num: "<<SEG_NUM<<std::endl;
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
                // A_vec_d.resize(SEG_NUM, std::vector<Matrix3_18d>(Num_of_waypoints,Matrix3_18d::Zero()));
                Vec_2_waypoints.resize(SEG_NUM);
                // A_acc.resize(SEG_NUM);

                // assign the size of u_i,z_i
                u_i.resize(SEG_NUM);
                z_i.resize(SEG_NUM);

                // assign the size of w, w_dy, u_dy
                w.resize(SEG_NUM, std::vector<double>(Num_of_waypoints_dy,0.0));
                w_dy.resize(SEG_NUM, std::vector<VectorXd>(Num_of_waypoints_dy,VectorXd::Zero(3)));
                // s_dy.resize(SEG_NUM, std::vector<double>(Num_of_waypoints,0.0));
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
                    // z_dim (N+1,5,3)
                    if (i == 0) {
                        M_C2PVAJS_0=Matrix<double, 5, 6>(C2PVAJS(0));
                        // M_C2PVAJS_T=Matrix<double, 5, 6>(C2PVAJS(delta_T[i]));
                        Map<Matrix5_3d> z_map_0(z.data());
                        // Map<Matrix5_3d> z_map_T(z.data()+(i+1)*5*3);
                        z_map_0=M_C2PVAJS_0*x_map;
                        // z_map_T=M_C2PVAJS_T*x_map;
                        // std::cout<<"z_map_0_temp:"<<Matrix5_3d(z_map_0)<<std::endl;
                    }
                    M_C2PVAJS_T=Matrix<double, 5, 6>(C2PVAJS(delta_T[i]));
                    Map<Matrix5_3d> z_map_T(z.data()+(i+1)*5*3);
                    z_map_T=M_C2PVAJS_T*x_map;

                    

                    //std::cout<<"initialize A and b begin"<<std::endl;
                    // initialize A[i] and b[i] using the hPolys[i]'s left cols three and right one col respectively.
                    // 对Num_of_waypoints个点分别使用INEQUALITY_A，并且按行存储在A[i]中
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
                    
                    //! 第i段的不等式矩阵A的行数为 上一个polyhedron的行数+下一个polyhedron的行数+当前polyhedron*采样点个数
                    A[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,18);
                    b[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                    v[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);
                    s[i].resize(NUM_K*Num_of_waypoints+NUM_K_LAST+NUM_K_NEXT,1);

                    v[i].setZero();
                    s[i].setZero();
                    
                    for (int j=0;j<Num_of_waypoints;j++){
                        
                        //! 采样方式
                        double _T=j*delta_T[i]/(Num_of_waypoints-1);
                        if (i == 0) {
                            INEQUALITY_A_0(A[0], hPolys[0],hPolys[1], _T, NUM_K,NUM_K_NEXT,j);
                            INEQUALITY_B_0(b[0], hPolys[0],hPolys[1], NUM_K,NUM_K_NEXT,j);
                            // std::cout<<"A[0]:"<<A[0]<<std::endl;
                        }
                        else if (i == SEG_NUM-1) {
                            INEQUALITY_A_N(A[SEG_NUM-1], hPolys[SEG_NUM-1],hPolys[SEG_NUM-2], _T, NUM_K,NUM_K_LAST,j);
                            INEQUALITY_B_N(b[SEG_NUM-1], hPolys[SEG_NUM-1],hPolys[SEG_NUM-2], NUM_K,NUM_K_LAST,j);
                        }
                        else {
                            //! 填充矩阵A
                            INEQUALITY_A(A[i], hPolys[i],hPolys[i-1],hPolys[i+1], _T, NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                            //std::cout<<"initialize A over"<<std::endl;
                            INEQUALITY_B(b[i], hPolys[i],hPolys[i-1],hPolys[i+1],NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                        }
                        // INEQUALITY_A(A[i], hPolys[i],hPolys[i-1],hPolys[i+1], _T, NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                        //std::cout<<"initialize A over"<<std::endl;
                        // INEQUALITY_B(b[i], hPolys[i],hPolys[i-1],hPolys[i+1],NUM_K,NUM_K_LAST,NUM_K_NEXT,j);
                    }
                    
                }
            }

void adminco::ADMMMinCO::run( bool debug_test,const int total_iter, const int step, const int endStep, const double FastStep, bool debug_lbfgs){
                //DEBUG
                int iters = 0;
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

                    Print_t("Executing step: ",cnt);
                    // // update the first x
                    // update_x_first(x.data(),u.data(),z.data(),cnt,delta_T[0]);

                    // update x
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            if (debug_lbfgs)
                                update_x(i,x.data(),u.data(),z.data(),SEG_NUM,cnt);
                            else
                                update_x_lbfgs(x.data(),u.data(),z.data(),i,SEG_NUM,cnt,delta_T[i]);
                        }
                    });

                    // // update the last x
                    // update_x_last(x.data(),u.data(),z.data(),SEG_NUM,cnt,delta_T[SEG_NUM-1]);
        #ifdef LBFGS 
                    
        #else
                    // update V_dy
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_V_dy(i,x.data(),V_dy[i]);
                        }
                    });
        #endif

        #ifdef USE_FAST_ADMM
                    // memcpy(x_hat.data(), x.data(), x.size() * sizeof(double));
                    Eigen::Map<Eigen::VectorXd> z_k(z.data(), z.size());
        #endif

                    Print_t("update x over");

                    Map<Vector6d> x1_0(&(x.data()[0]));
                    Print_t("x[0]:",x1_0.transpose());

                    Map<Vector6d> x1_1(&(x.data()[18]));
                    Print_t("x[1]:",x1_1.transpose());

                    // storage old z
                    if (!debug_test)
                        {memcpy(z_old.data(), z.data(), z.size() * sizeof(double));}

                    // update z
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM+1), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_z(i,x.data(),z.data(),debug_test);
                        }
                    });
                    if (!debug_test){
                    // update residual
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_residual(i,x.data(),z.data());
                        }
                    });
                    }
                    // double total_primal_residual_sum = primal_residual_sum.combine(std::plus<double>());
                    // double total_dual_residual_sum = dual_residual_sum.combine(std::plus<double>());
                    // primal_residual.push_back(total_primal_residual_sum);

                    // if (primal_residual.size()>=step) {
                    //     primal_residual.erase(primal_residual.begin());
                    //     dual_residual.erase(dual_residual.begin());
                    //     primal_cnt.erase(primal_cnt.begin());
                    //     rho_vec.erase(rho_vec.begin());
                    //     gap_z.erase(gap_z.begin());
                    // }
                    // auto primal_residual_max = primal_residual_vec.maxCoeff();
                    // auto dual_residual_max = dual_residual_vec.maxCoeff();
                    // primal_residual.push_back(primal_residual_vec.sum());
                    // dual_residual.push_back(dual_residual_vec.sum());
                    // primal_cnt.push_back(cnt);
                    // gap_z.push_back(gap_z_vec.sum());

                    // dual_residual.push_back(total_dual_residual_sum);

                    double rp = std::accumulate(primal_residual_vec.begin(), primal_residual_vec.end(), 0.0);
                    double rd = std::accumulate(dual_residual_vec.begin(), dual_residual_vec.end(), 0.0);
                    if (debug_test){
                        primal_residual.push_back(rp);
                        dual_residual.push_back(rd);}
                    // else {
                    //     primal_residual_test.push_back(primal_residual_vec_test.sum());
                    //     dual_residual_test.push_back(dual_residual_vec_test.sum());
                    // }
                    // print to log file
                    Print_split("*************************",cnt,"*************************");
                    for (size_t i = 0; i < primal_residual_vec.size(); ++i) {
                        if (debug_test)
                        {
                            Print_split("primal_residual_vec[",i,"]:",primal_residual_vec[i]);
                            Print_split("dual_residual_vec[",i,"]:",dual_residual_vec[i]);
                        }
                        else{
                            Print_split("primal_residual_test[",i,"]:",primal_residual_vec_test[i]);
                            Print_split("dual_residual_test[",i,"]:",dual_residual_vec_test[i]);
                        }
                    }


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
                            update_s(i,x.data(), s[i]);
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
                            update_u(i,x.data(),u.data(),z.data());
                        // test 1d update_u
                            //update_u_1d(x_1d.data(),u_1d.data(),z_1d.data(),i,SEG_NUM);
                        }
                    });
                    // // update the first u
                    // update_u_begin(x.data(),u.data(),z.data(),delta_T[0]);
                    // // update the end u
                    // update_u_end(x.data(),u.data(),z.data(),SEG_NUM);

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
                            update_v(i,x.data(),v[i]);
                        }
                    });
#ifdef LBFGS  
                    // update w
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_w_lbfgs(x.data(),w[i],i);
                        }
                    });
#else
                    // update w_dy
                    tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
                    [&] (tbb::blocked_range<size_t> r){

                        for(size_t i = r.begin(); i < r.end();i++){
                            update_w_close(i,x.data(),w_dy[i]);
                        }
                    });
#endif
                    // calculate the cost function
                    m_cost_value_pair.push_back(std::make_pair(std::accumulate(m_cost_value.begin(), m_cost_value.end(), 0.0), cnt));
        // #ifndef USE_FAST_ADMM
                    // Boyd ADMM Rhos update
                    if (debug_test){
                        if (primal_residual.back() > 10 * dual_residual.back()) {
                            Rho *= 1.1;
                        } else if (dual_residual.back() > 10 * primal_residual.back()) {
                            Rho /= 1.1;
                        }
                    }
                    else {
                        if (primal_residual_test.back() > 10 * dual_residual_test.back()) {
                            Rho *= 1.1;
                        } else if (dual_residual_test.back() > 10 * primal_residual_test.back()) {
                            Rho /= 1.1;
                        }
                    }

                    Rho=std::min(Rho,1e20);
                    Rho=std::max(Rho,1e-20); 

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
                    
                    // if (cnt % step == 0) {
                    // // //     // Print_t("The ",cnt,"th iteration");
                    //     spdlog::info("The {}th iteration",cnt);
                    // // //     // std::ostringstream oss;
                    // // //     // oss << "[";
                    // // //     // for (size_t i = 0; i < delta_T.size(); ++i) {
                    // // //     //     oss << delta_T[i];
                    // // //     //     if (i != delta_T.size() - 1) {
                    // // //     //         oss << ", ";
                    // // //     //     }
                    // // //     // }
                    // // //     // oss << "]";
                    // // //     // spdlog::info("The time allocation is:{} ",oss.str());
                    // // //     for (size_t i = 0; i < Vec_2_waypoints.size(); ++i) {
                    // // //         if (!Vec_2_waypoints[i].empty()) {
                    // // //             std::cout << "Non-zero vector at index: " << i << std::endl;
                    // // //             for (const auto& val : Vec_2_waypoints[i]) {
                    // // //                 std::cout << val << " ";
                    // // //             }
                    // // //             std::cout << std::endl;
                    // // //             // 把对应的飞行走廊hPoly打印出来
                    // // //             std::cout << "hPoly: " << hPolys[i] << std::endl;
                    // // //         }
                    // // //     }
                    // // //     spdlog::info("Primal_residual:{}",primal_residual.back());
                    //     // visualize();
                    // //     visualizer3d.visualize(x, route, delta_T);
                    // //     ///ros::Duration(1).sleep();
                    // }

                    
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
                    // std::cout << "The " << cnt << "th iteration" << std::endl;
                    // std::cout << "Primal_residual:" << primal_residual.back() << std::endl;
                    iters = cnt;
                    if (debug_test){
                    if (cnt >= endStep||
                            (primal_residual.back()<(SEG_NUM)*pow(0.1,2) 
                            && dual_residual.back()<(SEG_NUM)*pow(0.1,2)
                            )
                        //    ( primal_residual_max < 1e-2 )   
                        ) {
                    // if (cnt >= endStep) {

                        auto end = std::chrono::high_resolution_clock::now();
                        std::chrono::duration<double> elapsed = end - start;
                        std::cout << "Optimization took " << elapsed.count() << " sec onds." << std::endl;
                        // if (!debug_lbfgs)
                        //     std::cout << "Using LBFGS" << std::endl;
                        // else
                        //     std::cout << "Not using LBFGS" << std::endl;
                        spdlog::info("The {}th iteration",cnt);
                        spdlog::info("Primal_residual:{}",primal_residual.back());
                        spdlog::info("Dual_residual:{}",dual_residual.back());
                        spdlog::info("The cost value is:{}",m_cost_value_pair.back().first);
                        // print primal_residual_vec
                        // for (size_t i = 0; i < primal_residual_vec.size(); ++i) {
                        //     std::cout << "primal_residual_vec[" << i << "]: " << primal_residual_vec[i] << std::endl;
                        //     std::cout <<"pos gap["<<i<<"]:"<<pos_gap[i]<<std::endl;
                        //     std::cout <<"vec gap["<<i<<"]:"<<vec_gap[i]<<std::endl;
                        // }

                        // // print time allocation
                        // for (size_t i = 0; i < delta_T.size(); ++i) {
                        //     std::cout << "delta_T[" << i << "]: " << delta_T[i] << std::endl;
                        // }
                        // std::cout<<"dual_residual_max:"<<dual_residual_max<<std::endl;
                        // visualize();
                        break;
                        std::cout<<"break 1 over"<<std::endl;
                        break;
                        
                    }
                    }
                    else {
                    if (cnt >= endStep||
                            (primal_residual_test.back()<(SEG_NUM)*pow(0.1,2) 
                            && dual_residual_test.back()<(SEG_NUM)*pow(0.1,2)
                            )
                        //    ( primal_residual_max < 1e-2 )   
                        ) {
                    // if (cnt >= endStep) {

                        auto end = std::chrono::high_resolution_clock::now();
                        std::chrono::duration<double> elapsed = end - start;
                        std::cout << "Optimization took " << elapsed.count() << " sec onds." << std::endl;
                        // if (!debug_lbfgs)
                        //     std::cout << "Using LBFGS" << std::endl;
                        // else
                        //     std::cout << "Not using LBFGS" << std::endl;
                        spdlog::info("The {}th iteration",cnt);
                        spdlog::info("Primal_residual:{}",primal_residual_test.back());
                        spdlog::info("Dual_residual:{}",dual_residual_test.back());
                        spdlog::info("The cost value is:{}",m_cost_value_pair.back().first);
                        // print primal_residual_vec
                        // for (size_t i = 0; i < primal_residual_vec.size(); ++i) {
                        //     std::cout << "primal_residual_vec[" << i << "]: " << primal_residual_vec[i] << std::endl;
                        //     std::cout <<"pos gap["<<i<<"]:"<<pos_gap[i]<<std::endl;
                        //     std::cout <<"vec gap["<<i<<"]:"<<vec_gap[i]<<std::endl;
                        // }

                        // // print time allocation
                        // for (size_t i = 0; i < delta_T.size(); ++i) {
                        //     std::cout << "delta_T[" << i << "]: " << delta_T[i] << std::endl;
                        // }
                        // std::cout<<"dual_residual_max:"<<dual_residual_max<<std::endl;
                        // visualize();
                        break;
                        std::cout<<"break 1 over"<<std::endl;
                        break;
                        
                    }
                    }
                }

                std::cout << "adminco run over"<<std::endl;

                // pub the result
                // traj_utils::PolyTraj polyTraj;
                // polyTraj2ROSMsg(polyTraj);
                // spdlog::info("ROSMSG the trajectory iter:{}",iters);

                // ros::Rate r(10);
                // for (int i =0 ; i<=30 ; i++) {
                //     traj_pub.publish(polyTraj);
                //     r.sleep();
                //     ros::spinOnce();
                // }
                
                // visualize the result in rviz
                // spdlog::info("Begin visualize traj");
                // ros::Rate lr(10);
                // while (ros::ok()) {
                //     visualizer3d.visualize(x, route, delta_T);
                //     ros::spinOnce();
                //     lr.sleep();
                // }
                
}

            //不等式系数A框架的构建,行数为n*NUM_K+NUM_K_LAST+NUM_K_NEXT，列数为18
            //! 第i个polyhedron 第i-1个polyhedron 第i+1个polyhedron
            // j = 0: 施加一段的首端点的约束
            // j = N-1: 施加一段的段尾的约束
void adminco::ADMMMinCO::INEQUALITY_A(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j){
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

void adminco::ADMMMinCO::INEQUALITY_A_D(Matrixnk_18d& A,const MatrixX4d& hpoly,const MatrixX4d& hpoly_LAST,const MatrixX4d& hpoly_NEXT,double _T,int NUM_K,int NUM_K_LAST,int NUM_K_NEXT,int j){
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

void adminco::ADMMMinCO::update_x_lbfgs(double* x,double* u,double* z,const int& i,const int& n,const int& cnt,const double& deltaT_i){
            
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                VectorXd x_i_plus = x_i;
                // get the current slack variable value
                VectorXd s_i = s[i];
                // get the current inequality dual variable value
                VectorXd v_i = v[i];

                // get the right dual variable value
                Map<Vector5d> u_i_x(&u[3*10*i]);
                Map<Vector5d> u_i_y(&u[3*10*i+5]);
                Map<Vector5d> u_i_z(&u[3*10*i+10]);

                Map<Vector5d> u_i_x_plus_1(&u[3*10*i+15]);
                Map<Vector5d> u_i_y_plus_1(&u[3*10*i+20]);
                Map<Vector5d> u_i_z_plus_1(&u[3*10*i+25]);
                //merge the u_i
                Vector30d u_i_temp;
                u_i[i]<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                u_i_temp<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                Print_t("u_i_temp:",u_i_temp.transpose());

                // get the right global variable value
                Map<Vector5d> z_i_x(&z[3*5*i]);
                Map<Vector5d> z_i_y(&z[3*5*i+5]);
                Map<Vector5d> z_i_z(&z[3*5*i+10]);

                Map<Vector5d> z_i_x_plus_1(&z[3*5*i+15]);
                Map<Vector5d> z_i_y_plus_1(&z[3*5*i+20]);
                Map<Vector5d> z_i_z_plus_1(&z[3*5*i+25]);
                //merge the z_i
                Vector30d z_i_temp;
                z_i[i]<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                z_i_temp<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                Print_t("z_i_temp:",z_i_temp.transpose());
                
                /* Set the minimization parameters */
                lbfgs::lbfgs_parameter_t params;
                params.g_epsilon = 1.0e-5;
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

                if(i==1){
                    Print_f("Q: ",Q,"\n");
                    
                }
            
                x_i = x_i_plus;

                m_cost_value[i]=CostFunction(x_i_plus,i);
            }    

void adminco::ADMMMinCO::update_x_lbfgs_gen(double* x,double* u,double* z,const int& i,const int& n,const int& cnt,const double& deltaT_i){
            
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                VectorXd x_i_plus = x_i;
                // get the current slack variable value
                VectorXd s_i = s[i];
                // get the current inequality dual variable value
                VectorXd v_i = v[i];

                // get the right dual variable value
                Map<Vector5d> u_i_x(&u[3*10*i]);
                Map<Vector5d> u_i_y(&u[3*10*i+5]);
                Map<Vector5d> u_i_z(&u[3*10*i+10]);

                Map<Vector5d> u_i_x_plus_1(&u[3*10*i+15]);
                Map<Vector5d> u_i_y_plus_1(&u[3*10*i+20]);
                Map<Vector5d> u_i_z_plus_1(&u[3*10*i+25]);
                //merge the u_i
                Vector30d u_i_temp;
                u_i[i]<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                u_i_temp<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                Print_t("u_i_temp:",u_i_temp.transpose());

                // get the right global variable value
                Map<Vector5d> z_i_x(&z[3*5*i]);
                Map<Vector5d> z_i_y(&z[3*5*i+5]);
                Map<Vector5d> z_i_z(&z[3*5*i+10]);

                Map<Vector5d> z_i_x_plus_1(&z[3*5*i+15]);
                Map<Vector5d> z_i_y_plus_1(&z[3*5*i+20]);
                Map<Vector5d> z_i_z_plus_1(&z[3*5*i+25]);
                //merge the z_i
                Vector30d z_i_temp;
                z_i[i]<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                z_i_temp<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                Print_t("z_i_temp:",z_i_temp.transpose());
                
                /* Set the minimization parameters */
                lbfgs::lbfgs_parameter_t params;
                params.g_epsilon = 1.0e-5;
                params.past = 3;
                params.delta = 1.0e-6;

                double finalCost;
                //auto t1=std::chrono::steady_clock::now();
                /* Start minimization */
                lbfgs::lbfgs_optimize(  x_i_plus,
                                        finalCost,
                                        CostFunction_gen,
                                        nullptr,
                                        nullptr,
                                        this,
                                        params,
                                        i
                                        );
                //auto t2=std::chrono::steady_clock::now();

                if(i==1){
                    Print_f("Q: ",Q,"\n");
                    
                }
            
                x_i = x_i_plus;

                m_cost_value[i]=CostFunction(x_i_plus,i);
}

void adminco::ADMMMinCO::update_x(const int i,double* x_ptr,double* u_ptr,double* z_ptr){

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


void adminco::ADMMMinCO::update_x(const int i,double* x,double* u,double* z,const int& n,const int& cnt){
            
                // get the current local variable value
                Map<Vector18d> x_i(&x[3*6*i]);
                // get the current slack variable value
                VectorXd s_i = s[i];
                // get the current inequality dual variable value
                VectorXd v_i = v[i];

                // get the right dual variable value
                Map<Vector5d> u_i_x(&u[3*10*i]);
                Map<Vector5d> u_i_y(&u[3*10*i+5]);
                Map<Vector5d> u_i_z(&u[3*10*i+10]);

                Map<Vector5d> u_i_x_plus_1(&u[3*10*i+15]);
                Map<Vector5d> u_i_y_plus_1(&u[3*10*i+20]);
                Map<Vector5d> u_i_z_plus_1(&u[3*10*i+25]);
                //merge the u_i
                Vector30d u_i_temp;
                // u_i[i]<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                u_i_temp<<u_i_x,u_i_x_plus_1,u_i_y,u_i_y_plus_1,u_i_z,u_i_z_plus_1;
                Print_t("u_i_temp:",u_i_temp.transpose());

                // get the right global variable value
                Map<Vector5d> z_i_x(&z[3*5*i]);
                Map<Vector5d> z_i_y(&z[3*5*i+5]);
                Map<Vector5d> z_i_z(&z[3*5*i+10]);

                Map<Vector5d> z_i_x_plus_1(&z[3*5*i+15]);
                Map<Vector5d> z_i_y_plus_1(&z[3*5*i+20]);
                Map<Vector5d> z_i_z_plus_1(&z[3*5*i+25]);
                //merge the z_i
                Vector30d z_i_temp;
                // z_i[i]<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                z_i_temp<<z_i_x,z_i_x_plus_1,z_i_y,z_i_y_plus_1,z_i_z,z_i_z_plus_1;
                Print_t("z_i_temp:",z_i_temp.transpose());
                
                if(i==0){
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

                for (int j = 0; j<V_dy[i].size(); j++) {
                    P = P + Rho*A_vec[i][j].transpose()*A_vec[i][j];
                    q = q + Rho*A_vec[i][j].transpose()*(V_dy[i][j]-w_dy[i][j]);
                }
                if(i==1){
                    // Print_f("Q: ",Q,"\n");
                    // Print_f("C_T*C: ",Rho*C_S_3.transpose()*C_S_3,"\n");
                }
                if(i==1)Print_f("P: ",P,"\n");
                if(i==1)Print_f("q: ",q.transpose(),"\n");
                
                // get close form solution of x
                Vector18d x_i_plus = P.inverse()*q;

                if (i==1) {
                    Print_f("final x_i_plus: ",x_i_plus.transpose());
                    // Print_f("final cost: ",finalCost);
                    //Print_f("final x_i_plus_2: ",x_i_plus_2.transpose());
                }
                
                //set the value back to x
                x_i = x_i_plus;

                m_cost_value[i]=CostFunction(x_i_plus,i);

            if(i == 2 && _iter == 0)
                update_x_hook(i,_iter,x_i, z_i_temp, u_i_temp, P, q,m_cost_value[i]);

            }

void adminco::ADMMMinCO::update_z_bound(double* x_ptr,double* z_ptr,double* z_old_ptr){

    MatView6_3d x(x_ptr);
    MatView5_3d z(z_ptr);
    MatView5_3d z_old(z_old_ptr);

    z_old[0] = z[0];
    z_old[SEG_NUM] = z[SEG_NUM];

    z[0].block<3,3>(2,0) = (C_S1[0]*x[0]).block<3,3>(2,0);
    z[SEG_NUM].block<3,3>(2,0) = (C_S2[SEG_NUM-1]*x[SEG_NUM-1]).block<3,3>(2,0);

}

void adminco::ADMMMinCO::update_z(const int i,double* x_ptr,double* z_ptr,double* z_old_ptr){
    
    MatView6_3d x(x_ptr);
    MatView5_3d z(z_ptr);
    MatView5_3d z_old(z_old_ptr);

    z_old[i] = z[i];
    z[i] = 0.5 * (C_S2[i-1] * x[i-1] + C_S1[i] * x[i]);

}

void adminco::ADMMMinCO::update_r(const int i,double* x_ptr,double* z_ptr,double* z_old_ptr){

    // bs: boundary states
    Matrix6_3d x(x_ptr);
    MatView5_3d z(z_ptr);
    MatView5_3d z_old(z_old_ptr);
    Matrix10_3d z_hat_i,z_hat_i_old;
    z_hat_i << z[i], z[i+1];
    z_hat_i_old << z_old[i], z_old[i+1];

    Matrix10_3d bs = C_S[i] * x;

    // add absolutely more residual than we have
    primal_residual_vec[i] = (bs - z_hat_i).squaredNorm();
    dual_residual_vec[i] = (-Rho * (C_S[i].transpose() * (z_hat_i - z_hat_i_old))).squaredNorm();

}

void adminco::ADMMMinCO::update_r_old(const int i,double* x_ptr,double* z_ptr,double* z_old_ptr){
    MatView6_3d x(x_ptr);
    MatView5_3d z(z_ptr);
    MatView5_3d z_old(z_old_ptr);
    primal_residual_vec[i] = 0.5 * ((C_S1[i+1] * x[i+1] - C_S2[i] * x[i]).squaredNorm());

    Matrix<double,5,12> A;
    A << C_S2[i], C_S1[i+1];
    A *= 0.5;
    dual_residual_vec[i] = Rho*Rho * ((A.transpose() * (z[i+1] - z_old[i+1])).squaredNorm());
}

// update z
void adminco::ADMMMinCO::update_z(const int i,double* x,double* z, bool debug_test){

                if(i == 0){
                    Matrix<double,5,6> PVAJS0(C2PVAJS(0));
                    Map<Matrix6_3d> x_i(&x[3*6*i]);
                    Map<Matrix5_3d> z_i_0(&z[3*5*i]);
                    z_i_0.block<3,3>(2,0) = (PVAJS0*x_i).block<3,3>(2,0);
                    return;
                }
                if(i == SEG_NUM){
                    Matrix<double,5,6> PVAJSf(C2PVAJS(delta_T[i-1]));
                    Map<Matrix6_3d> x_i(&x[3*6*(i-1)]);
                    Map<Matrix5_3d> z_i_f(&z[3*5*i]); 
                    z_i_f.block<3,3>(2,0) = (PVAJSf*x_i).block<3,3>(2,0);
                    return;
                }
                
                Map<Matrix5_3d> z_i(&z[3*5*i]);
                Map<Matrix6_3d> x_i_minus_1(&x[3*6*(i-1)]);
                Map<Matrix6_3d> x_i(&x[3*6*i]);
                

                Matrix<double,5,6> PVAJS0(C2PVAJS(0));
                Matrix<double,5,6> PVAJSf(C2PVAJS(delta_T[i-1]));


                Matrix5_3d x_i_minus_1_pvajsf = PVAJSf*x_i_minus_1;
                Matrix5_3d x_i_pvajs0 = PVAJS0*x_i;
                
                Matrix5_3d z_i_pre = z_i;

                z_i = 0.5*(x_i_minus_1_pvajsf+x_i_pvajs0);

                // primal_residual_vec(i) = 0.5*((x_i_plus_1_pvajs0-x_i_pvajsf).col(0).squaredNorm()
                //                                     +(x_i_plus_1_pvajs0-x_i_pvajsf).col(1).squaredNorm()
                //                                     +(x_i_plus_1_pvajs0-x_i_pvajsf).col(2).squaredNorm());

                if (debug_test){
                primal_residual_vec[i-1] = 0.5*((x_i_pvajs0-x_i_minus_1_pvajsf).squaredNorm());

                Eigen::Matrix<double, 12, 5> A_T_ = 
                        0.5 * (Eigen::Matrix<double, 12, 5>() << PVAJSf.transpose(), PVAJS0.transpose()).finished();

                // dual_residual_vec(i) = Rho*Rho * ((A_T_ * (z_i - z_i_pre).col(0)).squaredNorm()
                //                           + (A_T_ * (z_i - z_i_pre).col(1)).squaredNorm()
                //                           + (A_T_ * (z_i - z_i_pre).col(2)).squaredNorm());
                dual_residual_vec[i-1] = Rho*Rho * ((A_T_ * (z_i - z_i_pre)).squaredNorm());

                // gap_z_vec(i) = (z_i - z_i_pre).col(0).squaredNorm()
                //                     + (z_i - z_i_pre).col(1).squaredNorm()
                //                     + (z_i - z_i_pre).col(2).squaredNorm();
                gap_z_vec[i-1] = (z_i - z_i_pre).squaredNorm();


                pos_gap[i-1] = (x_i_pvajs0.row(0)-x_i_minus_1_pvajsf.row(0)).norm();
                vec_gap[i-1]=(x_i_pvajs0.row(1)-x_i_minus_1_pvajsf.row(1)).norm();
                
                }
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

void adminco::ADMMMinCO::update_u(const int i,double* x_ptr,double* u_ptr,double* z_ptr){

    MatView6_3d x(x_ptr);
    MatView10_3d u(u_ptr);
    MatView5_3d z(z_ptr);

    Matrix10_3d z_hat_i;
    z_hat_i << z[i], z[i+1];

    u[i] += C_S[i] * x[i] - z_hat_i;

}

void adminco::ADMMMinCO::update_u(const int i,double* x,double* u,double* z,bool debug_test){

                // if(i==0 || i==n-1)return ;
                // get the current local variable value
                Map<Matrix6_3d> x_i(&x[3*6*i]);

                // get the right dual variable value
                Map<Vector5d> u_i_x(&u[3*10*i]);
                Map<Vector5d> u_i_y(&u[3*10*i+5]);
                Map<Vector5d> u_i_z(&u[3*10*i+10]);

                Map<Vector5d> u_i_x_plus_1(&u[3*10*i+15]);
                Map<Vector5d> u_i_y_plus_1(&u[3*10*i+20]);
                Map<Vector5d> u_i_z_plus_1(&u[3*10*i+25]);
                //merge the u_i
                Matrix10_3d u_i;
                u_i<<u_i_x,u_i_y,u_i_z,u_i_x_plus_1,u_i_y_plus_1,u_i_z_plus_1;

                // get the right global variable value
                Map<Vector5d> z_i_x(&z[3*5*i]);
                Map<Vector5d> z_i_y(&z[3*5*i+5]);
                Map<Vector5d> z_i_z(&z[3*5*i+10]);

                Map<Vector5d> z_i_x_plus_1(&z[3*5*i+15]);
                Map<Vector5d> z_i_y_plus_1(&z[3*5*i+20]);
                Map<Vector5d> z_i_z_plus_1(&z[3*5*i+25]);
                // merge the z_i
                Matrix10_3d z_i;

                //! this is important construction method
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
            
    /*#region update_x*/
    // update s
    // s^k+1=max(0,-A[i]*ci-b[i]-v[i])
    void adminco::ADMMMinCO::update_s(const int i,double* x,VectorXd& s)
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

double adminco::ADMMMinCO::CostFunction(  void *instance,
                                                const Eigen::VectorXd &x,
                                                Eigen::VectorXd &g,
                                                const int& iterator)
            {
                double fx = 0.0;

                auto& obj = *static_cast<ADMMMinCO*>(instance);

                int num_waypoints = obj.A_vec[iterator].size();

                // compute the cost function
                // J = x_i^T*Q*x_i + (rpo/2)*||C_S*x_i-z_i+u_i||^2+(rho/2)*||A_i*x_i+b_i+s_i+v_i||^2
                fx += x.transpose()*obj.Q[iterator]*x+obj.Rho/2*(obj.C_S_3[iterator]*x-obj.z_i[iterator]+obj.u_i[iterator]).squaredNorm()+obj.Rho/2*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]).squaredNorm();

                // // J += (rho/2)*||(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^2||^2   +   w[i][j]*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^2
                // for (int j = 0; j<obj.Num_of_waypoints_dy; j++) {
                //     double max_item = std::max(0.0,(obj.A_vec[iterator][j]*x).squaredNorm() - obj. v_max_2);
                //     fx += obj.Rho/2*std::pow(max_item, 4);
                //     fx += obj.w[iterator][j]*std::pow(max_item, 2);
                // }

                // J += (rho/2)*||A_vec*x_i-V_dy+w_dy||^2
                for (int j = 0; j<num_waypoints; j++) {
                    fx += obj.Rho/2*(obj.A_vec[iterator][j]*x-obj.V_dy[iterator][j]+obj.w_dy[iterator][j]).squaredNorm();
                }
                // compute the gradient
                g = 2*obj.Q[iterator]*x+obj.Rho*obj.C_S_3[iterator].transpose()*(obj.C_S_3[iterator]*x-obj.z_i[iterator]+obj.u_i[iterator])+obj.Rho*obj.A[iterator].transpose()*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]);
                // // g += (rho/2)*4*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^3*(2*A_vec[iterator][j]^T*A_vec[iterator][j]^*x)   +   2*w[i][j]*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})*2*A_vec[iterator][j]^T*A_vec[iterator][j]^*x
                // for (int j = 0; j<obj.Num_of_waypoints_dy; j++) {
                //     double max_item = std::max(0.0,(obj.A_vec[iterator][j]*x).squaredNorm() - obj. v_max_2);
                //     g += 4*obj.Rho*std::pow(max_item, 3)*(obj.A_vec[iterator][j].transpose()*obj.A_vec[iterator][j]*x);
                //     g += 4*obj.w[iterator][j]*max_item*(obj.A_vec[iterator][j].transpose()*obj.A_vec[iterator][j]*x);
                // }
                
                for (int j = 0; j<num_waypoints; j++) {
                    g += obj.Rho*(obj.A_vec[iterator][j].transpose()*(obj.A_vec[iterator][j]*x-obj.V_dy[iterator][j]+obj.w_dy[iterator][j]));
                }
                
                return fx;

            }

double adminco::ADMMMinCO::CostFunction_gen(  void *instance,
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
                for (int j = 0; j<obj.Num_of_waypoints_dy; j++) {
                    double max_item = std::max(0.0,(obj.A_vec[iterator][j]*x).squaredNorm() - obj. v_max_2);
                    fx += obj.Rho/2*std::pow(max_item, 4);
                    fx += obj.w[iterator][j]*std::pow(max_item, 2);
                }

                // // J += (rho/2)*||A_vec*x_i-V_dy+w_dy||^2
                // for (int j = 0; j<obj.Num_of_waypoints_dy; j++) {
                //     fx += obj.Rho/2*(obj.A_vec[iterator][j]*x-obj.V_dy[iterator][j]+obj.w_dy[iterator][j]).squaredNorm();
                // }
                // compute the gradient
                g = 2*obj.Q[iterator]*x+obj.Rho*obj.C_S_3[iterator].transpose()*(obj.C_S_3[iterator]*x-obj.z_i[iterator]+obj.u_i[iterator])+obj.Rho*obj.A[iterator].transpose()*(obj.A[iterator]*x+obj.b[iterator]+obj.s[iterator]+obj.v[iterator]);
                // g += (rho/2)*4*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})^3*(2*A_vec[iterator][j]^T*A_vec[iterator][j]^*x)   +   2*w[i][j]*(max{0,||A_vec[iterator][j]*x||^2- v_max_2})*2*A_vec[iterator][j]^T*A_vec[iterator][j]^*x
                for (int j = 0; j<obj.Num_of_waypoints_dy; j++) {
                    double max_item = std::max(0.0,(obj.A_vec[iterator][j]*x).squaredNorm() - obj. v_max_2);
                    g += 4*obj.Rho*std::pow(max_item, 3)*(obj.A_vec[iterator][j].transpose()*obj.A_vec[iterator][j]*x);
                    g += 4*obj.w[iterator][j]*max_item*(obj.A_vec[iterator][j].transpose()*obj.A_vec[iterator][j]*x);
                }
                
                // for (int j = 0; j<obj.Num_of_waypoints_dy; j++) {
                //     g += obj.Rho*(obj.A_vec[iterator][j].transpose()*(obj.A_vec[iterator][j]*x-obj.V_dy[iterator][j]+obj.w_dy[iterator][j]));
                // }
                
                return fx;

            }


// polyTraj2ROSMsg
void adminco::ADMMMinCO::polyTraj2ROSMsg(gcopter::PolyTrajSer &poly_msg)
            {

                poly_msg.header.stamp = ros::Time::now();
                poly_msg.header.frame_id = "world";

                poly_msg.trajectory_id = 1;

                poly_msg.action = gcopter::PolyTrajSer::ACTION_ADD;
                int piece_num = SEG_NUM;

                poly_msg.num_order = 5; // todo, only support order = 5 now.
                poly_msg.num_segment = piece_num;

                poly_msg.start_yaw = 0;
                // // 计算初始的yaw角
                // Eigen::Vector3d start_pos = route[0];
                // Eigen::Vector3d end_pos = route[1];
                // double yaw = atan2(end_pos(1) - start_pos(1), end_pos(0) - start_pos(0));
                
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
void adminco::ADMMMinCO::polyTraj2ROSMsg(traj_utils::PolyTraj &poly_msg)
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
void adminco::ADMMMinCO::update_x_first(double* x,double* u,double* z,const int& cnt,const double& deltaT_i){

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

void adminco::ADMMMinCO::update_x_last(double* x,double* u,double* z,const int& n,const int& cnt,const double& deltaT_i){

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

void adminco::ADMMMinCO::update_u_begin(double* x,double* u,double* z,const double& deltaT_i){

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

void adminco::ADMMMinCO::update_u_end(double* x,double* u,double* z,int n){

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


// void adminco::ADMMMinCO::run_gen(const int total_iter, const int step, const int endStep, const double FastStep){
//                 //DEBUG
//                 int iters = 0;
                
//                 initialize();
//                 // visualizer.pack(x.data(),SEG_NUM,delta_T);
//                 // visualizer.show();
//                 // visualizer.close();

//                 auto start = std::chrono::high_resolution_clock::now();

// #ifdef USE_FAST_ADMM
//                 // auto x_hat = x;
//                 auto z_hat = z;
//                 auto u_hat = u;

//                 auto prev_u_hat = u;
//                 auto prev_z_hat = z;

//                 spdlog::info("Using Fast ADMM");
// #ifdef WITH_RESTART
//                 std::vector<double> c;
//                 double ita = 0.5;
// #endif

//                 std::vector<double> alpha = {1.0, 1.0};
// #endif

//                 Print_t ( "Initialized over " );
//                 // start ADMM consensus optimization
//                 // TICK(CPU)
//                 for(int cnt=0;cnt<total_iter;cnt++){

//                     Print_t("Executing step: ",cnt);
//                     // // update the first x
//                     // update_x_first(x.data(),u.data(),z.data(),cnt,delta_T[0]);

//                     // update x
//                     tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
//                     [&] (tbb::blocked_range<size_t> r){

//                         for(size_t i = r.begin(); i < r.end();i++){
//                             update_x_lbfgs_gen(x.data(),u.data(),z.data(),i,SEG_NUM,cnt,delta_T[i]);
//                         }
//                     });

//                     // // update the last x
//                     // update_x_last(x.data(),u.data(),z.data(),SEG_NUM,cnt,delta_T[SEG_NUM-1]);
// #ifdef LBFGS 
                    
// #else
//                     // update V_dy
//                     // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
//                     // [&] (tbb::blocked_range<size_t> r){

//                     //     for(size_t i = r.begin(); i < r.end();i++){
//                     //         update_V_dy(x.data(),V_dy[i],i);
//                     //     }
//                     // });
// #endif

// #ifdef USE_FAST_ADMM
//                     // memcpy(x_hat.data(), x.data(), x.size() * sizeof(double));
//                     Eigen::Map<Eigen::VectorXd> z_k(z.data(), z.size());
// #endif

//                     Print_t("update x over");

//                     Map<Vector6d> x1_0(&(x.data()[0]));
//                     Print_t("x[0]:",x1_0.transpose());

//                     Map<Vector6d> x1_1(&(x.data()[18]));
//                     Print_t("x[1]:",x1_1.transpose());

//                     // update z
//                     tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM-1), 
//                     [&] (tbb::blocked_range<size_t> r){

//                         for(size_t i = r.begin(); i < r.end();i++){
//                             update_z(x.data(),z.data(),i,1);
//                         }
//                     });
//                     // double total_primal_residual_sum = primal_residual_sum.combine(std::plus<double>());
//                     // double total_dual_residual_sum = dual_residual_sum.combine(std::plus<double>());
//                     // primal_residual.push_back(total_primal_residual_sum);
//                     if (primal_residual.size()>=step) {
//                         primal_residual.erase(primal_residual.begin());
//                         dual_residual.erase(dual_residual.begin());
//                         primal_cnt.erase(primal_cnt.begin());
//                         rho_vec.erase(rho_vec.begin());
//                         gap_z.erase(gap_z.begin());
//                     }
//                     auto primal_residual_max = primal_residual_vec.maxCoeff();
//                     auto dual_residual_max = dual_residual_vec.maxCoeff();
//                     primal_residual.push_back(primal_residual_vec.sum());
//                     dual_residual.push_back(dual_residual_vec.sum());
//                     primal_cnt.push_back(cnt);
//                     gap_z.push_back(gap_z_vec.sum());

//                     primal_residual_test.push_back(primal_residual_vec_test.sum());
//                     dual_residual_test.push_back(dual_residual_vec_test.sum());
//                     // dual_residual.push_back(total_dual_residual_sum);

// #ifdef USE_FAST_ADMM
//                     memcpy(z_hat.data(), z.data(), z.size() * sizeof(double));
//                     Eigen::Map<Eigen::VectorXd> z_hat_k(z_hat.data(), z_hat.size());
//                     // spdlog::info("Using Fast ADMM2");
// #endif

//                     // spdlog::info("The {}th iteration",cnt);
//                     // std::cout<<"The dual residual is: "<<dual_residual_vec.transpose()<<std::endl;
//                     // maximum z_k+1 - zk
//                     // get the index of the maximum element
//                     // int max_index = std::distance(dual_residual_vec.begin(), std::max_element(dual_residual_vec.begin(), dual_residual_vec.end()));
//                     // visualizer.emit_consensus_variable(Map<Matrix5_3d>(z.data() + 15 * max_index));

//                     // int min_index = std::distance(primal_residual_vec.begin(), std::min_element(primal_residual_vec.begin(), primal_residual_vec.end()));
//                     // visualizer.emit_consensus_variable(Map<Matrix5_3d>(z.data() + 15 * min_index));

//                     // update s
//                     tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
//                     [&] (tbb::blocked_range<size_t> r){

//                         for(size_t i = r.begin(); i < r.end();i++){
//                             update_s(x.data(), s[i], i);
//                         }
//                     });

// #ifdef USE_FAST_ADMM
//                     // auto u_k = Eigen::VectorXd::Map(u.data(), u.size());
//                     Eigen::Map<Eigen::VectorXd> u_k(u.data(), u.size());
// #endif

//                     // update u
//                     tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
//                     [&] (tbb::blocked_range<size_t> r){

//                         for(size_t i = r.begin(); i < r.end();i++){ 
//                             update_u(x.data(),u.data(),z.data(),i,SEG_NUM);
//                         // test 1d update_u
//                             //update_u_1d(x_1d.data(),u_1d.data(),z_1d.data(),i,SEG_NUM);
//                         }
//                     });
//                     // // update the first u
//                     // update_u_begin(x.data(),u.data(),z.data(),delta_T[0]);
//                     // // update the end u
//                     // update_u_end(x.data(),u.data(),z.data(),SEG_NUM);

// #ifdef USE_FAST_ADMM
//                     memcpy(u_hat.data(), u.data(), u.size() * sizeof(double));
//                     // auto u_hat_k = Eigen::VectorXd::Map(u_hat.data(), u_hat.size());
//                     Eigen::Map<Eigen::VectorXd> u_hat_k(u_hat.data(), u_hat.size());

// #ifdef WITH_RESTART
//                     auto c_k = 1.0 / Rho * (u_hat_k - u_k).squaredNorm() +
//                             Rho * (z_hat_k - z_k).squaredNorm();
//                     c.push_back(c_k);
//                     if (c.size() < 2 || c.back() < ita * c[c.size() - 2])
//                     {
// #endif 
//                         alpha.push_back(0.5 * (1 + sqrt(1 + 4 * alpha.back() * alpha.back())));

//                         auto prev_z_hat_k = Eigen::VectorXd::Map(prev_z_hat.data(), prev_z_hat.size());
//                         auto prev_u_hat_k = Eigen::VectorXd::Map(prev_u_hat.data(), prev_u_hat.size());
//                         auto step_fast = (alpha[alpha.size() - 3] / alpha.back());
//                         z_k = z_hat_k + FastStep * step_fast * (z_hat_k - prev_z_hat_k);
//                         // z_k = z_hat_k;
//                         u_k = u_hat_k + FastStep * step_fast * (u_hat_k - prev_u_hat_k);
//                         // u_k = u_hat_k;

//                         // spdlog::info("prev_z_hat_k norm: {}", prev_z_hat_k.norm());
//                         // spdlog::info("prev_u_hat_k norm: {}", prev_u_hat_k.norm());
//                         // spdlog::info("z_hat_k norm: {}", z_hat_k.norm());
//                         // spdlog::info("u_hat_k norm: {}", u_hat_k.norm());
//                         // spdlog::info("step_fast: {}", step_fast);
//                         // spdlog::info("z_residual: {}", (z_hat_k - prev_z_hat_k).norm());
//                         // spdlog::info("u_residual: {}", (u_hat_k - prev_u_hat_k).norm());

//                         prev_z_hat = z_hat;
//                         prev_u_hat = u_hat;
// #ifdef WITH_RESART             
//                     }
//                     else
//                     {
//                         alpha.push_back(1.0);
//                         z = prev_z_hat;
//                         u = prev_u_hat;
//                         c.back() = 1.0 / ita * c[c.size() - 2];
//                     }
// #endif
// #endif

//                     // update v
//                     tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
//                     [&] (tbb::blocked_range<size_t> r){

//                         for(size_t i = r.begin(); i < r.end();i++){
//                             update_v(x.data(),v[i],i);
//                         }
//                     });

//                     // update w
//                     tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
//                     [&] (tbb::blocked_range<size_t> r){

//                         for(size_t i = r.begin(); i < r.end();i++){
//                             update_w_lbfgs(x.data(),w[i],i);
//                         }
//                     });

//                     // // update w_dy
//                     // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
//                     // [&] (tbb::blocked_range<size_t> r){

//                     //     for(size_t i = r.begin(); i < r.end();i++){
//                     //         update_w_close(x.data(),w_dy[i],i);
//                     //     }
//                     // });

//                     // calculate the cost function
//                     m_cost_value_pair.push_back(std::make_pair(std::accumulate(m_cost_value.begin(), m_cost_value.end(), 0.0), cnt));
// // #ifndef USE_FAST_ADMM
//                     // Boyd ADMM Rhos update
//                     if (primal_residual.back() > 10 * dual_residual.back()) {
//                         Rho *= 1.1;
//                     } else if (dual_residual.back() > 10 * primal_residual.back()) {
//                         Rho /= 1.1;
                    
//                     }

//                     Rho=std::min(Rho,1e20);
//                     Rho=std::max(Rho,1e-20); 

//                     rho_vec.push_back(Rho);
// // #endif
//                     //visualizer.emit_num()

//                     // Bilevel optimization
//                     // update the time allocation delta_T
//                     // tbb::parallel_for(tbb::blocked_range<size_t>(0,SEG_NUM), 
//                     // [&] (tbb::blocked_range<size_t> r){

//                     //     for(size_t i = r.begin(); i < r.end();i++){
//                     //         update_delta_T(x.data(),i,delta_T[i]);
//                     //     }
//                     // });
                    
//                     // if (cnt % step == 0) {
//                     // // //     // Print_t("The ",cnt,"th iteration");
//                     //     spdlog::info("The {}th iteration",cnt);
//                     // // //     // std::ostringstream oss;
//                     // // //     // oss << "[";
//                     // // //     // for (size_t i = 0; i < delta_T.size(); ++i) {
//                     // // //     //     oss << delta_T[i];
//                     // // //     //     if (i != delta_T.size() - 1) {
//                     // // //     //         oss << ", ";
//                     // // //     //     }
//                     // // //     // }
//                     // // //     // oss << "]";
//                     // // //     // spdlog::info("The time allocation is:{} ",oss.str());
//                     // // //     for (size_t i = 0; i < Vec_2_waypoints.size(); ++i) {
//                     // // //         if (!Vec_2_waypoints[i].empty()) {
//                     // // //             std::cout << "Non-zero vector at index: " << i << std::endl;
//                     // // //             for (const auto& val : Vec_2_waypoints[i]) {
//                     // // //                 std::cout << val << " ";
//                     // // //             }
//                     // // //             std::cout << std::endl;
//                     // // //             // 把对应的飞行走廊hPoly打印出来
//                     // // //             std::cout << "hPoly: " << hPolys[i] << std::endl;
//                     // // //         }
//                     // // //     }
//                     // // //     spdlog::info("Primal_residual:{}",primal_residual.back());
//                     //     // visualize();
//                     // //     visualizer3d.visualize(x, route, delta_T);
//                     // //     ///ros::Duration(1).sleep();
//                     // }

                    
//                     // double last_residual = primal_residual[primal_residual.size() - 1];
//                     // double second_last_residual = primal_residual[primal_residual.size() - 2];
//                     // if (fabs(last_residual - second_last_residual) < 1e-2) {
//                     //     // visualize();
//                     //     auto end = std::chrono::high_resolution_clock::now();
//                     //     std::chrono::duration<double> elapsed = end - start;
//                     //     std::cout << "Optimization took " << elapsed.count() << " seconds." << std::endl;

//                     //     break;
//                     // }
//                     // visualizer.emit(Visualizer1D::PRIMAL_RESIDUAL, primal_residual.back());
//                     // visualizer.emit(Visualizer1D::DUAL_RESIDUAL, dual_residual.back());
//                     // visualizer.emit(Visualizer1D::RHO, Rho);
//                     // std::cout << "The " << cnt << "th iteration" << std::endl;
//                     // std::cout << "Primal_residual:" << primal_residual.back() << std::endl;
//                     iters = cnt;
//                     if (cnt >= endStep||
//                             (primal_residual.back()<pow((SEG_NUM)*0.01,2) 
//                             && dual_residual.back()<pow((SEG_NUM)*0.01,2)
//                             )
//                         //    ( primal_residual_max < 1e-2 )   
//                         ) {
//                     // if (cnt >= endStep) { 

//                         auto end = std::chrono::high_resolution_clock::now();
//                         std::chrono::duration<double> elapsed = end - start;
//                         std::cout << "Optimization took " << elapsed.count() << " sec onds." << std::endl;
//                         std::cout << " using LBFGS and gen" << std::endl;
//                         spdlog::info("The {}th iteration",cnt);
//                         spdlog::info("Primal_residual:{}",primal_residual.back());
//                         spdlog::info("Dual_residual:{}",dual_residual.back());
//                         spdlog::info("The cost value is:{}",m_cost_value_pair.back().first);
//                         // print primal_residual_vec
//                         // for (size_t i = 0; i < primal_residual_vec.size(); ++i) {
//                         //     std::cout << "primal_residual_vec[" << i << "]: " << primal_residual_vec[i] << std::endl;
//                         //     std::cout <<"pos gap["<<i<<"]:"<<pos_gap[i]<<std::endl;
//                         //     std::cout <<"vec gap["<<i<<"]:"<<vec_gap[i]<<std::endl;
//                         // }

//                         // // print time allocation
//                         // for (size_t i = 0; i < delta_T.size(); ++i) {
//                         //     std::cout << "delta_T[" << i << "]: " << delta_T[i] << std::endl;
//                         // }
//                         std::cout<<"dual_residual_max:"<<dual_residual_max<<std::endl;
//                         // visualize();
//                         break;
//                         std::cout<<"break 1 over"<<std::endl;
//                         break;
                        
//                     }
                    
//                 }

//                 std::cout << "adminco run over"<<std::endl;

//                 // // pub the result
//                 // traj_utils::PolyTraj polyTraj;
//                 // polyTraj2ROSMsg(polyTraj);
//                 // spdlog::info("ROSMSG the trajectory iter:{}",iters);

//                 // ros::Rate r(10);
//                 // for (int i =0 ; i<=30 ; i++) {
//                 //     traj_pub.publish(polyTraj);
//                 //     r.sleep();
//                 //     ros::spinOnce();
//                 // }
                
//                 // // visualize the result in rviz
//                 // spdlog::info("Begin visualize traj");
//                 // ros::Rate lr(10);
//                 // while (ros::ok()) {
//                 //     visualizer3d.visualize(x, route, delta_T);
//                 //     ros::spinOnce();
//                 //     lr.sleep();
//                 // }
                
//             }