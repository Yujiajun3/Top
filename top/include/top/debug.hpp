#pragma once

#define BACKWARD_HAS_DW 1
#include "backward.hpp"

namespace backward {
    inline backward::SignalHandling sh;
};


#ifdef DEBUG_FLAG

#include <csignal>

    extern std::ofstream os;  // global output stream

    // helper: print a single argument
    template <typename T>
    void print_helper_impl(std::ofstream& os, const T& arg) {
        os << arg;  // write to file
    }

    template<typename... T>
    void Print_split(const T&... str) {
        (print_helper_impl(os, str), ...);  // write to file
        os << std::endl;
    }
    #define Print_t(...)
    #define Print_f(...)




    // template <typename T>
    // concept Iterable = requires(T t) {
    //     { std::begin(t) } -> std::input_iterator;
    //     { std::end(t) } -> std::input_iterator;
    // };

    // template<Iterable T>
    // void print_impl(std::ofstream& os, const T& arg, const char seq) {
    //     for (const auto& item : arg) {
    //         print_impl(os, item, seq);
    //     }
    // }

    // template<typename T>
    // constexpr bool is_iterable_v = requires(T t) {
    //     begin(t);
    //     end(t);
    // };

    template <typename T>
    void print_impl(std::ofstream& os, const T& arg,const char seq) {
        os << arg;  
        os << seq;  
    }

    template<typename... T>
    void print(const T&... str) {
        (print_impl(os, str, '\n'), ...);
        os << std::endl;
    }

    template <typename T>
    void print_impl_vec(std::ofstream& os, const T& arg, const char seq) {
        for (const auto& item : arg) {
            print_impl(os, item, seq);  // recurse into nested containers
        }
    }

    template<typename... T>
    void print_vec(const T&... str) {
        (print_impl_vec(os, str, '\n'), ...);
        os << std::endl;
    }

    //
    // template<typename T>
    // void print_impl(std::ostream& os, const std::enable_if_t<is_iterable_v<T>, T>& arg, const char seq) {
    //     for (const auto& item : arg) {
    //         print_impl(os, item, seq);  // recurse into nested containers
    //     }
    // }

    // template<typename T>
    // void print_impl(std::ostream& os, const T& arg, const char seq) {
    //     if constexpr (is_iterable_v<T>(arg)) {
    //         for (const auto& item : arg) {
    //             print_impl(os, item, seq);  // recurse into nested containers
    //         }
    //     } else {
    //         os << arg << seq;  // output non-iterable types directly
    //     }
    // }

    inline void do_nothing(){print("torch the breakpoint");}

    #define breakpoint() do_nothing()

#ifdef ADD_HOOK


    // #define update_x_hook(i,iter,x,z,u,P,q,...) \
    //     print( \
    //         "Segment:", i, \
    //         "Iteration:", iter, \
    //         "x:", x, \
    //         "z:", z, \
    //         "u:", u, \
    //         "P:", P, \
    //         "q:", q, \
    //         "other args:", __VA_ARGS__ \
    //     )
    
    #define update_x_hook() \
    { \
    if(_iter == 0) \
        print("segment:",i,"iteration:",_iter,"CS3",C_S_3[i].rows(),C_S_3[i].cols(), \
                "u[i]", u[i].rows(), u[i].cols(), \
                "z_i", z_i.rows(), z_i.cols(), \
            "A[i]", A[i].rows(), A[i].cols(),"b[i]", b[i].rows(), b[i].cols(), \
                "s[i]", s_i.rows(),s_i.cols(), "v[i]", v_i.rows(),v_i.cols()); \
    }


    // #define update_z_hook(i,iter,C_S1_i,C_S2_i) \
    //     print("segment: ",i,"iter: ",iter,"C_S1_i",C_S1_i,"C_S2_i",C_S2_i)

    #define update_z_hook() \
    { \
        if((i == SEG_NUM - 2) && _iter == 1) \
            print("segment: ",i,"iter: ",_iter,"z_i",z[i],"xi0",C_S1[i] * x[i],"xi-1f",C_S2[i-1] * x[i-1]); \
    }

    #define update_r_hook() \
    { \
        if ((i == SEG_NUM - 2) && _iter == 1) \
            print("segment: ",i,"iter: ",_iter,"rp:",primal_residual_vec[i],"C_S1",C_S1[i+1],"C_S2",C_S2[i],"x_i+1",x[i+1],"x_i",x[i]); \
    }

    #define update_z_old_hook() \
    { \
        if(((i-1) == SEG_NUM - 2) && _iter == 1) \
            print("segment: ",(i-1),"iter: ",_iter,"rp:",primal_residual_vec[i-1],"C_S1",PVAJS0,"C_S2",PVAJSf,"x_i+1",x_i,"x_i",x_i_minus_1); \
    }


#else
    
    #define update_x_hook(i,iter,x,z,u,P,q,...)

    #define update_z_hook(i,iter,C_S1_i,C_S2_i)

#endif

#else
    // in non-debug builds these macros are empty
    #define Print_t(...)
    #define Print_f(...)

    
#endif