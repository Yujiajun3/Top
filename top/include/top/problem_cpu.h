#include <tbb/tbb.h>
#include <Eigen/Eigen>


#define TICK(x) auto bench_##x##_start = tbb::tick_count::now();
#define TOCK(os,x) os << #x << ": " << (tbb::tick_count::now() - bench_##x##_start).seconds() << "s" << std::endl;

// a const expression version factorial using recursive function
inline constexpr int factorial(int n){
    return n == 0 ? 1 : n * factorial(n-1);
}

// k devirative <i,l> square intergral
// s.t. i >= k
template <size_t k,size_t i,size_t l>
constexpr auto NDSI = (1.0f * factorial(i) * factorial(l)) / (1.0f * factorial(i-k) * factorial(l-k) * (i+l-2*k + 1));

// k devirative i_th coefficients
// s.t. i >= k
template <size_t k,size_t i>
constexpr auto D_item = (1.0f * factorial(i) / factorial(i-k));

#define VECTOR_MATRIX(_M)  _M


#define MINIMUM_JERK(_T) \
    { \
        {0  ,   0   ,   0   ,   0   ,   0   ,   0}, \
        {0  ,   0   ,   0   ,   0   ,   0   ,   0}, \
        {0  ,   0   ,   0   ,   0   ,   0   ,   0}, \
        {0  ,   0   ,   0   ,   36  ,   72*_T   ,   120*_T*_T}, \
        {0  ,   0   ,   0   ,   72*_T ,192*_T*_T   ,   360*_T*_T*_T}, \
        {0  ,   0   ,   0   ,   120*_T*_T    ,    360*_T*_T*_T   ,    720*_T*_T*_T*_T}}
// derivative of the minimum-snap cost
#define MINIMUM_JERK_DERIVATIVE(_T) \
    { \
        {0  ,   0   ,   0   ,   0   ,   0   ,   0}, \
        {0  ,   0   ,   0   ,   0   ,   0   ,   0}, \
        {0  ,   0   ,   0   ,   0   ,   0   ,   0}, \
        {0  ,   0   ,   0   ,   0   ,   72   ,   240*_T}, \
        {0  ,   0   ,   0   ,   72  ,   384*_T  ,   1080*_T*_T}, \
        {0  ,   0   ,   0   ,   240*_T   ,   1080*_T*_T   ,   2880*_T*_T*_T}}

#define POSITION_CONSTRAINT(_T) { \
    {D_item<0,0>*pow(_T,0)   ,   D_item<0,1>*pow(_T,1)   ,  D_item<0,2>*pow(_T,2)    ,   D_item<0,3>*pow(_T,3)   ,   D_item<0,4>*pow(_T,4)   ,  D_item<0,5>*pow(_T,5)}}


#define FREE_FIXED_SEPARATOR \
    { \
        {0, 1, 0, 0, 0, 0}, \
        {0, 0, 1, 0, 0, 0}, \
        {0, 0, 0, 0, 1, 0}, \
        {0, 0, 0, 0, 0, 1}, \
        {1, 0, 0, 0, 0, 0}, \
        {0, 0, 0, 1, 0, 0} \
    }

#define FREE_FIXED_SEPARATOR_BEGIN \
    { \
        {0, 0, 0, 0, 1, 0}, \
        {0, 0, 0, 0, 0, 1}, \
        {0, 1, 0, 0, 0, 0}, \
        {0, 0, 1, 0, 0, 0}, \
        {1, 0, 0, 0, 0, 0}, \
        {0, 0, 0, 1, 0, 0} \
    }

#define FREE_FIXED_SEPARATOR_END \
    { \
        {0, 1, 0, 0, 0, 0}, \
        {0, 0, 1, 0, 0, 0}, \
        {0, 0, 0, 0, 1, 0}, \
        {0, 0, 0, 0, 0, 1}, \
        {1, 0, 0, 0, 0, 0}, \
        {0, 0, 0, 1, 0, 0} \
    }

#define FREE_PART(_M)  _M.block<4,4>(0,0)
#define FIXED_PART(_M)  _M.block<2,4>(0,4)

#define WAYPOINTS_MAPPING(_T) \
    { \
        {1 ,0 ,0, 0, 0, 0}, \
        {0 ,1 ,0, 0, 0, 0}, \
        {0 ,0 ,2, 0, 0, 0}, \
        {1 ,pow(_T,1),pow(_T,2),pow(_T,3),pow(_T,4),pow(_T,5)}, \
        {0 ,1 ,2*pow(_T,1),3*pow(_T,2),4*pow(_T,3),5*pow(_T,4)}, \
        {0 ,0 ,2, 6*pow(_T,1),12*pow(_T,2),20*pow(_T,3)} \
    }
        

template <size_t cols>
inline void
insert(size_t idx,Eigen::Matrix<double, Eigen::Dynamic, cols> &M, const Eigen::Matrix<double, Eigen::Dynamic, 1> &v)
{
    Eigen::Matrix<double, Eigen::Dynamic, cols> res(M.rows()+1,cols);
    res << M.topRows(idx), v.transpose(), M.bottomRows(M.rows()-idx);
    M = res;
}
