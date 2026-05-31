#include <Eigen/Eigen>

typedef Eigen::Matrix3Xd PolyhedronV;
typedef Eigen::MatrixX4d PolyhedronH;
typedef std::vector<PolyhedronV> PolyhedraV;
typedef std::vector<PolyhedronH> PolyhedraH;

bool setup(
        const Eigen::Matrix3d &initialPVA,
        const Eigen::Matrix3d &terminalPVA,
        const PolyhedraH &safeCorridor,
        const double &smoothingFactor,
        Eigen::Matrix3Xd &shortPath
                    );

