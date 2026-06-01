#include <top/geo_utils.hpp>
#include "top/lbfgs.hpp"
#include <top/path_setup.hpp>

bool processCorridor(const PolyhedraH &hPs,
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

double costDistance(void *ptr,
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

void getShortestPath(const Eigen::Vector3d &ini,
                                           const Eigen::Vector3d &fin,
                                           const PolyhedraV &vPolys,
                                           const double &smoothD,
                                            Eigen::Matrix3Xd &path)
{
    const int overlaps = vPolys.size() / 2;
    Eigen::VectorXi vSizes(overlaps);
    for (int i = 0; i < overlaps; i++)
    {

        // vSize: the number of hyperplanes in the polyhedrons
        vSizes(i) = vPolys[2 * i + 1].cols();
    }
    // xi has the size of all hyperplanes in the polyhedra
    Eigen::VectorXd xi(vSizes.sum());
    
    //! j is the number of all HyperPlane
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
                        costDistance,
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
        //! K the numbers of HyperPlane of a polyhedron
        k = vPolys[2 * i + 1].cols();

        //! q the polyhedron's hyperPlane
        Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
        r = q.normalized().head(k - 1);
        path.col(i + 1) = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
                        vPolys[2 * i + 1].col(0);
    }

    return;
}

bool setup(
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
                    vPolytopes, smoothEps, shortPath); // shortPath is the resulting path
    //std::cout<<"shortPath:"<<shortPath.size()<<std::endl;


    return true;
}

