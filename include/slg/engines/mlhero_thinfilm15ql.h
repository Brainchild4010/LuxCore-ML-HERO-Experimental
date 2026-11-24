#pragma once
// 15ql: lossless, unpolarized, three-medium Airy reference for diagnostics only.
// Complex longitudinal wavevectors support an evanescent film (frustrated TIR).
#include <complex>
#include <cmath>

namespace slg { namespace mlhero15ql {
struct Snapshot {
    unsigned valid, fromLight;
    float wavelength, thickness, filmIor, exteriorIor, glassIor, cosFixed;
};
struct Result { bool valid; double rs, rp, r, t; bool substrateEvanescent; };
inline Result Evaluate(double n0, double n1, double n2, double cos0, double d, double lambda) {
    Result out = { false, 0., 0., 0., 0., false };
    if (!(std::isfinite(n0) && std::isfinite(n1) && std::isfinite(n2) &&
          std::isfinite(cos0) && std::isfinite(d) && std::isfinite(lambda)) ||
          n0 <= 0 || n1 <= 0 || n2 <= 0 || cos0 <= 0 || cos0 > 1 || d < 0 || lambda <= 0)
        return out;
    typedef std::complex<double> C;
    const double s2 = n0*n0*(1.-cos0*cos0);
    const C q0(n0*cos0,0.), q1=std::sqrt(C(n1*n1-s2,0.)), q2=std::sqrt(C(n2*n2-s2,0.));
    // Exact grazing/critical singular limits are rejected, not silently clamped.
    const C ds01=q0+q1, ds12=q1+q2;
    const C dp01=n1*n1*q0+n0*n0*q1, dp12=n2*n2*q1+n1*n1*q2;
    if (std::abs(ds01)<1e-14 || std::abs(ds12)<1e-14 ||
        std::abs(dp01)<1e-14 || std::abs(dp12)<1e-14) return out;
    const C rs01=(q0-q1)/ds01, rs12=(q1-q2)/ds12;
    const C rp01=(n1*n1*q0-n0*n0*q1)/dp01, rp12=(n2*n2*q1-n1*n1*q2)/dp12;
    const C phase=std::exp(C(0.,4.*3.14159265358979323846*d/lambda)*q1);
    const C denS=1.+rs01*rs12*phase, denP=1.+rp01*rp12*phase;
    if (std::abs(denS)<1e-14 || std::abs(denP)<1e-14) return out;
    out.rs=std::norm((rs01+rs12*phase)/denS);
    out.rp=std::norm((rp01+rp12*phase)/denP);
    out.r=.5*(out.rs+out.rp); out.t=1.-out.r;
    out.substrateEvanescent=(s2>n2*n2);
    out.valid=std::isfinite(out.r) && out.r>=-1e-10 && out.r<=1.+1e-10;
    return out;
}
} }
