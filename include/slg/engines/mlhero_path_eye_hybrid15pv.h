// 15pv: read-only PATH eye / hybrid spectral RR and MIS observations.
#ifndef SLG_MLHERO_PATH_EYE_HYBRID15PV_H
#define SLG_MLHERO_PATH_EYE_HYBRID15PV_H
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "slg/engines/mlhero_path_rr15fz.h"

struct MLHeroEyeHybridBin15pv {
    unsigned long long glass=0, transmit=0, nativeActive=0, nativeInactive=0;
    unsigned long long candidateEligible=0, candidateValid=0, invalidEta=0;
    unsigned long long invalidRepresentation=0, invalidScalar=0, nativeSampleUnavailable=0, qBelowOne=0;
    unsigned long long qAtFloor=0, qAtOne=0, collapsed=0;
    double qSum=0., betaSum=0., betaMax=0.;
};
struct MLHeroEyeHybridStats15pv {
    unsigned long long dls=0,dlsAdjusted=0,dlsInvalid=0;
    unsigned long long finiteSpecular=0,finiteOther=0,infiniteSpecular=0,infiniteOther=0;
    unsigned long long storedPdfMismatch=0,storedPdfChecks=0;
    MLHeroEyeHybridBin15pv bins[66];
};
static thread_local MLHeroEyeHybridStats15pv mlHeroEyeHybrid15pv;

template<class Color> static void MLHeroEyeHybridCandidate15pv(
        unsigned depth,unsigned startDepth,bool transmit,bool nativeActive,bool nativeSample,bool etaValid,
        bool representationValid,bool collapsed,const Color *post,
        unsigned count,const double *eta,double floorQ) {
    auto &a=mlHeroEyeHybrid15pv.bins[depth<=64u?depth:65u];
    ++a.glass;a.transmit+=transmit;a.nativeActive+=nativeActive;
    a.nativeInactive+=!nativeActive;
    // Do not compare a post-RR value to a pre-RR candidate.
    if(nativeActive||depth<startDepth)return;
    ++a.candidateEligible;a.collapsed+=collapsed;
    if(!nativeSample) {++a.nativeSampleUnavailable;return;}
    if(!etaValid) {++a.invalidEta;return;}
    if(!representationValid||!post||count==0u||count>8u) {
        ++a.invalidRepresentation;return;
    }
    double beta=0.;
    for(unsigned i=0;i<count;++i) {
        double lane=0.;const auto &v=post[i];
        if(!MLHeroPathRRScalar15fz(v.c[0],v.c[1],v.c[2],eta[i],&lane)) {
            ++a.invalidScalar;return;
        }
        beta=std::max(beta,lane);
    }
    bool selected=false;
    const float q=MLHeroPathRRSelect15fz(1.f,true,beta,floorQ,&selected);
    if(!selected||!std::isfinite(q)||q<0.f||q>1.f) {++a.invalidScalar;return;}
    ++a.candidateValid;a.qSum+=q;a.betaSum+=beta;a.betaMax=std::max(a.betaMax,beta);
    a.qBelowOne+=q<1.f;a.qAtOne+=q>=1.f;a.qAtFloor+=q==static_cast<float>(floorQ);
}

static void MLHeroEyeHybridWrite15pv(FILE *f,unsigned thread,bool hybrid,bool configured,
        unsigned depth,float floorQ) {
    if(!f)return;
    const auto &s=mlHeroEyeHybrid15pv;
    const bool effective=hybrid&&configured;
    fprintf(f,"phase15pv PATH_EYE_HYBRID_CONFIG thread=%u hybrid=%u configured=%u effective=%u candidateStartDepth=%u candidateFloor=%.9g candidateApplied=%u diagnosticsOnly=%u rendererPhysicsChanged=%u scope=IDEAL_GLASS_SPECULAR fallbackOnInvalid=BASELINE_RR sameReservedRRDimension=1 extraSamplerDimensions=0 noAdditionalRays=1 etaHistory=IDEAL_GLASS_ONLY qUsesConfiguredNativeRRCap=1 rrCompensation=CLASSIC_AND_ALL_LANES rawPdfMIS=UNCHANGED materialRR=UNCHANGED roughGlassCandidate=NOT_EVALUATED GPU_UNCHANGED=1\n",thread,hybrid?1u:0u,configured?1u:0u,effective?1u:0u,depth,floorQ,effective?1u:0u,effective?0u:1u,effective?1u:0u);
    fprintf(f,"phase15pv PATH_EYE_HYBRID_MIS thread=%u dls=%llu dlsAdjusted=%llu dlsInvalid=%llu finiteSpecular=%llu finiteOther=%llu infiniteSpecular=%llu infiniteOther=%llu storedPdfChecks=%llu storedPdfMismatch=%llu storedPdfCheck=IMMEDIATELY_AFTER_ADD_VERTEX noPairClosureClaim=1\n",thread,s.dls,s.dlsAdjusted,s.dlsInvalid,s.finiteSpecular,s.finiteOther,s.infiniteSpecular,s.infiniteOther,s.storedPdfChecks,s.storedPdfMismatch);
    for(unsigned d=0;d<66u;++d) {const auto &a=s.bins[d];if(!a.glass)continue;
        fprintf(f,"phase15pv PATH_EYE_HYBRID_GLASS thread=%u depthBin=%u glass=%llu transmit=%llu nativeActiveSurvived=%llu nativeInactive=%llu eligible=%llu valid=%llu nativeSampleUnavailable=%llu invalidEta=%llu invalidRepresentation=%llu invalidScalar=%llu collapsed=%llu qBelowOne=%llu qAtFloor=%llu qAtOne=%llu qSum=%.17g betaSum=%.17g betaMax=%.17g\n",thread,d,a.glass,a.transmit,a.nativeActive,a.nativeInactive,a.candidateEligible,a.candidateValid,a.nativeSampleUnavailable,a.invalidEta,a.invalidRepresentation,a.invalidScalar,a.collapsed,a.qBelowOne,a.qAtFloor,a.qAtOne,a.qSum,a.betaSum,a.betaMax);
    }
}
#endif
