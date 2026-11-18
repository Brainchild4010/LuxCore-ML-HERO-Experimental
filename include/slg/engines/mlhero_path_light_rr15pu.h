// ML HERO 15pu: live PATH light-tracing Glass/RoughGlass spectral RR audit.
// The renderer change is strictly gated by path.mlhero.rr.glass.lighttracing.enable.
#ifndef SLG_MLHERO_PATH_LIGHT_RR15PU_H
#define SLG_MLHERO_PATH_LIGHT_RR15PU_H

#include "slg/engines/mlhero_path_light_rr15pt.h"

namespace slg { namespace {

struct MLHeroPathLightLiveRRBin15pu {
    unsigned long long calls=0, eligible=0, selected=0, killed=0;
    unsigned long long invalidCandidate=0, nativeActive=0, nativeKilled=0;
    unsigned long long decisionDifferent=0, compensationChecks=0;
    unsigned long long compensationInvalid=0, qAtCap=0, qBelowOne=0, qAtOne=0;
    double qSum=0., betaSum=0., betaMax=0., compensationResidualMax=0.;
};

struct MLHeroPathLightLiveRRState15pu {
    bool enabled=false;
    MLHeroPathLightLiveRRBin15pu bins[MLHeroPathLightRRMaterials15ps][MLHeroPathLightRRDepths15ps];
};

static thread_local MLHeroPathLightLiveRRState15pu mlHeroPathLightLiveRR15pu;

static void MLHeroPathLightRRReset15pu(const bool enabled) {
    MLHeroPathLightRRReset15pt(enabled);
    mlHeroPathLightLiveRR15pu=MLHeroPathLightLiveRRState15pu();
    mlHeroPathLightLiveRR15pu.enabled=enabled;
}

template <class Color> static bool MLHeroPathLightRRCandidate15pu(
        const Color &relativePre,const bool relativeValid,const Color &sample,
        const double cap,float *q,double *beta) {
    if(!relativeValid||!std::isfinite(cap)||cap<=0.||cap>1.)return false;
    const Color post=relativePre*sample;
    if(!MLHeroPathLightRRFinite15ps(post))return false;
    const double b=MLHeroPathLightRRMax15ps(post);
    if(!std::isfinite(b)||b<0.)return false;
    const double probability=MLHeroPathLightRRQ15ps(b,cap);
    if(!std::isfinite(probability)||probability<=0.||probability>1.)return false;
    *q=static_cast<float>(probability);*beta=b;
    return true;
}

static void MLHeroPathLightRRRecord15pu(const unsigned materialKind,
        const unsigned depth,const bool eligible,const bool validCandidate,
        const double q,const double beta,const bool killed,
        const bool nativeActive,const double nativeQ,const double random,
        const bool nativeKilled,const double cap) {
    auto &s=mlHeroPathLightLiveRR15pu;
    if(!s.enabled||materialKind>=MLHeroPathLightRRMaterials15ps)return;
    auto &a=s.bins[materialKind][depth<=64u?depth:65u];
    ++a.calls;a.nativeActive+=nativeActive;a.nativeKilled+=nativeActive&&nativeKilled;
    if(!eligible)return;
    ++a.eligible;
    if(!validCandidate) {++a.invalidCandidate;return;}
    ++a.selected;a.killed+=killed;a.qSum+=q;a.betaSum+=beta;
    if(beta>a.betaMax)a.betaMax=beta;
    if(q==cap)++a.qAtCap;
    if(q<1.)++a.qBelowOne;else ++a.qAtOne;
    if(nativeActive&&std::isfinite(nativeQ)&&random>=0.)
        a.decisionDifferent+=((q<random)!=nativeKilled);
    MLHeroPathLightRRComp15ps(q,a.compensationChecks,a.compensationInvalid,
        a.compensationResidualMax);
}

static void MLHeroPathLightRRWrite15pu(FILE *f,const char *engine,
        const unsigned thread,const bool hybridEnabled,const bool configured,
        const unsigned startDepth,const double cap) {
    if(!f||!mlHeroPathLightLiveRR15pu.enabled)return;
    const auto &s=mlHeroPathLightLiveRR15pu;
    fprintf(f,"phase15pu PATH_LIGHT_GLASS_RR_LIVE_CONFIG engine=%s thread=%u diagnosticsEnabled=1 hybridEnabled=%u configured=%u startDepth=%u survivalLimit=%.9g scope=GLASS_ROUGHGLASS reduction=RELATIVE_THROUGHPUT_RGB_MAX_COMPONENT importanceEtaConvention=IDENTITY fallbackOnInvalid=NATIVE_RR randomDimension=EXISTING_RESERVED_RR_DIMENSION extraSamplerDimensions=0 offPreservesNativeExactly=1 candidateApplied=%u rendererPhysicsChanged=%u GPU_UNCHANGED=1\n",
        engine,thread,hybridEnabled?1u:0u,configured?1u:0u,startDepth,cap,
        configured?1u:0u,configured?1u:0u);
    const char *names[MLHeroPathLightRRMaterials15ps]={
        "GLASS","ROUGHGLASS","MATTE","METAL2","GLOSSY2","OTHER"};
    for(unsigned m=0;m<MLHeroPathLightRRMaterials15ps;++m)
        for(unsigned d=0;d<MLHeroPathLightRRDepths15ps;++d) {
            const auto &a=s.bins[m][d];if(!a.calls)continue;
            fprintf(f,"phase15pu PATH_LIGHT_GLASS_RR_LIVE_BIN engine=%s thread=%u material=%s depthBin=%u calls=%llu eligible=%llu selected=%llu killed=%llu invalidCandidate=%llu nativeActive=%llu nativeKilled=%llu decisionDifferent=%llu compensationChecks=%llu compensationInvalid=%llu compensationResidualMax=%.17g qAtCap=%llu qBelowOne=%llu qAtOne=%llu qSum=%.17g betaSum=%.17g betaMax=%.17g\n",
                engine,thread,names[m],d,a.calls,a.eligible,a.selected,a.killed,
                a.invalidCandidate,a.nativeActive,a.nativeKilled,a.decisionDifferent,
                a.compensationChecks,a.compensationInvalid,a.compensationResidualMax,
                a.qAtCap,a.qBelowOne,a.qAtOne,a.qSum,a.betaSum,a.betaMax);
        }
}

} }

#endif
