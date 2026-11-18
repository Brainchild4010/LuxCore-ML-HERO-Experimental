// ML HERO 15ps: diagnostic-only PATH light-tracing spectral-RR reduction audit.
// No survival decision, throughput, sampler dimension or renderer state is changed.
#ifndef SLG_MLHERO_PATH_LIGHT_RR15PS_H
#define SLG_MLHERO_PATH_LIGHT_RR15PS_H

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace slg { namespace {

static constexpr unsigned MLHeroPathLightRRMaterials15ps = 6u;
static constexpr unsigned MLHeroPathLightRRDepths15ps = 66u;

struct MLHeroPathLightRRBin15ps {
    unsigned long long calls=0, active=0, requested=0;
    unsigned long long nativeKilled=0, invalidNative=0;
    unsigned long long finitePost=0, invalidPost=0, scalarPost=0, rgbPost=0;

    // 15pr strict-scalar reference candidate, retained unchanged.
    unsigned long long strictValid=0, strictActive=0, strictKilled=0;
    unsigned long long strictDifferent=0, strictCompChecks=0, strictCompInvalid=0;
    unsigned long long radianceEtaValid=0, radianceEtaActive=0;
    unsigned long long radianceEtaKilled=0, radianceEtaDifferent=0;
    double strictQSum=0., strictBetaSum=0., strictBetaMax=0.;
    double radianceEtaQSum=0., strictCompResidualMax=0.;

    // Conservative RGB packet reduction candidate. It is evaluated for every
    // finite non-negative accumulated post-BSDF throughput. Decisions are only
    // compared where native RR is already active and its random value exists.
    unsigned long long maxValid=0, maxActive=0, maxKilled=0;
    unsigned long long maxDifferent=0, maxCompChecks=0, maxCompInvalid=0;
    double nativeQSum=0., maxQSum=0., maxBetaSum=0., maxBetaMax=0.;
    double maxCompResidualMax=0.;
};

struct MLHeroPathLightRRState15ps {
    bool enabled=false;
    bool etaRadianceValid=true;
    double etaRadianceScale=1.;
    unsigned long long paths=0, fromLightMismatches=0;
    unsigned long long transmitEvents=0, idealGlassTransmits=0;
    unsigned long long etaHelperValid=0, etaHelperInvalid=0;
    unsigned long long adjointValid=0, adjointInvalid=0;
    MLHeroPathLightRRBin15ps bins[MLHeroPathLightRRMaterials15ps][MLHeroPathLightRRDepths15ps];
};

static thread_local MLHeroPathLightRRState15ps mlHeroPathLightRR15ps;

static void MLHeroPathLightRRReset15ps(const bool enabled) {
    mlHeroPathLightRR15ps=MLHeroPathLightRRState15ps();
    mlHeroPathLightRR15ps.enabled=enabled;
}

static void MLHeroPathLightRRBegin15ps() {
    auto &s=mlHeroPathLightRR15ps;
    if(!s.enabled)return;
    ++s.paths;
    s.etaRadianceValid=true;
    s.etaRadianceScale=1.;
}

// The active light transport is IMPORTANCE transport. Its sampled Glass
// multiplier does not carry the camera/radiance eta^2 factor. The radiance eta
// history is retained only as a deliberately counterfactual warning.
static void MLHeroPathLightRREta15ps(const bool transmit,const bool idealGlass,
        const bool fromLight,const bool helperValid,const double eta2,
        const bool adjointIsValid) {
    auto &s=mlHeroPathLightRR15ps;
    if(!s.enabled)return;
    if(!fromLight)++s.fromLightMismatches;
    if(!transmit)return;
    ++s.transmitEvents;
    if(adjointIsValid)++s.adjointValid;else ++s.adjointInvalid;
    if(!idealGlass) {
        s.etaRadianceValid=false;
        return;
    }
    ++s.idealGlassTransmits;
    if(!helperValid||!std::isfinite(eta2)||eta2<=0.) {
        ++s.etaHelperInvalid;
        s.etaRadianceValid=false;
        return;
    }
    ++s.etaHelperValid;
    if(s.etaRadianceValid) {
        s.etaRadianceScale/=eta2;
        if(!std::isfinite(s.etaRadianceScale)||s.etaRadianceScale<=0.)
            s.etaRadianceValid=false;
    }
}

template <class Color> static bool MLHeroPathLightRRFinite15ps(const Color &v) {
    return !v.IsNaN()&&!v.IsInf()&&!v.IsNeg();
}

template <class Color> static bool MLHeroPathLightRRScalar15ps(const Color &v) {
    return v.c[0]==v.c[1]&&v.c[0]==v.c[2];
}

template <class Color> static double MLHeroPathLightRRMax15ps(const Color &v) {
    return std::max(static_cast<double>(v.c[0]),
        std::max(static_cast<double>(v.c[1]),static_cast<double>(v.c[2])));
}

static double MLHeroPathLightRRQ15ps(const double beta,const double cap) {
    return beta<cap?cap:(beta>1.?1.:beta);
}

static void MLHeroPathLightRRComp15ps(const double q,
        unsigned long long &checks,unsigned long long &invalid,double &residualMax) {
    ++checks;
    if(!(q>0.)||!std::isfinite(1./q))++invalid;
    else {
        const double residual=std::fabs(q*(1./q)-1.);
        if(residual>residualMax)residualMax=residual;
    }
}

template <class Color> static void MLHeroPathLightRRRecord15ps(
        const unsigned materialKind,const unsigned depth,const bool requested,
        const bool active,const double nativeQ,const double random,
        const bool nativeKilled,const Color &pre,const Color &sample,
        const double cap) {
    auto &s=mlHeroPathLightRR15ps;
    if(!s.enabled||materialKind>=MLHeroPathLightRRMaterials15ps)return;
    auto &a=s.bins[materialKind][depth<=64u?depth:65u];
    ++a.calls;a.active+=active;a.requested+=requested;
    if(!std::isfinite(nativeQ)||nativeQ<0.||nativeQ>1.)++a.invalidNative;
    else {a.nativeQSum+=nativeQ;if(active)a.nativeKilled+=nativeKilled;}
    const Color post=pre*sample;
    if(!MLHeroPathLightRRFinite15ps(post)) {++a.invalidPost;return;}
    ++a.finitePost;

    // New 15ps MAX_COMPONENT candidate: valid for every finite non-negative
    // RGB packet. It is conservative with respect to all three components.
    const double maxBeta=MLHeroPathLightRRMax15ps(post);
    if(std::isfinite(maxBeta)&&maxBeta>=0.&&std::isfinite(cap)&&cap>=0.&&cap<=1.) {
        ++a.maxValid;a.maxBetaSum+=maxBeta;
        if(maxBeta>a.maxBetaMax)a.maxBetaMax=maxBeta;
        const double maxQ=MLHeroPathLightRRQ15ps(maxBeta,cap);
        a.maxQSum+=maxQ;
        if(active) {
            ++a.maxActive;
            const bool killed=maxQ<random;
            a.maxKilled+=killed;
            a.maxDifferent+=(killed!=nativeKilled);
            MLHeroPathLightRRComp15ps(maxQ,a.maxCompChecks,a.maxCompInvalid,
                a.maxCompResidualMax);
        }
    }

    // Retain the exact 15pr strict-scalar reference path.
    if(!MLHeroPathLightRRScalar15ps(post)) {++a.rgbPost;return;}
    ++a.scalarPost;
    const double beta=post.c[0];
    if(!std::isfinite(beta)||beta<0.||!std::isfinite(cap)||cap<0.||cap>1.)return;
    ++a.strictValid;a.strictBetaSum+=beta;
    if(beta>a.strictBetaMax)a.strictBetaMax=beta;
    const double q=MLHeroPathLightRRQ15ps(beta,cap);a.strictQSum+=q;
    if(active) {
        ++a.strictActive;
        const bool killed=q<random;
        a.strictKilled+=killed;
        a.strictDifferent+=(killed!=nativeKilled);
        MLHeroPathLightRRComp15ps(q,a.strictCompChecks,a.strictCompInvalid,
            a.strictCompResidualMax);
    }
    if(s.etaRadianceValid) {
        const double etaBeta=beta*s.etaRadianceScale;
        if(std::isfinite(etaBeta)&&etaBeta>=0.) {
            ++a.radianceEtaValid;
            const double eq=MLHeroPathLightRRQ15ps(etaBeta,cap);
            a.radianceEtaQSum+=eq;
            if(active) {
                ++a.radianceEtaActive;
                const bool killed=eq<random;
                a.radianceEtaKilled+=killed;
                a.radianceEtaDifferent+=(killed!=nativeKilled);
            }
        }
    }
}

static void MLHeroPathLightRRWrite15ps(FILE *f,const char *engine,
        const unsigned thread,const bool hybridEnabled,
        const bool glassRequested,const bool materialRequested) {
    if(!f||!mlHeroPathLightRR15ps.enabled)return;
    const auto &s=mlHeroPathLightRR15ps;
    fprintf(f,"phase15ps PATH_LIGHT_RR_CONFIG engine=%s thread=%u enabled=%u hybridEnabled=%u glassRequested=%u materialRequested=%u diagnosticsOnly=1 candidateApplied=0 rendererPhysicsChanged=0 sameNativeRandomWhereAvailable=1 noRandomReadWhenNativeInactive=1 extraSamplerDimensions=0 strictCandidate=ACCUMULATED_STRICT_SCALAR_POST_BSDF maxCandidate=ACCUMULATED_RGB_MAX_COMPONENT_POST_BSDF maxDecisionScope=NATIVE_RR_ACTIVE_ONLY glassDecisionProbePending=1 importanceEtaConvention=IDENTITY radianceEtaConvention=COUNTERFACTUAL_ONLY roughGlassEtaHistory=UNSUPPORTED_INVALIDATES_COUNTERFACTUAL emissionSpectralNormalization=UNPROVEN GPU_UNCHANGED=1\n",
        engine,thread,s.enabled?1u:0u,hybridEnabled?1u:0u,
        glassRequested?1u:0u,materialRequested?1u:0u);
    fprintf(f,"phase15ps PATH_LIGHT_RR_PATHS engine=%s thread=%u paths=%llu fromLightMismatches=%llu transmitEvents=%llu idealGlassTransmits=%llu etaHelperValid=%llu etaHelperInvalid=%llu adjointValid=%llu adjointInvalid=%llu diagnosticsOnly=1\n",
        engine,thread,s.paths,s.fromLightMismatches,s.transmitEvents,
        s.idealGlassTransmits,s.etaHelperValid,s.etaHelperInvalid,
        s.adjointValid,s.adjointInvalid);
    const char *names[MLHeroPathLightRRMaterials15ps]={
        "GLASS","ROUGHGLASS","MATTE","METAL2","GLOSSY2","OTHER"};
    for(unsigned m=0;m<MLHeroPathLightRRMaterials15ps;++m)
        for(unsigned d=0;d<MLHeroPathLightRRDepths15ps;++d) {
            const auto &a=s.bins[m][d];if(!a.calls)continue;
            fprintf(f,"phase15ps PATH_LIGHT_RR_BIN engine=%s thread=%u material=%s depthBin=%u calls=%llu active=%llu requested=%llu nativeKilled=%llu invalidNative=%llu finitePost=%llu invalidPost=%llu scalarPost=%llu rgbPost=%llu strictValid=%llu strictActive=%llu strictKilled=%llu strictDifferent=%llu strictCompChecks=%llu strictCompInvalid=%llu strictCompResidualMax=%.17g strictQSum=%.17g strictBetaSum=%.17g strictBetaMax=%.17g maxValid=%llu maxActive=%llu maxKilled=%llu maxDifferent=%llu maxCompChecks=%llu maxCompInvalid=%llu maxCompResidualMax=%.17g maxQSum=%.17g maxBetaSum=%.17g maxBetaMax=%.17g nativeQSum=%.17g radianceEtaValid=%llu radianceEtaActive=%llu radianceEtaKilled=%llu radianceEtaDifferent=%llu radianceEtaQSum=%.17g strictCandidateApplied=0 maxCandidateApplied=0 radianceEtaCandidateApplied=0\n",
                engine,thread,names[m],d,a.calls,a.active,a.requested,
                a.nativeKilled,a.invalidNative,a.finitePost,a.invalidPost,
                a.scalarPost,a.rgbPost,a.strictValid,a.strictActive,
                a.strictKilled,a.strictDifferent,a.strictCompChecks,
                a.strictCompInvalid,a.strictCompResidualMax,a.strictQSum,
                a.strictBetaSum,a.strictBetaMax,a.maxValid,a.maxActive,
                a.maxKilled,a.maxDifferent,a.maxCompChecks,a.maxCompInvalid,
                a.maxCompResidualMax,a.maxQSum,a.maxBetaSum,a.maxBetaMax,
                a.nativeQSum,a.radianceEtaValid,a.radianceEtaActive,
                a.radianceEtaKilled,a.radianceEtaDifferent,a.radianceEtaQSum);
        }
}

} }

#endif
