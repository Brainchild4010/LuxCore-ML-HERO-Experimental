// ML HERO 15pr: diagnostic-only PATH light-tracing spectral-RR candidate audit.
// No survival decision, throughput, sampler dimension or renderer state is changed.
#ifndef SLG_MLHERO_PATH_LIGHT_RR15PR_H
#define SLG_MLHERO_PATH_LIGHT_RR15PR_H

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace slg { namespace {

static constexpr unsigned MLHeroPathLightRRMaterials15pr = 6u;
static constexpr unsigned MLHeroPathLightRRDepths15pr = 66u;

struct MLHeroPathLightRRBin15pr {
    unsigned long long calls=0, active=0, requested=0;
    unsigned long long nativeKilled=0, invalidNative=0;
    unsigned long long finitePost=0, invalidPost=0, scalarPost=0, rgbPost=0;
    unsigned long long candidateValid=0, candidateActive=0, candidateKilled=0;
    unsigned long long decisionDifferent=0, compensationChecks=0, compensationInvalid=0;
    unsigned long long radianceEtaValid=0, radianceEtaActive=0;
    unsigned long long radianceEtaKilled=0, radianceEtaDifferent=0;
    double nativeQSum=0., candidateQSum=0., radianceEtaQSum=0.;
    double betaSum=0., betaMax=0., compensationResidualMax=0.;
};

struct MLHeroPathLightRRState15pr {
    bool enabled=false;
    bool etaRadianceValid=true;
    double etaRadianceScale=1.;
    unsigned long long paths=0, fromLightMismatches=0;
    unsigned long long transmitEvents=0, idealGlassTransmits=0;
    unsigned long long etaHelperValid=0, etaHelperInvalid=0;
    unsigned long long adjointValid=0, adjointInvalid=0;
    MLHeroPathLightRRBin15pr bins[MLHeroPathLightRRMaterials15pr][MLHeroPathLightRRDepths15pr];
};

static thread_local MLHeroPathLightRRState15pr mlHeroPathLightRR15pr;

static void MLHeroPathLightRRReset15pr(const bool enabled) {
    mlHeroPathLightRR15pr=MLHeroPathLightRRState15pr();
    mlHeroPathLightRR15pr.enabled=enabled;
}

static void MLHeroPathLightRRBegin15pr() {
    auto &s=mlHeroPathLightRR15pr;
    if(!s.enabled)return;
    ++s.paths;
    s.etaRadianceValid=true;
    s.etaRadianceScale=1.;
}

// The active light transport is IMPORTANCE transport. Its sampled Glass
// multiplier does not carry the camera/radiance eta^2 factor. We therefore
// retain the plain accumulated scalar candidate as the prospective light-side
// candidate. The eye/radiance eta convention is tracked only as a deliberately
// counterfactual diagnostic so that an accidental copied convention is visible.
static void MLHeroPathLightRREta15pr(const bool transmit,const bool idealGlass,
        const bool fromLight,const bool helperValid,const double eta2,
        const bool adjointIsValid) {
    auto &s=mlHeroPathLightRR15pr;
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

template <class Color> static bool MLHeroPathLightRRFinite15pr(const Color &v) {
    return !v.IsNaN()&&!v.IsInf()&&!v.IsNeg();
}

template <class Color> static bool MLHeroPathLightRRScalar15pr(const Color &v) {
    return v.c[0]==v.c[1]&&v.c[0]==v.c[2];
}

static double MLHeroPathLightRRQ15pr(const double beta,const double cap) {
    return beta<cap?cap:(beta>1.?1.:beta);
}

template <class Color> static void MLHeroPathLightRRRecord15pr(
        const unsigned materialKind,const unsigned depth,const bool requested,
        const bool active,const double nativeQ,const double random,
        const bool nativeKilled,const Color &pre,const Color &sample,
        const double cap) {
    auto &s=mlHeroPathLightRR15pr;
    if(!s.enabled||materialKind>=MLHeroPathLightRRMaterials15pr)return;
    auto &a=s.bins[materialKind][depth<=64u?depth:65u];
    ++a.calls;a.active+=active;a.requested+=requested;
    if(!std::isfinite(nativeQ)||nativeQ<0.||nativeQ>1.)++a.invalidNative;
    else {a.nativeQSum+=nativeQ;if(active)a.nativeKilled+=nativeKilled;}
    const Color post=pre*sample;
    if(!MLHeroPathLightRRFinite15pr(post)) {++a.invalidPost;return;}
    ++a.finitePost;
    if(!MLHeroPathLightRRScalar15pr(post)) {++a.rgbPost;return;}
    ++a.scalarPost;
    const double beta=post.c[0];
    if(!std::isfinite(beta)||beta<0.||!std::isfinite(cap)||cap<0.||cap>1.)return;
    ++a.candidateValid;a.betaSum+=beta;if(beta>a.betaMax)a.betaMax=beta;
    const double q=MLHeroPathLightRRQ15pr(beta,cap);a.candidateQSum+=q;
    if(active) {
        ++a.candidateActive;
        const bool killed=q<random;
        a.candidateKilled+=killed;
        a.decisionDifferent+=(killed!=nativeKilled);
        ++a.compensationChecks;
        if(!(q>0.)||!std::isfinite(1./q))++a.compensationInvalid;
        else {
            const double residual=std::fabs(q*(1./q)-1.);
            if(residual>a.compensationResidualMax)a.compensationResidualMax=residual;
        }
    }
    // Counterfactual only: this is the camera/radiance eta convention and is
    // intentionally never selected for the IMPORTANCE light path.
    if(s.etaRadianceValid) {
        const double etaBeta=beta*s.etaRadianceScale;
        if(std::isfinite(etaBeta)&&etaBeta>=0.) {
            ++a.radianceEtaValid;
            const double eq=MLHeroPathLightRRQ15pr(etaBeta,cap);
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

static void MLHeroPathLightRRWrite15pr(FILE *f,const char *engine,
        const unsigned thread,const bool hybridEnabled,
        const bool glassRequested,const bool materialRequested) {
    if(!f||!mlHeroPathLightRR15pr.enabled)return;
    const auto &s=mlHeroPathLightRR15pr;
    fprintf(f,"phase15pr PATH_LIGHT_RR_CONFIG engine=%s thread=%u enabled=%u hybridEnabled=%u glassRequested=%u materialRequested=%u diagnosticsOnly=1 candidateApplied=0 rendererPhysicsChanged=0 sameNativeRandom=1 extraSamplerDimensions=0 currentRRCompensationExcluded=1 previousRRCompensationRetained=1 candidate=ACCUMULATED_STRICT_SCALAR_POST_BSDF importanceEtaConvention=IDENTITY radianceEtaConvention=COUNTERFACTUAL_ONLY roughGlassEtaHistory=UNSUPPORTED_INVALIDATES_COUNTERFACTUAL emissionSpectralNormalization=UNPROVEN GPU_UNCHANGED=1\n",
        engine,thread,s.enabled?1u:0u,hybridEnabled?1u:0u,
        glassRequested?1u:0u,materialRequested?1u:0u);
    fprintf(f,"phase15pr PATH_LIGHT_RR_PATHS engine=%s thread=%u paths=%llu fromLightMismatches=%llu transmitEvents=%llu idealGlassTransmits=%llu etaHelperValid=%llu etaHelperInvalid=%llu adjointValid=%llu adjointInvalid=%llu diagnosticsOnly=1\n",
        engine,thread,s.paths,s.fromLightMismatches,s.transmitEvents,
        s.idealGlassTransmits,s.etaHelperValid,s.etaHelperInvalid,
        s.adjointValid,s.adjointInvalid);
    const char *names[MLHeroPathLightRRMaterials15pr]={
        "GLASS","ROUGHGLASS","MATTE","METAL2","GLOSSY2","OTHER"};
    for(unsigned m=0;m<MLHeroPathLightRRMaterials15pr;++m)
        for(unsigned d=0;d<MLHeroPathLightRRDepths15pr;++d) {
            const auto &a=s.bins[m][d];if(!a.calls)continue;
            fprintf(f,"phase15pr PATH_LIGHT_RR_BIN engine=%s thread=%u material=%s depthBin=%u calls=%llu active=%llu requested=%llu nativeKilled=%llu invalidNative=%llu finitePost=%llu invalidPost=%llu scalarPost=%llu rgbPost=%llu candidateValid=%llu candidateActive=%llu candidateKilled=%llu decisionDifferent=%llu compensationChecks=%llu compensationInvalid=%llu compensationResidualMax=%.17g nativeQSum=%.17g candidateQSum=%.17g betaSum=%.17g betaMax=%.17g radianceEtaValid=%llu radianceEtaActive=%llu radianceEtaKilled=%llu radianceEtaDifferent=%llu radianceEtaQSum=%.17g importanceCandidateApplied=0 radianceEtaCandidateApplied=0\n",
                engine,thread,names[m],d,a.calls,a.active,a.requested,
                a.nativeKilled,a.invalidNative,a.finitePost,a.invalidPost,
                a.scalarPost,a.rgbPost,a.candidateValid,a.candidateActive,
                a.candidateKilled,a.decisionDifferent,a.compensationChecks,
                a.compensationInvalid,a.compensationResidualMax,a.nativeQSum,
                a.candidateQSum,a.betaSum,a.betaMax,a.radianceEtaValid,
                a.radianceEtaActive,a.radianceEtaKilled,a.radianceEtaDifferent,
                a.radianceEtaQSum);
        }
}

} }

#endif
