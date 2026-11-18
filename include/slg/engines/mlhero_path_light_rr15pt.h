// ML HERO 15pt: diagnostic-only relative-throughput PATH light RR audit.
// Builds on 15ps and preserves its absolute-flux candidate as a reference.
#ifndef SLG_MLHERO_PATH_LIGHT_RR15PT_H
#define SLG_MLHERO_PATH_LIGHT_RR15PT_H

#include "slg/engines/mlhero_path_light_rr15ps.h"

namespace slg { namespace {

struct MLHeroPathLightRelativeRRBin15pt {
    unsigned long long calls=0, requested=0, nativeActive=0, nativeKilled=0;
    unsigned long long historyValid=0, historyInvalid=0;
    unsigned long long postValid=0, postInvalid=0;
    unsigned long long candidateActive=0, candidateKilled=0, decisionDifferent=0;
    unsigned long long compensationChecks=0, compensationInvalid=0;
    unsigned long long qAtCap=0, qBelowOne=0, qAtOne=0;
    double nativeQSum=0., qSum=0., betaSum=0., betaMax=0.;
    double compensationResidualMax=0.;
};

struct MLHeroPathLightRelativeRRState15pt {
    bool enabled=false;
    unsigned long long paths=0, unitStarts=0;
    unsigned long long segmentUpdates=0, segmentInvalid=0;
    unsigned long long bounceUpdates=0, bounceInvalid=0;
    MLHeroPathLightRelativeRRBin15pt bins[MLHeroPathLightRRMaterials15ps][MLHeroPathLightRRDepths15ps];
};

static thread_local MLHeroPathLightRelativeRRState15pt mlHeroPathLightRelativeRR15pt;

static void MLHeroPathLightRRReset15pt(const bool enabled) {
    MLHeroPathLightRRReset15ps(enabled);
    mlHeroPathLightRelativeRR15pt=MLHeroPathLightRelativeRRState15pt();
    mlHeroPathLightRelativeRR15pt.enabled=enabled;
}

static void MLHeroPathLightRRBegin15pt() {
    MLHeroPathLightRRBegin15ps();
    auto &s=mlHeroPathLightRelativeRR15pt;
    if(!s.enabled)return;
    ++s.paths;
    ++s.unitStarts;
}

static void MLHeroPathLightRREta15pt(const bool transmit,const bool idealGlass,
        const bool fromLight,const bool helperValid,const double eta2,
        const bool adjointIsValid) {
    MLHeroPathLightRREta15ps(transmit,idealGlass,fromLight,helperValid,eta2,
        adjointIsValid);
}

template <class Color> static void MLHeroPathLightRRAdvance15pt(Color &relative,
        bool &valid,const Color &factor,const bool segment) {
    auto &s=mlHeroPathLightRelativeRR15pt;
    if(!valid)return;
    if(s.enabled) {
        if(segment)++s.segmentUpdates;else ++s.bounceUpdates;
    }
    const Color next=relative*factor;
    if(!MLHeroPathLightRRFinite15ps(next)) {
        valid=false;
        if(s.enabled) {
            if(segment)++s.segmentInvalid;else ++s.bounceInvalid;
        }
        return;
    }
    relative=next;
}

template <class Color> static void MLHeroPathLightRRRecord15pt(
        const unsigned materialKind,const unsigned depth,const bool requested,
        const bool active,const double nativeQ,const double random,
        const bool nativeKilled,const Color &absolutePre,const Color &relativePre,
        const bool relativeHistoryValid,const Color &sample,const double cap) {
    // Preserve the complete 15ps absolute-flux reference audit.
    MLHeroPathLightRRRecord15ps(materialKind,depth,requested,active,nativeQ,
        random,nativeKilled,absolutePre,sample,cap);

    auto &s=mlHeroPathLightRelativeRR15pt;
    if(!s.enabled||materialKind>=MLHeroPathLightRRMaterials15ps)return;
    auto &a=s.bins[materialKind][depth<=64u?depth:65u];
    ++a.calls;a.requested+=requested;a.nativeActive+=active;
    if(std::isfinite(nativeQ)&&nativeQ>=0.&&nativeQ<=1.) {
        a.nativeQSum+=nativeQ;
        if(active)a.nativeKilled+=nativeKilled;
    }
    if(!relativeHistoryValid) {++a.historyInvalid;return;}
    ++a.historyValid;
    const Color post=relativePre*sample;
    if(!MLHeroPathLightRRFinite15ps(post)) {++a.postInvalid;return;}
    ++a.postValid;
    const double beta=MLHeroPathLightRRMax15ps(post);
    if(!std::isfinite(beta)||beta<0.||!std::isfinite(cap)||cap<0.||cap>1.) {
        ++a.postInvalid;
        --a.postValid;
        return;
    }
    a.betaSum+=beta;if(beta>a.betaMax)a.betaMax=beta;
    const double q=MLHeroPathLightRRQ15ps(beta,cap);
    a.qSum+=q;
    if(q==cap)++a.qAtCap;
    if(q<1.)++a.qBelowOne;else ++a.qAtOne;
    if(active) {
        ++a.candidateActive;
        const bool killed=q<random;
        a.candidateKilled+=killed;
        a.decisionDifferent+=(killed!=nativeKilled);
        MLHeroPathLightRRComp15ps(q,a.compensationChecks,
            a.compensationInvalid,a.compensationResidualMax);
    }
}

static void MLHeroPathLightRRWrite15pt(FILE *f,const char *engine,
        const unsigned thread,const bool hybridEnabled,
        const bool glassRequested,const bool materialRequested) {
    // Keep 15ps output available for direct regression comparison.
    MLHeroPathLightRRWrite15ps(f,engine,thread,hybridEnabled,glassRequested,
        materialRequested);
    if(!f||!mlHeroPathLightRelativeRR15pt.enabled)return;
    const auto &s=mlHeroPathLightRelativeRR15pt;
    fprintf(f,"phase15pt PATH_LIGHT_RELATIVE_RR_CONFIG engine=%s thread=%u enabled=%u hybridEnabled=%u glassRequested=%u materialRequested=%u diagnosticsOnly=1 candidateApplied=0 rendererPhysicsChanged=0 startThroughput=UNIT_RGB excludesLightEmission=1 excludesLightPickPdf=1 excludesLightEmitPdf=1 includesSegmentTransmittance=1 includesPreviousBSDF=1 includesPreviousNativeRRCompensationOnce=1 currentNativeRRCompensationExcluded=1 reduction=RGB_MAX_COMPONENT importanceEtaConvention=IDENTITY decisionScope=NATIVE_RR_ACTIVE_ONLY noRandomReadWhenNativeInactive=1 extraSamplerDimensions=0 glassDecisionProbePending=1 GPU_UNCHANGED=1\n",
        engine,thread,s.enabled?1u:0u,hybridEnabled?1u:0u,
        glassRequested?1u:0u,materialRequested?1u:0u);
    fprintf(f,"phase15pt PATH_LIGHT_RELATIVE_RR_PATHS engine=%s thread=%u paths=%llu unitStarts=%llu segmentUpdates=%llu segmentInvalid=%llu bounceUpdates=%llu bounceInvalid=%llu diagnosticsOnly=1\n",
        engine,thread,s.paths,s.unitStarts,s.segmentUpdates,s.segmentInvalid,
        s.bounceUpdates,s.bounceInvalid);
    const char *names[MLHeroPathLightRRMaterials15ps]={
        "GLASS","ROUGHGLASS","MATTE","METAL2","GLOSSY2","OTHER"};
    for(unsigned m=0;m<MLHeroPathLightRRMaterials15ps;++m)
        for(unsigned d=0;d<MLHeroPathLightRRDepths15ps;++d) {
            const auto &a=s.bins[m][d];if(!a.calls)continue;
            fprintf(f,"phase15pt PATH_LIGHT_RELATIVE_RR_BIN engine=%s thread=%u material=%s depthBin=%u calls=%llu requested=%llu nativeActive=%llu nativeKilled=%llu historyValid=%llu historyInvalid=%llu postValid=%llu postInvalid=%llu candidateActive=%llu candidateKilled=%llu decisionDifferent=%llu compensationChecks=%llu compensationInvalid=%llu compensationResidualMax=%.17g qAtCap=%llu qBelowOne=%llu qAtOne=%llu nativeQSum=%.17g qSum=%.17g betaSum=%.17g betaMax=%.17g candidateApplied=0\n",
                engine,thread,names[m],d,a.calls,a.requested,a.nativeActive,
                a.nativeKilled,a.historyValid,a.historyInvalid,a.postValid,
                a.postInvalid,a.candidateActive,a.candidateKilled,
                a.decisionDifferent,a.compensationChecks,a.compensationInvalid,
                a.compensationResidualMax,a.qAtCap,a.qBelowOne,a.qAtOne,
                a.nativeQSum,a.qSum,a.betaSum,a.betaMax);
        }
}

} }

#endif
