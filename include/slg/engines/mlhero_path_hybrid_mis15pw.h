// 15pw: diagnostic-only hybrid PATH MIS / native RR endpoint observation.
#ifndef SLG_MLHERO_PATH_HYBRID_MIS15PW_H
#define SLG_MLHERO_PATH_HYBRID_MIS15PW_H
#include <algorithm>
#include <cmath>
#include <cstdio>

struct MLHeroHybridMISBin15pw {
    unsigned long long calls=0, eligible=0, invalid=0, adjusted=0;
    unsigned long long rrActive=0, qBelowOne=0, different=0;
    double qSum=0., actualSum=0., referenceSum=0., maxAbsDifference=0.;
};
struct MLHeroHybridMIS15pw {
    MLHeroHybridMISBin15pw bins[3][66]; // DLS, finite hit, environment hit
    unsigned long long previousUnavailable[3]={}, previousMismatch[3]={};
};
struct MLHeroHybridPrevious15pw {
    bool available=false, nativeRR=false;
    float rawPdf=0.f, q=1.f;
    unsigned material=0, depth=0;
};
static thread_local MLHeroHybridMIS15pw mlHeroHybridMIS15pw;
static thread_local MLHeroHybridPrevious15pw mlHeroHybridPrevious15pw;

static double MLHeroMISWeight15pw(double first,double second) {
    const double scale=std::max(first,second);
    if(scale<=0.)return 0.;
    first/=scale;second/=scale;
    return first*first/(first*first+second*second);
}
static void MLHeroMISRecord15pw(unsigned stage,unsigned depth,bool eligible,
        bool adjusted,bool rrActive,double q,double actual,double reference) {
    if(stage>=3u)return;
    auto &a=mlHeroHybridMIS15pw.bins[stage][depth<=64u?depth:65u];
    ++a.calls;
    if(!eligible)return;
    if(!std::isfinite(q)||q<0.||q>1.||!std::isfinite(actual)||actual<0.||actual>1.||
            !std::isfinite(reference)||reference<0.||reference>1.) {++a.invalid;return;}
    ++a.eligible;a.adjusted+=adjusted;a.rrActive+=rrActive;a.qBelowOne+=q<1.;
    a.qSum+=q;a.actualSum+=actual;a.referenceSum+=reference;
    const double delta=std::fabs(actual-reference);
    a.different+=delta>1e-5;
    a.maxAbsDifference=std::max(a.maxAbsDifference,delta);
}
static void MLHeroMISWrite15pw(FILE *f,unsigned thread,bool hybrid) {
    if(!f)return;
    fprintf(f,"phase15pw PATH_HYBRID_ENDPOINT_MIS_CONFIG thread=%u hybrid=%u diagnosticsOnly=1 candidateApplied=0 rendererPhysicsChanged=0 extraSamplerDimensions=0 endpointSamplesAreIndependent=1 perSamplePairClosure=0 qAtHit=PREVIOUS_SAMPLED_NATIVE_RR_ON_SURVIVING_PATHS_ONLY dlsReference=RAW_DIRECTIONAL_PDF hitReference=RR_SCALED_DIRECTIONAL_PDF noProposedFixApplied=1\n",thread,hybrid?1u:0u);
    const char *names[3]={"DLS","FINITE_HIT","ENV_HIT"};
    for(unsigned stage=0;stage<3;++stage) {
        fprintf(f,"phase15pw PATH_HYBRID_ENDPOINT_MIS_COVERAGE thread=%u stage=%s previousUnavailable=%llu previousPdfMismatch=%llu\n",thread,names[stage],mlHeroHybridMIS15pw.previousUnavailable[stage],mlHeroHybridMIS15pw.previousMismatch[stage]);
        for(unsigned depth=0;depth<66;++depth) {
            const auto &a=mlHeroHybridMIS15pw.bins[stage][depth];if(!a.calls)continue;
            fprintf(f,"phase15pw PATH_HYBRID_ENDPOINT_MIS_BIN thread=%u stage=%s depthBin=%u calls=%llu eligible=%llu invalid=%llu adjusted=%llu rrActive=%llu qBelowOne=%llu different=%llu qSum=%.17g actualWeightSum=%.17g referenceWeightSum=%.17g maxAbsDifference=%.17g\n",thread,names[stage],depth,a.calls,a.eligible,a.invalid,a.adjusted,a.rrActive,a.qBelowOne,a.different,a.qSum,a.actualSum,a.referenceSum,a.maxAbsDifference);
        }
    }
}
#endif
