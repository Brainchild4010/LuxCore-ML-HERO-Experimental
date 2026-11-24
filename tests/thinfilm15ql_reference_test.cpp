#include "slg/engines/mlhero_thinfilm15ql.h"
#include <cstdio>
#include <cmath>
#include <cstdlib>
using slg::mlhero15ql::Evaluate;
static void check(bool x, const char *label) { if (!x) { std::fprintf(stderr,"FAIL %s\n",label); std::exit(1); } }
static bool near(double a,double b,double eps=1e-10) { return std::abs(a-b)<eps; }
int main() {
    auto plain=Evaluate(1.,1.3,1.5,1.,0.,550.);
    check(plain.valid && near(plain.r, .04),"zero thickness bare Fresnel");
    auto ar=Evaluate(1.,std::sqrt(1.5),1.5,1.,550./(4.*std::sqrt(1.5)),550.);
    check(ar.valid && ar.r<1e-25,"quarter-wave antireflection");
    auto same=Evaluate(1.,1.,1.,.4,200.,550.);
    check(same.valid && near(same.r,0.),"matched media");
    auto tir=Evaluate(1.5,1.2,1.,.5,400.,550.);
    check(tir.valid && tir.substrateEvanescent && near(tir.r,1.,1e-9),"substrate TIR");
    auto frustrated=Evaluate(1.5,1.,1.5,.5,50.,550.);
    check(frustrated.valid && frustrated.t > 0. && frustrated.t < 1.,"evanescent gap transmits");
    for (double n0: {1.,1.5}) for (double n2: {1.,1.5})
      for (double c: {.15,.35,.6,.85,1.}) for (double d: {0.,10.,120.,400.,1800.})
        for (double w: {380.,450.,550.,700.,780.}) {
            auto a=Evaluate(n0,1.3,n2,c,d,w);
            check(a.valid && a.r >= -1e-10 && a.r <= 1.+1e-10 && a.t >= -1e-10,"finite bounded");
            double sint2=(n0/n2)*(n0/n2)*(1.-c*c);
            if (sint2<.999999) {
                double cb=std::sqrt(1.-sint2);
                auto b=Evaluate(n2,1.3,n0,cb,d,w);
                check(b.valid && near(a.r,b.r,1e-9),"reciprocity of reflectance");
            }
        }
    check(!Evaluate(1,1.3,1.5,0,100,550).valid,"grazing flagged");
    check(!Evaluate(1,1.3,1.5,1,-1,550).valid,"invalid thickness flagged");
    std::puts("PASS: Fresnel, AR, matched IOR, TIR, frustrated TIR, bounds, reciprocity, invalid inputs");
}
