/***************************************************************************
 * Copyright 1998-2020 by authors (see AUTHORS.txt)                        *
 *                                                                         *
 *   This file is part of LuxCoreRender.                                   *
 *                                                                         *
 * Licensed under the Apache License, Version 2.0 (the "License");         *
 * you may not use this file except in compliance with the License.        *
 * You may obtain a copy of the License at                                 *
 *                                                                         *
 *     http://www.apache.org/licenses/LICENSE-2.0                          *
 *                                                                         *
 * Unless required by applicable law or agreed to in writing, software     *
 * distributed under the License is distributed on an "AS IS" BASIS,       *
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.*
 * See the License for the specific language governing permissions and     *
 * limitations under the License.                                          *
 ***************************************************************************/


#include <atomic>
#include <bit>
#include <map>
#include <numeric>
#include <tuple>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include "slg/engines/mlhero_version.h"
#include "slg/engines/mlhero_unit_reflectance15fx.h"
#include "slg/engines/mlhero_glass_color15sy.h"
#include "slg/lights/sunlight.h"
#include "slg/engines/mlhero_path_rr15fz.h"
#include "slg/engines/mlhero_path_eye_hybrid15pv.h"
#include "slg/engines/mlhero_path_hybrid_mis15pw.h"
#include "mlherolog.h"
#include <cstdio>
#include <mutex>
#include <memory>
#include <optional>
// 15fh BEGIN diagnostic-only
#include "slg/engines/mlhero_diagnostics15fh.h"
#include "slg/lights/trianglelight.h"
// 15fh END


#include "luxrays/utils/properties.h"
#include "luxrays/core/color/spds/rgbrefl.h"
#include "luxrays/core/color/spds/rgbillum.h"
#include "luxrays/core/color/spds/data/xyzbasis.h"
#include "luxrays/core/color/spds/data/rgbD65_MLHERO_380_780.h"
#include "slg/lights/light.h"
#include "slg/lights/mappointlight.h"
#include "slg/lights/mapspherelight.h"
#include "slg/lights/spherelight.h"
#include "slg/materials/glossy2.h"

#include <span>
#include "slg/materials/matte.h"
#include "slg/usings.h"
#include "slg/engines/pathtracer.h"
#include "slg/engines/mnee/mnee_diagnostic15rb.h"
// 15ri BEGIN exact-length SMS probe header
#include "slg/engines/mnee/sms_chain_diagnostic15ri.h"
#include "slg/engines/mnee/sms_combined15rq.h"
// 15ri END exact-length SMS probe header
#include "slg/engines/caches/photongi/photongicache.h"
#include "slg/samplers/metropolis.h"
#include "slg/utils/varianceclamping.h"
#include "slg/cameras/camera.h"
// 15sg BEGIN sphere path coverage and film diagnostics
#include "slg/engines/mnee/sms_sphere_diagnostic15sg.h"
// 15sg END sphere path coverage and film diagnostics
// 15si BEGIN shading-normal angle and object diagnostics
#include "slg/engines/mnee/sms_normals_diagnostic15si.h"
// 15si END shading-normal angle and object diagnostics
// 15sj BEGIN interpolated normals for analytic sphere connections
#include "slg/engines/mnee/sms_smooth_glass15sj.h"
#include "slg/engines/mnee/sms_metal_reflection15ta.h"
#include "slg/engines/cpupathguiding.h"
#include "slg/engines/mnee/sms_start_guiding15te.h"
#include "slg/engines/mnee/sms_timing15tn.h"
// 15sj END interpolated normals for analytic sphere connections
// 15so BEGIN report sphere Newton termination causes
#include "slg/engines/mnee/sms_newton_diagnostic15so.h"
// 15so END report sphere Newton termination causes

// ML HERO dispersion helpers implemented in glass.cpp.
// They are currently defined in the global namespace (same as the BIDIR patch).
void SetMLHeroEnabled(const bool enabled);
extern thread_local bool mlHeroRoughGlassFresnelImportance;
extern thread_local bool mlHeroPathGlassFresnelTest;

static bool PathGlassFresnelTestRequested() {
	static const bool requested = [] {
		const char *value = std::getenv("MLHERO_PATH_GLASS_FRESNEL_TEST");
		return value && std::string_view(value) == "1";
	}();
	return requested;
}
// 15gf PATH diagnostic bridge; never changes BSDF transport.
thread_local bool mlHeroPathRoughConsistencyEnabled15gf = false;
static std::atomic<bool> mlHeroPathHeavyDiagnostics15gf(false);
static std::atomic<unsigned int> mlHeroPathRoughConsistencyDetails15gf(0u);
static std::atomic<unsigned long long> mlHeroPathRoughConsistencyChecks15gf(0ull);

void SetMLHeroWavelengthCount(const u_int count);
void SetMLHeroWaveLengthAt(const u_int lane, const float waveLength, const float sampleWeight);
float GetMLHeroWaveLengthAt(const u_int lane);
float GetMLHeroSampleWeightAt(const u_int lane);
void SetMLHeroActiveLane(const u_int lane);
void SetMLDispersionWaveLength(const float waveLength);
void SetMLDispersionWaveLength(const float waveLength, const float sampleWeight);
luxrays::Spectrum GetMLDispersionSampleColor();
luxrays::Spectrum GetMLHeroSampleColorAt(const u_int lane);
bool GetMLDispersionUsed();
bool GetMLHeroPacketFallbackUsed();

#include <shared_mutex>
#ifdef HERO_TEST_OPENPGL
#include <openpgl/cpp/OpenPGL.h>
#endif
using namespace luxrays;
namespace slg::cpupathguiding {

class OnlineDirectionBackend {
public:
    enum Mode { Spatial, OpenPGL };
    explicit OnlineDirectionBackend(Mode mode, float guideFraction = .25f) :
            mode(mode), guideFraction(guideFraction) {
#ifdef HERO_TEST_OPENPGL
        if (mode == OpenPGL) {
            device = std::make_unique<openpgl::cpp::Device>(PGL_DEVICE_TYPE_CPU_4, 2);
            openpgl::cpp::FieldConfig cfg;
            cfg.Init(PGL_SPATIAL_STRUCTURE_KDTREE, PGL_DIRECTIONAL_DISTRIBUTION_VMM, true);
            field = std::make_unique<openpgl::cpp::Field>(device.get(), cfg);
        }
#endif
    }
    void SetBounds(const BBox &bounds) {
        origin=bounds.pMin;
        const float extent=(bounds.pMax-bounds.pMin).Length();
#ifdef HERO_TEST_OPENPGL
        if (field && std::isfinite(extent) && extent > 0.f)
            field->SetSceneBounds({{bounds.pMin.x,bounds.pMin.y,bounds.pMin.z},
                                  {bounds.pMax.x,bounds.pMax.y,bounds.pMax.z}});
#endif
        pitch=std::isfinite(extent) && extent>0.f?extent/128.f:1.f;
    }
    Key At(const void *receiver,const Point &p,const bool front) const {
        const auto d=(p-origin)/pitch;
        const auto index=[](float x) {return static_cast<unsigned>(std::clamp(x,0.f,65535.f));};
        return {receiver,index(d.x),index(d.y),front,index(d.z)};
    }
    struct LocalPlan {
        float attempt = 0.f, trainingFraction = 0.f;
        Vector center;
        float cosine = 1.f, mass = 0.f;
    };

    void EnableLocalMNEE() {
        if (mode == OpenPGL && !localMnee)
            localMnee = std::make_unique<LocalTraining>();
    }

    bool HasLocalMNEE() const {
        return bool(localMnee);
    }

    LocalPlan Plan(const Key &key) {
        auto &slot = localMnee->regions[RegionIndex(key)];
        std::lock_guard lock(slot.mutex);
        if (!(slot.key == key)) {
            slot.key = key;
            slot.data = {};
        }
        const auto &d = slot.data;
        const double effective = d.nativeSquare > 0. ? d.nativeSum * d.nativeSum / d.nativeSquare : 0.;
        const float shadow = (d.shadowed + 2.f) / (d.directTests + 4.f);
        const float trust = std::min(1.f, 12.f * (d.solved + 1.f) / (d.attempts + 12.f));
        const float need = static_cast<float>(8. / (8. + effective));
        LocalPlan plan;
        plan.attempt = .125f * shadow * trust * need / (1.f + d.solved / 32.f);
        plan.trainingFraction = std::min(.25f, 4.f * plan.attempt);
        if (d.solved >= 4u) {
            const Vector mean = d.directionSum / static_cast<float>(d.solved);
            const float length = mean.Length();
            const float width = std::max({2e-6f, 2.f * static_cast<float>(d.apparentSum / d.solved),
                5.f * (1.f - length)});
            if (length > 0.f && width < .12f) {
                plan.center = mean / length;
                plan.cosine = 1.f - width;
                plan.mass = .8f * d.solved / (d.solved + 8.f);
                ++mneeConePlans;
            }
        }
        return plan;
    }

    void ObserveDirect(const Key &key, const bool shadowed) {
        auto &slot = localMnee->regions[RegionIndex(key)];
        std::lock_guard lock(slot.mutex);
        if (slot.key == key) {
            ++slot.data.directTests;
            slot.data.shadowed += shadowed;
        }
    }

    void ObserveMNEE(const Key &key, const Vector *direction, const double apparent = 0.) {
        ++mneeAttempts;
        if (direction)
            ++mneeAccepted;
        auto &slot = localMnee->regions[RegionIndex(key)];
        std::lock_guard lock(slot.mutex);
        if (slot.key == key) {
            ++slot.data.attempts;
            if (direction) {
                ++slot.data.solved;
                slot.data.directionSum += *direction;
                slot.data.apparentSum += apparent;
            }
        }
    }

    void ObserveTransmission(const Key &key, const float score) {
        auto &slot = localMnee->regions[RegionIndex(key)];
        std::lock_guard lock(slot.mutex);
        if (slot.key == key) {
            auto &d = slot.data;
            d.nativeSum += score;
            d.nativeSquare += static_cast<double>(score) * score;
            if (++d.nativeHits % 64u == 0u) {
                d.nativeSum *= .5;
                d.nativeSquare *= .25;
            }
        }
    }

    const Snapshot *Read(const Key &key, const Point &p, const LocalPlan *plan = nullptr) {
        static thread_local std::optional<Snapshot> local;
        local.reset();
        if (mode == Spatial) {
            auto &cell = cells[Index(key)];
            std::lock_guard lock(cell.mutex);
            if (cell.key == key && cell.active && cell.alpha > 0.f)
                local.emplace(*cell.active, cell.alpha, cell.widths);
        }
#ifdef HERO_TEST_OPENPGL
        else if (ready.load(std::memory_order_relaxed) || (plan && plan->mass > 0.f)) {
            static thread_local openpgl::cpp::SurfaceSamplingDistribution distribution(field.get());
            static thread_local OpenPGLProposal snapshot;
            snapshot = {};
            // The pinned VMM copies its lobes. This snapshot then serves
            // direct-light MIS and the sampled eye continuation together.
            if (ready.load(std::memory_order_relaxed)) {
                float regionSample = .5f;
                std::shared_lock lock(fieldMutex);
                if (distribution.Init(field.get(), {p.x,p.y,p.z},regionSample))
                    snapshot.field = &distribution;
            }
            if (plan && plan->mass > 0.f) {
                snapshot.axis = plan->center;
                snapshot.radius = 1. - static_cast<double>(plan->cosine);
                snapshot.coneMass = snapshot.field ? plan->mass : 1.f;
            }
            if (snapshot.field || snapshot.coneMass > 0.f)
                local.emplace(guideFraction, &snapshot,
                    [](const void *ptr,const Vector &d) { return static_cast<const OpenPGLProposal *>(ptr)->Pdf(d); },
                    [](const void *ptr,float u,float v) { return static_cast<const OpenPGLProposal *>(ptr)->Sample(u,v); });
        }
#endif
        return local ? &*local : nullptr;
    }
    void Train(const Key &key, const Point &p, const Vector &dir, float value, float pdf) {
        if (!(pdf>0.f && std::isfinite(pdf) && std::isfinite(value)))
            return;
        const double contribution = std::max(0.f,value);
        if (contribution>0.)
            ++hits;
        else
            ++misses;
        if (mode == Spatial) {
            auto &cell = cells[Index(key)];
            std::lock_guard lock(cell.mutex);
            if (!(cell.key == key)) {
                cell.key=key;
                cell.positives=Reservoir{};
                cell.active.reset();
                cell.validation=Validation{};
                cell.alpha=0.f;
            }
            if (cell.active) {
                auto &v=cell.validation;
                ++v.attempts;
                if (contribution>0.) {
                    const double guide=Snapshot(*cell.active,1.f,cell.widths).Pdf(dir,pdf);
                    const double energy=contribution*contribution;
                    v.base+=energy;
                    v.square+=energy*energy;
                    for (unsigned i=0;i<alphas.size();++i)
                        v.candidate[i]+=energy / (1.-alphas[i]+alphas[i]*guide/pdf);
                }
                if (v.attempts==256) {
                    const double effective=v.square>0. ? v.base*v.base/v.square : 0.;
                    cell.alpha=0.f;
                    if (effective>=4.) {
                        double minimum=.95*v.base;
                        for (unsigned i=0;i<alphas.size();++i)
                            if (v.candidate[i]<minimum) {
                                minimum=v.candidate[i];
                                cell.alpha=alphas[i];
                            }
                    }
                    // A fresh epoch is required after replacing the proposal.
                    // Keep a useful model until its validation fails.
                    if (!cell.alpha && cell.positives.count>=8)
                        Fit(cell);
                    cell.validation=Validation{};
                    ++updates;
                }
            }
            if (contribution>0.) {
                cell.positives.Record({dir,static_cast<float>(std::sqrt(contribution))});
                if (!cell.active && cell.positives.count>=8)
                    Fit(cell);
            }
            return;
        }
#ifdef HERO_TEST_OPENPGL
        if (contribution>0.) {
            openpgl::cpp::SampleData sample{};
            sample.position={p.x,p.y,p.z};
            sample.direction={dir.x,dir.y,dir.z};
            sample.weight=static_cast<float>(contribution);
            sample.pdf=pdf;
            sample.distance=1.f; // Non-parallax VMM. No virtual-source distance is assumed.
            std::lock_guard lock(samplesMutex);
            samples.AddSample(sample);
            if (++pending>=4096) {
                const auto started=std::chrono::steady_clock::now();
                {
                    std::unique_lock lock(fieldMutex);
                    field->UpdateSurface(samples);
                }
                samples.ClearSurface();
                pending=0;
                ready=true;
                fitNs+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
                ++updates;
            }
        }
#endif
    }

    const Mode mode;
    const float guideFraction;
    std::atomic<unsigned long long> hits{},misses{},updates{},fitNs{};
    std::atomic<unsigned long long> mneeAttempts{}, mneeAccepted{}, mneeConePlans{};

private:
    struct RegionData {
        unsigned directTests = 0, shadowed = 0, attempts = 0, solved = 0, nativeHits = 0;
        double nativeSum = 0., nativeSquare = 0., apparentSum = 0.;
        Vector directionSum{0.f,0.f,0.f};
    };
    struct Region {
        std::mutex mutex;
        Key key;
        RegionData data;
    };
    struct LocalTraining {
        std::array<Region,4096> regions;
    };
    std::unique_ptr<LocalTraining> localMnee;

    static size_t RegionIndex(const Key &key) {
        return (std::hash<const void *>{}(key.receiver) ^ (key.tileX * 73856093u) ^
            (key.tileY * 19349663u) ^ (key.tileZ * 83492791u) ^
            (key.front ? 2654435761u : 0u)) % std::tuple_size_v<decltype(LocalTraining::regions)>;
    }

#ifdef HERO_TEST_OPENPGL
    struct OpenPGLProposal {
        const openpgl::cpp::SurfaceSamplingDistribution *field = nullptr;
        Vector axis;
        double radius = 0.;
        float coneMass = 0.f;

        static std::array<double,3> Unit(const Vector &d) {
            const double x = d.x, y = d.y, z = d.z;
            const double k = 1. / std::sqrt(x*x+y*y+z*z);
            return {x*k,y*k,z*k};
        }

        double Shoulder() const { return std::max(1e-8,.002*radius); }
        double Integral(const double shoulder) const {
            return radius - shoulder*std::expm1(-(2.-radius)/shoulder);
        }

        float Pdf(const Vector &dir) const {
            const float pgl = field ? field->PDF({dir.x,dir.y,dir.z}) : 0.f;
            if (coneMass == 0.f)
                return pgl;
            const auto v = Unit(dir);
            const auto a = Unit(axis);
            const double x = v[0]-a[0], y = v[1]-a[1], z = v[2]-a[2];
            const double angular = .5*(x*x+y*y+z*z);
            const double shoulder = Shoulder();
            const double density = angular <= radius ? 1. : std::exp(-(angular-radius)/shoulder);
            const double auxiliary = density/(2.*M_PI*Integral(shoulder));
            return static_cast<float>((1.f-coneMass)*pgl+coneMass*auxiliary);
        }

        Vector Sample(const float u,const float v) const {
            if (u >= coneMass && field) {
                const auto dir = field->Sample({(u-coneMass)/(1.f-coneMass),v});
                return Vector(dir.x,dir.y,dir.z);
            }
            // Solid angle is 2 pi d(1-cos(theta)). Invert the CDF of
            // the flat core and exponential shoulder used by Pdf().
            const auto a = Unit(axis);
            const double shoulder = Shoulder();
            const double sample = Integral(shoulder)*Min(u/coneMass,std::nextafter(1.f,0.f));
            const double alpha = sample <= radius ? sample :
                radius - shoulder*std::log1p(-(sample-radius)/shoulder);
            const double transverse = std::sqrt(alpha*(2.-alpha));
            const double phi = 2.*M_PI*v;
            const std::array<double,3> auxiliary = std::abs(a[0]) > std::abs(a[2]) ?
                std::array<double,3>{-a[1],a[0],0.} : std::array<double,3>{0.,-a[2],a[1]};
            const double k = 1./std::sqrt(auxiliary[0]*auxiliary[0]+auxiliary[1]*auxiliary[1]+auxiliary[2]*auxiliary[2]);
            const double x = auxiliary[0]*k, y = auxiliary[1]*k, z = auxiliary[2]*k;
            const double p = transverse*std::cos(phi), q = transverse*std::sin(phi);
            const double axial = 1.-alpha;
            return Vector(static_cast<float>(axial*a[0]+p*x+q*(a[1]*z-a[2]*y)),
                          static_cast<float>(axial*a[1]+p*y+q*(a[2]*x-a[0]*z)),
                          static_cast<float>(axial*a[2]+p*z+q*(a[0]*y-a[1]*x)));
        }
    };
#endif
    static constexpr std::array<float,3> alphas{.125f,.25f,.5f};
    Point origin;
    float pitch=1.f;
    struct Validation {
        unsigned attempts=0;
        double base=0.,square=0.;
        std::array<double,3> candidate{};
    };
    struct Cell {
        std::mutex mutex;
        Key key;
        Reservoir positives;
        std::optional<Reservoir> active;
        std::array<float,directionsPerCell> widths{};
        Validation validation;
        float alpha=0.f;
    };
    std::array<Cell,2048> cells;
    size_t Index(const Key &key) const {
        return (std::hash<const void *>{}(key.receiver) ^ (key.tileX*73856093u) ^
            (key.tileY*19349663u) ^ (key.tileZ*83492791u) ^ (key.front?2654435761u:0u)) % cells.size();
    }
    static void Fit(Cell &cell) {
        const auto &r=cell.positives;
        Reservoir lobes;
        std::array<Vector,2> centers{r.observations[0].direction,r.observations[0].direction};
        for (unsigned i=1;i<r.count;++i)
            if (Dot(centers[0],r.observations[i].direction)<Dot(centers[0],centers[1]))
                centers[1]=r.observations[i].direction;
        const unsigned k=Dot(centers[0],centers[1])<.99995f?2u:1u;
        std::array<unsigned,directionsPerCell> labels{};
        for (unsigned iteration=0;iteration<3;++iteration) {
            std::array<Vector,2> sum{Vector(0,0,0),Vector(0,0,0)};
            for (unsigned i=0;i<r.count;++i) {
                const auto &v=r.observations[i];
                const unsigned c=k==2 && Dot(centers[1],v.direction)>Dot(centers[0],v.direction);
                labels[i]=c;
                sum[c]+=v.weight*v.direction;
            }
            for (unsigned c=0;c<k;++c)
                if (sum[c].LengthSquared()>0.)
                    centers[c]=Normalize(sum[c]);
        }
        for (unsigned c=0;c<k;++c) {
            float mass=0.f,minCos=1.f;
            for (unsigned i=0;i<r.count;++i) if(labels[i]==c) {
                const auto &v=r.observations[i];
                mass+=v.weight;
                minCos=std::min(minCos,Dot(centers[c],v.direction));
            }
            if (mass>0.f) {
                cell.widths[lobes.count]=std::clamp(1.f-1.6f*(1.f-minCos), .97f,.99998f);
                lobes.Record({centers[c],mass});
            }
        }
        cell.active=lobes;
    }
#ifdef HERO_TEST_OPENPGL
    std::unique_ptr<openpgl::cpp::Device> device;
    std::unique_ptr<openpgl::cpp::Field> field;
    openpgl::cpp::SampleStorage samples;
    std::shared_mutex fieldMutex;
    std::mutex samplesMutex;
    std::atomic<bool> ready{false};
    unsigned pending=0;
#endif
};

}

using namespace std;
using namespace luxrays;
using namespace slg;

// 15tf BEGIN keep the actual SMS contributions apart from native PATH
static std::atomic<unsigned long long> smsIsolatedContributions15tf{0};

struct slg::SMSFilm15tf {
	explicit SMSFilm15tf(const unsigned lightGroups) {
		sms.radiance.Resize(lightGroups);
		sms.directShadowMask = sms.indirectShadowMask = 1.f;
	}

	void AddDirect(const SampleResult &path, const unsigned light, const BSDFEvent event,
			const Spectrum &rgb) {
		sms.firstPathVertex = path.firstPathVertex;
		sms.firstPathVertexEvent = path.firstPathVertexEvent;
		if (!path.firstPathVertex)
			sms.irradiancePathThroughput = path.irradiancePathThroughput;
		sms.AddDirectLight(light, event, Spectrum(1.f), rgb, 1.f);
		contributions += !rgb.Black();
	}

	void AddReflection(const unsigned light, const Spectrum &rgb, const float irradianceFactor) {
		sms.radiance[light] += rgb;
		sms.indirectDiffuseReflect += rgb;
		sms.irradiance += irradianceFactor * rgb;
		contributions += !rgb.Black();
	}

	void Publish(SampleResult &path) const {
		path.radiance = sms.radiance;
		path.emission = Spectrum();
		path.directDiffuseReflect = sms.directDiffuseReflect;
		path.directDiffuseTransmit = sms.directDiffuseTransmit;
		path.directGlossyReflect = sms.directGlossyReflect;
		path.directGlossyTransmit = sms.directGlossyTransmit;
		path.indirectDiffuseReflect = sms.indirectDiffuseReflect;
		path.indirectDiffuseTransmit = sms.indirectDiffuseTransmit;
		path.indirectGlossyReflect = sms.indirectGlossyReflect;
		path.indirectGlossyTransmit = sms.indirectGlossyTransmit;
		path.indirectSpecularReflect = sms.indirectSpecularReflect;
		path.indirectSpecularTransmit = sms.indirectSpecularTransmit;
		path.irradiance = sms.irradiance;
		path.directShadowMask = sms.directShadowMask;
		path.indirectShadowMask = sms.indirectShadowMask;
	}

	SampleResult sms;
	unsigned contributions = 0u;
};

static void AddSMSDirect15tf(SampleResult &sample, SMSFilm15tf *isolated, const unsigned light,
		const BSDFEvent event, const Spectrum &rgb) {
	sample.AddDirectLight(light, event, Spectrum(1.f), rgb, 1.f);
	if (isolated)
		isolated->AddDirect(sample, light, event, rgb);
}

static void AddSMSReflection15tf(SampleResult &sample, SMSFilm15tf *isolated, const unsigned light,
		const Spectrum &rgb, const float irradianceFactor) {
	sample.radiance[light] += rgb;
	sample.indirectDiffuseReflect += rgb;
	sample.irradiance += irradianceFactor * rgb;
	if (isolated)
		isolated->AddReflection(light, rgb, irradianceFactor);
}
// 15tf END keep the actual SMS contributions apart from native PATH



// 15sc BEGIN carry matched HDRI path data into infinite-light MIS
struct slg::SMS15scEnvironmentMis {
	const BSDF *receiver = nullptr;
	double nativePdfW = 0.;
	unsigned cameraInterfaces = 0u, lightInterfaces = 0u;
	bool dispersiveMatte = false, cameraCollapsed = false, glossy2 = false;
	unsigned lightTypes = 0u;
};
// 15sc END carry matched HDRI path data into infinite-light MIS

// 15fl: restrict paired endpoint reconstruction to ordinary flat area emitters.
static unsigned MLHeroTerminalLightGuard15fl(LightSourceConstRef light,const float time) {
    if(light.GetType()!=slg::TYPE_TRIANGLE)return 3u;
    const auto&tl=static_cast<const TriangleLight&>(light);
    if(tl.lightMaterial->GetEmissionFunc() || tl.lightMaterial->GetBumpTexture() ||
            tl.lightMaterial->GetEmittedTheta()!=90.f || light.GetAvgPassThroughTransparency()!=1.f)
        return 3u;
    auto&mesh=tl.sceneObject->GetExtMesh();
    if(mesh.HasNormals()) {
        Transform transform;mesh.GetLocal2World(time,transform);
        const Normal gn=mesh.GetGeometryNormal(transform,tl.triangleIndex);
        for(unsigned i=0;i<3;++i)
            if(Dot(gn,mesh.GetShadeNormal(transform,tl.triangleIndex,i))<1.f-1e-6f)return 6u;
    }
    return 0u;
}


//------------------------------------------------------------------------------
// ML HERO 15ev - CPU PATH parallel packet-throughput diagnostics
//------------------------------------------------------------------------------

#define ML_HERO_PATH_LOG_FILE slg::mlhero15gb::FilePath()

// 15gj: diagnostic master gate for ALL CPU PATH HERO log files.
static std::atomic<bool> mlHeroPathLogEnabled15gj(false);
static inline FILE *MLHeroPathOpenLog15gj(const char *mode) {
    return mlHeroPathLogEnabled15gj.load(std::memory_order_relaxed) ?
        fopen(slg::mlhero15gb::FilePath(), mode) : nullptr;
}
static std::mutex mlHeroPathDebugMutex15ev;
// Called from RoughGlass::Sample only for CPU PATH with Current + Heavy enabled.
void MLHeroPathRoughConsistencyReport15gf(bool fromLight, bool transmit,
        float nc, float nt, float samplePdf, float evalPdf, float pdfFunction,
        float sampleWeight, float evaluateWeight, float cosFixed, float cosSampled) {
    if (!mlHeroPathRoughConsistencyEnabled15gf) return;
    mlHeroPathRoughConsistencyChecks15gf.fetch_add(1ull, std::memory_order_relaxed);
    const unsigned ticket = mlHeroPathRoughConsistencyDetails15gf.fetch_add(1u, std::memory_order_relaxed);
    if (ticket >= 96u) return;
    const float ratio = evaluateWeight != 0.f ? sampleWeight / evaluateWeight : 0.f;
    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f) return;
    fprintf(f, "phase15gf ROUGH_CONSISTENCY engine=PATHCPU ticket=%u side=%s event=%s nc=%.9g nt=%.9g etaInOut=%.9g samplePdf=%.9g evalDirectPdf=%.9g pdfFunction=%.9g sampleWeight=%.9g evalOverPdf=%.9g sampleVsEvalRatio=%.9g cosFixed=%.9g cosSampled=%.9g diagnosticOnly=1\n",
        ticket, fromLight ? "LIGHT" : "EYE", transmit ? "TRANSMIT" : "REFLECT",
        nc, nt, nt != 0.f ? nc / nt : 0.f, samplePdf, evalPdf, pdfFunction,
        sampleWeight, evaluateWeight, ratio, cosFixed, cosSampled);
    fclose(f);
}

static std::atomic<unsigned long long> mlHeroPathEyeSamples15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathPacketSamples15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathQuarterSamples15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathLogDetailBudget15ev(16ull);
static std::atomic<unsigned long long> mlHeroPathCompanionBounceCount15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathScalarBounceCount15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathSpectralReflectBounceCount15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathUnsupportedBounceCount15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathConnectionFallbackCount15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathBounceLogBudget15ev(48ull);
static std::atomic<unsigned long long> mlHeroPathEndpointBudget15ev(96ull);
static std::atomic<unsigned long long> mlHeroPathEndpointDLS15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathEndpointFinite15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathEndpointInfinite15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathEndpointUnsupported15ev(0ull);
static std::atomic<unsigned long long> mlHeroPathMaterialAuditBudget15ev(160ull);
static std::atomic<unsigned long long> mlHeroPathGlossy2AuditBudget15ev(96ull);
static std::atomic<unsigned long long> mlHeroPathGlossy2TransportBudget15ev(96ull);
static std::atomic<unsigned long long> mlHeroPathMetal2BounceBudget15ev(64ull);
static std::atomic<unsigned long long> mlHeroPathMetal2DLSBudget15ev(64ull);
static std::atomic<unsigned long long> mlHeroPathGlassReflectBudget15ev(32ull);
static std::atomic<unsigned long long> mlHeroPathGlassTransmitBudget15ev(32ull);
static std::atomic<unsigned long long> mlHeroPathGlassOrdinal15ev(0ull);

static std::atomic<unsigned long long> mlHeroRoughBounceBudget15ev(64ull);
static std::atomic<unsigned long long> mlHeroRoughDLSBudget15ev(64ull);

// 15fg BEGIN
static thread_local bool mlHeroPathComp15fg = true;
static thread_local bool mlHeroPathDiag15fg = false;
static thread_local bool mlHeroPathNativeSample15fg = false;
static std::atomic<unsigned long long> mlHero15fgPrepared[8], mlHero15fgRejected[8],
    mlHero15fgApplied[8], mlHero15fgDetails[8];
static std::atomic<unsigned long long> mlHero15fgEyeResults(0ull), mlHero15fgEyeNonfinite(0ull),
    mlHero15fgAppliedNonfinite(0ull), mlHero15fgRgbLanes(0ull);
static void MLHeroPathResetTranslucent15fg() {
    for (u_int i = 0u; i < 8u; ++i) {
        mlHero15fgPrepared[i].store(0ull); mlHero15fgRejected[i].store(0ull);
        mlHero15fgApplied[i].store(0ull); mlHero15fgDetails[i].store(0ull);
    }
    mlHero15fgEyeResults.store(0ull); mlHero15fgEyeNonfinite.store(0ull);
    mlHero15fgAppliedNonfinite.store(0ull); mlHero15fgRgbLanes.store(0ull);
}
// 15fg END

static void MLHeroPathResetContinuationDiagnostics15ev(const bool heavy);
static void MLHeroPathLogIllumBasis15ev(FILE *f);

static void MLHeroPathResetDiagnostics15ev(const bool enabled, const int samplingMode,
        const int wavelengthCount, const bool quarterCycling, const bool compensation15fg,
        const bool diagnostics15fg, const bool lightTracing15fg) {
    const bool heavy = mlHeroPathHeavyDiagnostics15gf.load(std::memory_order_relaxed);
    mlHeroPathRoughConsistencyDetails15gf.store(0u, std::memory_order_relaxed);
    mlHeroPathRoughConsistencyChecks15gf.store(0ull, std::memory_order_relaxed);
    mlHeroRoughBounceBudget15ev.store(heavy ? 64ull : 0ull, std::memory_order_relaxed);
    mlHeroRoughDLSBudget15ev.store(heavy ? 64ull : 0ull, std::memory_order_relaxed);
    mlHeroPathEyeSamples15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathPacketSamples15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathQuarterSamples15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathLogDetailBudget15ev.store(heavy ? 16ull : 0ull, std::memory_order_relaxed);
    mlHeroPathCompanionBounceCount15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathScalarBounceCount15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathSpectralReflectBounceCount15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathUnsupportedBounceCount15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathConnectionFallbackCount15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathBounceLogBudget15ev.store(heavy ? 48ull : 0ull, std::memory_order_relaxed);
    mlHeroPathEndpointBudget15ev.store(heavy ? 96ull : 0ull, std::memory_order_relaxed);
    mlHeroPathEndpointDLS15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathEndpointFinite15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathEndpointInfinite15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathEndpointUnsupported15ev.store(0ull, std::memory_order_relaxed);
    mlHeroPathMaterialAuditBudget15ev.store(heavy ? 160ull : 0ull, std::memory_order_relaxed);
    mlHeroPathGlossy2AuditBudget15ev.store(heavy ? 96ull : 0ull, std::memory_order_relaxed);
    mlHeroPathGlossy2TransportBudget15ev.store(heavy ? 96ull : 0ull, std::memory_order_relaxed);
    mlHeroPathMetal2BounceBudget15ev.store(heavy ? 64ull : 0ull, std::memory_order_relaxed);
    mlHeroPathMetal2DLSBudget15ev.store(heavy ? 64ull : 0ull, std::memory_order_relaxed);
    mlHeroPathGlassReflectBudget15ev.store(heavy ? 32ull : 0ull, std::memory_order_relaxed);
    mlHeroPathGlassTransmitBudget15ev.store(heavy ? 32ull : 0ull, std::memory_order_relaxed);
    mlHeroPathGlassOrdinal15ev.store(0ull, std::memory_order_relaxed);
    MLHeroPathResetContinuationDiagnostics15ev(heavy);
// 15fg BEGIN
    MLHeroPathResetTranslucent15fg();
// 15fg END


    mlHeroPathLogEnabled15gj.store(diagnostics15fg || heavy, std::memory_order_relaxed);
    if (!diagnostics15fg && !heavy) return;
    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    if (!slg::mlhero15gb::Begin("PATH", enabled, ML_HERO_BUILD)) return;
    FILE *f = MLHeroPathOpenLog15gj("w");
    if (!f)
        return;

    fprintf(f, "ML HERO %s | Test phase: %s | Feature: %s\n",
            ML_HERO_BUILD, ML_HERO_TEST_PHASE, ML_HERO_FEATURE);
    fprintf(f, "ML HERO phase 15ev CONFIG: engine=PATHCPU heroEnabled=%d samplingMode=%d wavelengthCount=%d quarterCycling=%d\n",
            enabled ? 1 : 0, samplingMode, wavelengthCount, quarterCycling ? 1 : 0);
    fprintf(f, "ML HERO PATH DIAGNOSTICS: current=%u heavy=%u\n",
        diagnostics15fg ? 1u : 0u, heavy ? 1u : 0u);
    fprintf(f, "ML HERO phase 15ev BASELINE: HERO_1_0_lane0_render=1 packetStart=1 companionTransport=PARALLEL_DIAGNOSTIC endpointSpectralAudit=%u endpointCIEReconstruction=ACTIVE legacyWhiteNormalization=DIAGNOSTIC matteSpectralTransport=ACTIVE glossy2SpectralTransport=ACTIVE metal2SpectralTransport=ACTIVE packetReconstruction=VALIDATED_PATHS dispersionPacket=HERO_LANE0_FALLBACK spectralContinuation=ACTIVE collapse=TX_ONLY reconstruction=CIE_ACTIVE_COUNT\n", heavy ? 1u : 0u);
    fprintf(f, "ML HERO phase 15ev NOTE: Scalar Matte BSDF values stay wavelength-independent; chromatic Matte and supported Glossy2 Kd use CLAMP-basis compensation; Glossy2 coating/support stay scalar; unsupported layered cases fall back to HERO-1.0 lane0; CIE radiometric endpoint reconstruction remains active\n");
    if (heavy)
        fprintf(f, "ML HERO phase 15ev AUDIT: Glossy2 decomposition labels COATED/DIFFUSE_FALLBACK; independent GLOSSY2_TRANSPORT budget logs packet validity, actual per-lane helper results, applied factors including RR, and throughput before/after; GLOSSY2=7 METAL2=8; independent METAL2_BOUNCE/DLS budgets=64 each; full lane validation before update; GLASS diagnostic only: 32 REFLECT + 32 TRANSMIT samples with per-lane physics and actual transport status\n");
    fprintf(f, "ML HERO phase 15ev FIX: packetFallbackFlag=SEPARATE_FROM_LEGACY_SPECTRAL_FLAG Metal2=KEEP_SUPPORTED_PACKET RoughGlass=SPECTRAL_CONTINUATION_TX_COLLAPSE GenericSingleWavelength=KEEP_EXISTING_FALLBACK lightTable=MLHERO_380_780_MATCH_BIDIR\n");
    fprintf(f, "ML HERO phase 15ev LIGHT_TABLE: active=MLHERO_380_780 startNm=380 endNm=780 bins=41 mixing=MATCH_BIDIR lambdaClamp720=REMOVED legacyRGBIllumSPD=DIAGNOSTIC_ONLY reflectiveBasis=UNCHANGED\n");
    if (enabled)
        fprintf(f, "ML HERO phase 15ev ROUGHGLASS_CONFIG: spectralContinuation=ACTIVE start=BEFORE_DLS color=MATCH_BIDIR_15DF dispersionCollapse=TRANSMIT_ONLY nonDispersive=PACKET samplePdfOwner=HERO_SHARED rr=ONCE reconstruction=ACTIVE_COUNT noExtraN=1 diagnosticsBudgets=%s\n", heavy ? "64_BOUNCE_64_DLS" : "OFF");
        fprintf(f, "ML HERO phase 15ev GLASS_CONFIG: start=BEFORE_DLS includesNonDispersive=1 color=MATCH_BIDIR_SPECTRAL sharedPdf=ACTUAL_HERO_SAMPLE rr=ONCE collapse=DISPERSIVE_TX_ONLY activeAverage=1/activeCount extraN=0 nativePacketAudit=LEGACY_PARALLEL_TO_ACTIVE_CONTINUATION\n");
// 15fg BEGIN
    fprintf(f, "phase15fg TRANSLUCENT_CONFIG heroEnabled=%u configuredWavelengths=%d compensation=%u diagnostics=%u basis=MATCH_BIDIR15ff_HERO_WHITE stages=packetBounce,packetDLS,continuationBounce,continuationDLS R_lambda_T_lambda_times_1minusR_lambda=1 rr=ONCE helper=BSDF15fe explicitWrapper=1 unitClamp=0_1 grayBypass=EXACT proposalPDF_MIS_UNCHANGED=1 noRGBFit=1 singleConfiguredLane=LEGACY lightTracingEnabled=%u lightTracingTransport=UNCHANGED_LEGACY BIDIR=UNCHANGED15ff GPU_KERNELS=UNCHANGED\n", enabled ? 1u : 0u, wavelengthCount, compensation15fg ? 1u : 0u, diagnostics15fg ? 1u : 0u, lightTracing15fg ? 1u : 0u);
// 15fg END
    if (heavy)
        MLHeroPathLogIllumBasis15ev(f);
    fprintf(f, "------------------------------------------------------------\n");
    fclose(f);
}

static void MLHeroPathLogPacket15ev(const unsigned long long sampleOrdinal,
        const int samplingMode, const int wavelengthCount, const bool quarterActive,
        const unsigned int quarter, const float spectralU, const float packetU0) {
    unsigned long long budget = mlHeroPathLogDetailBudget15ev.load(std::memory_order_relaxed);
    while (budget > 0ull && !mlHeroPathLogDetailBudget15ev.compare_exchange_weak(
            budget, budget - 1ull, std::memory_order_relaxed)) { }
    if (budget == 0ull)
        return;

    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return;

    fprintf(f, "phase15ev packet sample=%llu samplingMode=%d laneCount=%d quarterActive=%d quarter=%u spectralU=%.9g packetU0=%.9g heroLane=0",
            sampleOrdinal, samplingMode, wavelengthCount, quarterActive ? 1 : 0, quarter, spectralU, packetU0);
    for (int lane = 0; lane < wavelengthCount; ++lane)
        fprintf(f, " lane%dLambda=%.9g lane%dWeight=%.9g", lane, GetMLHeroWaveLengthAt((u_int)lane), lane, GetMLHeroSampleWeightAt((u_int)lane));
    fprintf(f, "\n");
    fclose(f);
}

static inline bool MLHeroPathIsScalarSpectrum15ev(const Spectrum &v, const float eps = 1e-6f) {
    const float m = Max(1.f, Max(fabsf(v.c[0]), Max(fabsf(v.c[1]), fabsf(v.c[2]))));
    return (fabsf(v.c[0] - v.c[1]) <= eps * m) && (fabsf(v.c[0] - v.c[2]) <= eps * m);
}

static inline float MLHeroPathRGBReflSample380_780_15ev(const RGBReflSPD &spd, const float lambda) {
    return spd.Sample(Clamp(lambda, 380.f, 719.999f));
}

// 15fg BEGIN
static inline float MLHeroPathTranslucentBasis15fg(const Spectrum &rgb,
        const float lambda) {
    const float r = 0.92828033230552f * rgb.c[0] +
        0.057298551042327f * rgb.c[1] + 0.015214109441961f * rgb.c[2];
    const float g = 0.022022679206621f * rgb.c[0] +
        0.96221704129375f * rgb.c[1] + 0.018368484576659f * rgb.c[2];
    const float b = -0.0043974443528483f * rgb.c[0] -
        0.020504057940599f * rgb.c[1] + 1.0229715165802f * rgb.c[2];
    static const RGBReflSPD red(RGBColor(1.f, 0.f, 0.f));
    static const RGBReflSPD green(RGBColor(0.f, 1.f, 0.f));
    static const RGBReflSPD blue(RGBColor(0.f, 0.f, 1.f));
    return Max(0.f, r * MLHeroPathRGBReflSample380_780_15ev(red, lambda) +
        g * MLHeroPathRGBReflSample380_780_15ev(green, lambda) +
        b * MLHeroPathRGBReflSample380_780_15ev(blue, lambda));
}

static bool MLHeroPathStrictNeutral15fg(const Spectrum &v) {
    return std::isfinite(v.c[0]) && v.c[0] >= 0.f &&
        v.c[0] == v.c[1] && v.c[1] == v.c[2];
}
static float MLHeroPathTranslucentUnit15fg(const Spectrum &rgb,
        const RGBReflSPD *spd, float lambda, bool compensation) {
    if (!spd) return Clamp(rgb.c[0], 0.f, 1.f);
    return Clamp(compensation ? MLHeroPathTranslucentBasis15fg(rgb, lambda) :
        MLHeroPathRGBReflSample380_780_15ev(*spd, lambda), 0.f, 1.f);
}
// All lanes are prepared and validated before any caller's array is changed.
// Native Sample/Evaluate own geometry, event support and proposal PDFs.
static bool MLHeroPathTranslucentLanes15fg(const BSDF &bsdf, const Vector &dir,
        BSDFEvent event, bool sampled, u_int count, float rrProb,
        bool compensation, u_int stage, float factors[8]) {
    if (stage >= 4u || !factors || bsdf.GetMaterialType() != MATTETRANSLUCENT) return false;
    const u_int index = stage * 2u + ((event & TRANSMIT) ? 1u : 0u);
    Spectrum kr, kt; float wrapper = 0.f;
    bool ok = count > 0u && count <= 8u && std::isfinite(rrProb) && rrProb > 0.f &&
        bsdf.GetMLHeroMatteTranslucentFactors15fe(dir, event, sampled, &kr, &kt, &wrapper);
    if (ok) {
        for (u_int j = 0u; j < 3u; ++j)
            ok = ok && std::isfinite(kr.c[j]) && kr.c[j] >= 0.f &&
                std::isfinite(kt.c[j]) && kt.c[j] >= 0.f;
        ok = ok && std::isfinite(wrapper) && wrapper >= 0.f;
        const Spectrum nativeTransmission = kt * (Spectrum(1.f) - kr);
        const bool fullyReflecting = MLHeroPathStrictNeutral15fg(kr) && kr.c[0] == 1.f;
        if (nativeTransmission.Black() && !kt.Black() && !fullyReflecting) ok = false;
    }
    std::unique_ptr<RGBReflSPD> rSPD, tSPD;
    if (ok) {
        if (!MLHeroPathStrictNeutral15fg(kr)) rSPD.reset(new RGBReflSPD(RGBColor(kr.c[0],kr.c[1],kr.c[2])));
        if ((event & TRANSMIT) && !MLHeroPathStrictNeutral15fg(kt)) tSPD.reset(new RGBReflSPD(RGBColor(kt.c[0],kt.c[1],kt.c[2])));
    }
    float pending[8] = {};
    for (u_int lane = 0u; ok && lane < count; ++lane) {
        const float lambda = GetMLHeroWaveLengthAt(lane);
        ok = std::isfinite(lambda) && lambda >= 380.f && lambda <= 780.f;
        if (!ok) break;
        const float r = MLHeroPathTranslucentUnit15fg(kr, rSPD.get(), lambda, compensation);
        const float t = (event & TRANSMIT) ? MLHeroPathTranslucentUnit15fg(kt, tSPD.get(), lambda, compensation) : 0.f;
        pending[lane] = wrapper * ((event & TRANSMIT) ? t * (1.f-r) : r) / rrProb;
        ok = std::isfinite(pending[lane]) && pending[lane] >= 0.f;
    }
    if (ok) for (u_int lane = 0u; lane < count; ++lane) factors[lane] = pending[lane];
    if (mlHeroPathDiag15fg) {
        mlHero15fgPrepared[index].fetch_add(1ull, std::memory_order_relaxed);
        if (!ok) mlHero15fgRejected[index].fetch_add(1ull, std::memory_order_relaxed);
        if (mlHero15fgDetails[index].fetch_add(1ull, std::memory_order_relaxed) < 12ull) {
            std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
            FILE *f=MLHeroPathOpenLog15gj("a");
            if (f) {
                fprintf(f,"phase15fg TRANSLUCENT_FACTORS stage=%u transmit=%u materialID=%u sampled=%u count=%u compensation=%u helperOK=%u wrapper=%.9g rrProb=%.9g Kr=(%.9g,%.9g,%.9g) Kt=(%.9g,%.9g,%.9g) actualApplied=SUMMARY_only",stage,(event&TRANSMIT)?1u:0u,bsdf.GetMaterialID(),sampled?1u:0u,count,compensation?1u:0u,ok?1u:0u,wrapper,rrProb,kr.c[0],kr.c[1],kr.c[2],kt.c[0],kt.c[1],kt.c[2]);
                for(u_int lane=0u;ok&&lane<count;++lane) fprintf(f," lane%uLambda=%.9g lane%uFactor=%.9g",lane,GetMLHeroWaveLengthAt(lane),lane,pending[lane]);
                fprintf(f,"\n"); fclose(f);
            }
        }
    }
    return ok;
}
static void MLHeroPathTranslucentApplied15fg(u_int stage, BSDFEvent event,
        const Spectrum *values, u_int count, bool laneThroughput) {
    if (!mlHeroPathDiag15fg || stage>=4u) return;
    mlHero15fgApplied[stage*2u+((event&TRANSMIT)?1u:0u)].fetch_add(1ull,std::memory_order_relaxed);
    for(u_int lane=0u;values&&lane<count&&lane<8u;++lane) {
        if(values[lane].IsNaN() || values[lane].IsInf()) mlHero15fgAppliedNonfinite.fetch_add(1ull,std::memory_order_relaxed);
        if(laneThroughput && !MLHeroPathStrictNeutral15fg(values[lane])) mlHero15fgRgbLanes.fetch_add(1ull,std::memory_order_relaxed);
    }
}
// 15fg END

// Same measured CLAMP-basis inverse used by the validated BIDIR HERO path.
// Kept local to PATH so HERO OFF and LuxCore's stock RGBReflSPD remain untouched.
static inline float MLHeroPathBasisCompensatedReflectance15ev(const Spectrum &rgb, const float lambda) {
    const float coeffR = 0.81789457798f * rgb.c[0] +
        0.006252348423f * rgb.c[1] + 0.007401828188f * rgb.c[2];
    const float coeffG = 0.02175390534f * rgb.c[0] +
        1.00719189644f * rgb.c[1] + 0.01943249628f * rgb.c[2];
    const float coeffB = -0.000957758341f * rgb.c[0] -
        0.02197206020f * rgb.c[1] + 1.10662686825f * rgb.c[2];

    static const RGBReflSPD redSPD(RGBColor(1.f, 0.f, 0.f));
    static const RGBReflSPD greenSPD(RGBColor(0.f, 1.f, 0.f));
    static const RGBReflSPD blueSPD(RGBColor(0.f, 0.f, 1.f));

    const float raw =
        coeffR * MLHeroPathRGBReflSample380_780_15ev(redSPD, lambda) +
        coeffG * MLHeroPathRGBReflSample380_780_15ev(greenSPD, lambda) +
        coeffB * MLHeroPathRGBReflSample380_780_15ev(blueSPD, lambda);
    return Max(0.f, raw);
}


// 15fx: this wrapper is only for material Kd, never a sampled BSDF multiplier.
static float MLHeroPathKdReflectance15fx(const Spectrum &kdInput,const float lambda) {
    const Spectrum kd=kdInput.Clamp(0.f,1.f);
    if (kd.c[0]==kd.c[1] && kd.c[1]==kd.c[2]) return kd.c[0];
    return MLHeroUnitReflectance15fx(MLHeroPathBasisCompensatedReflectance15ev(kd,lambda));
}

// 15ev: same scalar bypass and compensated chromatic basis as BIDIR 15df.
static float MLHeroPathRoughColor15ev(const Spectrum &value, const float wavelength) {
    if (MLHeroPathIsScalarSpectrum15ev(value))
        return (value.c[0] + value.c[1] + value.c[2]) / 3.f;
    return MLHeroPathBasisCompensatedReflectance15ev(value, wavelength);
}


// 15ev: split a Matte BSDF value into achromatic transport * spectral Kd.
// This mirrors the validated BIDIR Matte semantics without touching stock LuxCore.
static inline bool MLHeroPathMatteLaneMultiplier15ev(const Spectrum &kdInput,
        const Spectrum &bsdfValue, const float lambda, float *laneMultiplier,
        float *fitError = nullptr) {
    // 15ev: match BIDIR's scalar-BSDF bypass. A neutral Matte multiplier
    // is wavelength-independent, including direct-light evaluation and RR.
    // Chromatic Matte continues through the existing compensated Kd fit.
    if (MLHeroPathIsScalarSpectrum15ev(bsdfValue)) {
        *laneMultiplier = (bsdfValue.c[0] + bsdfValue.c[1] + bsdfValue.c[2]) / 3.f;
        if (fitError)
            *fitError = 0.f;
        return true;
    }

    const Spectrum kd = kdInput.Clamp(0.f, 1.f);
    const float denom = kd.c[0] * kd.c[0] + kd.c[1] * kd.c[1] + kd.c[2] * kd.c[2];
    if (denom <= 1e-12f)
        return false;

    const float scalar = (bsdfValue.c[0] * kd.c[0] +
            bsdfValue.c[1] * kd.c[1] + bsdfValue.c[2] * kd.c[2]) / denom;
    const Spectrum recon = kd * scalar;
    const Spectrum residual = bsdfValue - recon;
    const float maxResidual = Max(fabsf(residual.c[0]), Max(fabsf(residual.c[1]), fabsf(residual.c[2])));
    const float maxValue = Max(1e-9f, Max(fabsf(bsdfValue.c[0]), Max(fabsf(bsdfValue.c[1]), fabsf(bsdfValue.c[2]))));
    const float relError = maxResidual / maxValue;
    if (fitError)
        *fitError = relError;

    // Only accept the decomposition when the RGB BSDF really is Kd times one scalar.
    if (relError > 1e-4f)
        return false;

    *laneMultiplier = scalar * MLHeroPathKdReflectance15fx(kd, lambda);
    return true;
}

// 15ev: Glossy2 support terms should remain achromatic while only the diffuse/base Kd
// is spectralized. This mirrors the already validated Bidir decomposition, but keeps
// CPU Path conservative: if any support term or reconstruction residual is chromatic,
// the packet is rejected and the classic lane0 path remains authoritative.
static inline bool MLHeroPathNearScalarGlossy2Support15ev(const Spectrum &v,
        const float relEps = 1e-4f) {
    const float maxAbs = Max(fabsf(v.c[0]), Max(fabsf(v.c[1]), fabsf(v.c[2])));
    const float scale = Max(1e-8f, maxAbs);
    const float spread = Max(fabsf(v.c[0] - v.c[1]),
        Max(fabsf(v.c[0] - v.c[2]), fabsf(v.c[1] - v.c[2])));
    return spread <= relEps * scale;
}

static inline bool MLHeroPathGlossy2LaneMultiplier15ev(const BSDF &bsdf,
        const Vector &sampledDir, const float pdfW, const BSDFEvent event,
        const Spectrum &classicPhysicalValue, const float lambda,
        float *laneMultiplier, float *baseFitError = nullptr) {
    if (!laneMultiplier || (bsdf.GetMaterialType() != GLOSSY2) ||
            !(event & REFLECT) || (event & SPECULAR))
        return false;

    Spectrum kd, ks, schlickS, absorption;
    Spectrum base, coating, combined;
    float wrapper = 1.f;
    const bool ok = bsdf.EvaluateMLHeroGlossy2DebugSampleComponents(
        sampledDir, pdfW, &kd, &ks, &schlickS, &absorption,
        &base, &coating, &wrapper, &combined);

    if (ok) {
        const Spectrum residual = classicPhysicalValue - combined;
        const float classicMax = Max(1e-9f, Max(fabsf(classicPhysicalValue.c[0]),
            Max(fabsf(classicPhysicalValue.c[1]), fabsf(classicPhysicalValue.c[2]))));
        const float residualMean = (residual.c[0] + residual.c[1] + residual.c[2]) / 3.f;
        const Spectrum residualChroma = residual - Spectrum(residualMean);
        const float residualChromaMax = Max(fabsf(residualChroma.c[0]),
            Max(fabsf(residualChroma.c[1]), fabsf(residualChroma.c[2])));
        const bool residualOK = MLHeroPathNearScalarGlossy2Support15ev(residual) ||
            ((residualChromaMax / classicMax) <= 1e-4f);

        const bool scalarSupport =
            MLHeroPathNearScalarGlossy2Support15ev(ks) &&
            MLHeroPathNearScalarGlossy2Support15ev(schlickS) &&
            MLHeroPathNearScalarGlossy2Support15ev(absorption) &&
            MLHeroPathNearScalarGlossy2Support15ev(coating) && residualOK;
        if (!scalarSupport)
            return false;

        kd = kd.Clamp(0.f, 1.f);
        const float kdDenom = kd.c[0] * kd.c[0] + kd.c[1] * kd.c[1] + kd.c[2] * kd.c[2];
        if (kdDenom <= 1e-12f)
            return false;

        const float baseFactor = (base.c[0] * kd.c[0] + base.c[1] * kd.c[1] +
            base.c[2] * kd.c[2]) / kdDenom;
        const Spectrum baseRecon = kd * baseFactor;
        const Spectrum baseError = base - baseRecon;
        const float baseErrMax = Max(fabsf(baseError.c[0]),
            Max(fabsf(baseError.c[1]), fabsf(baseError.c[2])));
        const float baseMax = Max(1e-9f, Max(fabsf(base.c[0]),
            Max(fabsf(base.c[1]), fabsf(base.c[2]))));
        const float relError = baseErrMax / baseMax;
        if (baseFitError)
            *baseFitError = relError;
        if (relError > 1e-4f)
            return false;

        const float coatingScalar = (coating.c[0] + coating.c[1] + coating.c[2]) / 3.f;
        const float kdSpectral = MLHeroPathKdReflectance15fx(kd, lambda);
        *laneMultiplier = coatingScalar + residualMean + baseFactor * kdSpectral;
        return std::isfinite(*laneMultiplier) && (*laneMultiplier >= 0.f);
    }

    // Glossy2 back face: coating is skipped and the material reduces to Kd * scalar.
    if (event & DIFFUSE) {
        const Spectrum kdBack = bsdf.Albedo().Clamp(0.f, 1.f);
        const float kdDenom = kdBack.c[0] * kdBack.c[0] + kdBack.c[1] * kdBack.c[1] +
            kdBack.c[2] * kdBack.c[2];
        if (kdDenom <= 1e-12f)
            return false;
        const float factor = (classicPhysicalValue.c[0] * kdBack.c[0] +
            classicPhysicalValue.c[1] * kdBack.c[1] + classicPhysicalValue.c[2] * kdBack.c[2]) / kdDenom;
        const Spectrum recon = kdBack * factor;
        const Spectrum err = classicPhysicalValue - recon;
        const float errMax = Max(fabsf(err.c[0]), Max(fabsf(err.c[1]), fabsf(err.c[2])));
        const float valueMax = Max(1e-9f, Max(fabsf(classicPhysicalValue.c[0]),
            Max(fabsf(classicPhysicalValue.c[1]), fabsf(classicPhysicalValue.c[2]))));
        const float relError = errMax / valueMax;
        if (baseFitError)
            *baseFitError = relError;
        if (relError > 1e-5f)
            return false;
        *laneMultiplier = factor * MLHeroPathKdReflectance15fx(kdBack, lambda);
        return std::isfinite(*laneMultiplier) && (*laneMultiplier >= 0.f);
    }

    return false;
}

static void MLHeroPathLogGlossy2Decomposition15ev(const u_int depth, const BSDF &bsdf,
        const Vector &sampledDir, const float pdfW, const BSDFEvent event,
        const Spectrum &classicPhysicalValue, const float rrProb) {
    if ((bsdf.GetMaterialType() != GLOSSY2) || !(event & REFLECT) || (event & SPECULAR))
        return;

    unsigned long long budget = mlHeroPathGlossy2AuditBudget15ev.load(std::memory_order_relaxed);
    while (budget > 0ull && !mlHeroPathGlossy2AuditBudget15ev.compare_exchange_weak(
            budget, budget - 1ull, std::memory_order_relaxed)) { }
    if (budget == 0ull)
        return;

    Spectrum kd, ks, schlickS, absorption, base, coating, combined;
    float wrapper = 1.f;
    const bool componentsOK = bsdf.EvaluateMLHeroGlossy2DebugSampleComponents(
        sampledDir, pdfW, &kd, &ks, &schlickS, &absorption,
        &base, &coating, &wrapper, &combined);

    const Spectrum residual = componentsOK ? (classicPhysicalValue - combined) : Spectrum();
    const float residualMean = (residual.c[0] + residual.c[1] + residual.c[2]) / 3.f;
    const Spectrum residualChroma = residual - Spectrum(residualMean);
    const float classicMax = Max(1e-9f, Max(fabsf(classicPhysicalValue.c[0]),
        Max(fabsf(classicPhysicalValue.c[1]), fabsf(classicPhysicalValue.c[2]))));
    const float residualChromaMax = Max(fabsf(residualChroma.c[0]),
        Max(fabsf(residualChroma.c[1]), fabsf(residualChroma.c[2])));

    const bool ksScalar = componentsOK && MLHeroPathNearScalarGlossy2Support15ev(ks);
    const bool schlickScalar = componentsOK && MLHeroPathNearScalarGlossy2Support15ev(schlickS);
    const bool absorptionScalar = componentsOK && MLHeroPathNearScalarGlossy2Support15ev(absorption);
    const bool coatingScalar = componentsOK && MLHeroPathNearScalarGlossy2Support15ev(coating);
    const bool residualScalar = componentsOK && (MLHeroPathNearScalarGlossy2Support15ev(residual) ||
        ((residualChromaMax / classicMax) <= 1e-4f));

    Spectrum kdClamped = kd.Clamp(0.f, 1.f);
    const float kdDenom = kdClamped.c[0] * kdClamped.c[0] + kdClamped.c[1] * kdClamped.c[1] + kdClamped.c[2] * kdClamped.c[2];
    float baseFactor = 0.f;
    float baseFitError = -1.f;
    if (componentsOK && kdDenom > 1e-12f) {
        baseFactor = (base.c[0] * kdClamped.c[0] + base.c[1] * kdClamped.c[1] + base.c[2] * kdClamped.c[2]) / kdDenom;
        const Spectrum baseRecon = kdClamped * baseFactor;
        const Spectrum baseError = base - baseRecon;
        const float baseErrMax = Max(fabsf(baseError.c[0]), Max(fabsf(baseError.c[1]), fabsf(baseError.c[2])));
        const float baseMax = Max(1e-9f, Max(fabsf(base.c[0]), Max(fabsf(base.c[1]), fabsf(base.c[2]))));
        baseFitError = baseErrMax / baseMax;
    }

    float lane0 = 0.f;
    float helperFitError = 0.f;
    const bool accepted = MLHeroPathGlossy2LaneMultiplier15ev(bsdf, sampledDir, pdfW, event,
        classicPhysicalValue, GetMLHeroWaveLengthAt(0), &lane0, &helperFitError);

    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return;
    fprintf(f,
        "phase15ev GLOSSY2_DECOMP depth=%u event=%u rrProb=%.9g componentsOK=%d result=%s branch=%s "
        "kd=(%.9g,%.9g,%.9g) ks=(%.9g,%.9g,%.9g) schlickS=(%.9g,%.9g,%.9g) absorption=(%.9g,%.9g,%.9g) "
        "base=(%.9g,%.9g,%.9g) coating=(%.9g,%.9g,%.9g) combined=(%.9g,%.9g,%.9g) classicPhysical=(%.9g,%.9g,%.9g) "
        "residual=(%.9g,%.9g,%.9g) wrapper=%.9g checks[ks=%d schlick=%d absorption=%d coating=%d residual=%d] "
        "baseFactor=%.9g baseFitError=%.9g helperFitError=%.9g lane0Lambda=%.9g lane0Multiplier=%.9g\n",
        depth, (u_int)event, rrProb, componentsOK ? 1 : 0, accepted ? "ACCEPT" : "REJECT",
        componentsOK ? "COATED" : ((event & DIFFUSE) ? "DIFFUSE_FALLBACK" : "NO_COMPONENTS"),
        kd.c[0], kd.c[1], kd.c[2], ks.c[0], ks.c[1], ks.c[2], schlickS.c[0], schlickS.c[1], schlickS.c[2],
        absorption.c[0], absorption.c[1], absorption.c[2], base.c[0], base.c[1], base.c[2], coating.c[0], coating.c[1], coating.c[2],
        combined.c[0], combined.c[1], combined.c[2], classicPhysicalValue.c[0], classicPhysicalValue.c[1], classicPhysicalValue.c[2],
        residual.c[0], residual.c[1], residual.c[2], wrapper,
        ksScalar ? 1 : 0, schlickScalar ? 1 : 0, absorptionScalar ? 1 : 0, coatingScalar ? 1 : 0, residualScalar ? 1 : 0,
        baseFactor, baseFitError, helperFitError, GetMLHeroWaveLengthAt(0), lane0);
    fclose(f);
}

// Independent budget: floor bounces cannot hide the Glossy2 update.
// Factors and throughputs are captured at the actual transport call site.
static void MLHeroPathLogGlossy2Transport15ev(const u_int depth,
        const BSDFEvent event, const bool validBefore, const bool validAfter,
        const char *mode, const float rrProb, const u_int laneCount,
        const bool helperOK[8], const float appliedFactor[8],
        const Spectrum before[8], const Spectrum after[8]) {
    unsigned long long budget = mlHeroPathGlossy2TransportBudget15ev.load(std::memory_order_relaxed);
    while (budget > 0ull && !mlHeroPathGlossy2TransportBudget15ev.compare_exchange_weak(
            budget, budget - 1ull, std::memory_order_relaxed)) { }
    if (budget == 0ull)
        return;
    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return;
    fprintf(f, "phase15ev GLOSSY2_TRANSPORT depth=%u event=%u packetBefore=%d packetAfter=%d mode=%s factorsApplied=%d rrProb=%.9g laneCount=%u",
        depth, (u_int)event, validBefore ? 1 : 0, validAfter ? 1 : 0,
        mode, (validBefore && validAfter) ? 1 : 0, rrProb, laneCount);
    for (u_int lane = 0; lane < laneCount; ++lane)
        fprintf(f, " lane%uLambda=%.9g lane%uHelperOK=%d lane%uAppliedFactor=%.9g lane%uTPBefore=%.9g lane%uTPAfter=%.9g",
            lane, GetMLHeroWaveLengthAt(lane), lane, helperOK[lane] ? 1 : 0,
            lane, appliedFactor[lane], lane, before[lane].c[0], lane, after[lane].c[0]);
    fprintf(f, "\n");
    fclose(f);
}

// Shared Metal2 BSDF helpers return a monochromatic Spectrum. Reject the
// whole packet before any throughput update if a lane is invalid.
static bool MLHeroPathMetal2Lanes15ev(const BSDF &bsdf, const Vector &dir,
        const bool sampled, const u_int laneCount, const float rrProb,
        bool laneOK[8], float laneValue[8]) {
    bool allOK = laneCount > 0u && laneCount <= 8u &&
        std::isfinite(rrProb) && rrProb > 0.f;
    for (u_int lane = 0; lane < laneCount && lane < 8u; ++lane) {
        Spectrum value;
        const bool ok = sampled ?
            bsdf.EvaluateMLHeroMetal2SampleAtWaveLength(dir, GetMLHeroWaveLengthAt(lane), &value) :
            bsdf.EvaluateMLHeroMetal2AtWaveLength(dir, GetMLHeroWaveLengthAt(lane), &value);
        laneOK[lane] = ok && !value.IsNaN() && !value.IsInf() && !value.IsNeg() &&
            MLHeroPathIsScalarSpectrum15ev(value);
        if (laneOK[lane]) {
            laneValue[lane] = (value.c[0] + value.c[1] + value.c[2]) / 3.f;
            // Sample helper is pre-RR; survival compensation belongs here once.
            if (sampled && rrProb > 0.f)
                laneValue[lane] /= rrProb;
            laneOK[lane] = std::isfinite(laneValue[lane]) && laneValue[lane] >= 0.f;
        }
        allOK = allOK && laneOK[lane];
    }
    return allOK;
}

static void MLHeroPathLogMetal2Audit15ev(const char *kind, const BSDF &bsdf,
        const bool sampled, const bool packetBefore, const bool packetAfter,
        const bool helpersCalled, const bool applied, const char *mode,
        const float rrProb, const u_int laneCount, const bool laneOK[8],
        const float laneValue[8], const Spectrum before[8], const Spectrum after[8]) {
    std::atomic<unsigned long long> &counter = sampled ?
        mlHeroPathMetal2BounceBudget15ev : mlHeroPathMetal2DLSBudget15ev;
    unsigned long long budget = counter.load(std::memory_order_relaxed);
    while (budget > 0ull && !counter.compare_exchange_weak(
            budget, budget - 1ull, std::memory_order_relaxed)) { }
    if (budget == 0ull)
        return;
    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return;
    fprintf(f, "phase15ev METAL2_%s materialID=%u materialType=%u packetBefore=%d packetAfter=%d helpersCalled=%d applied=%d mode=%s rrProb=%.9g laneCount=%u legacySpectralUsed=%d packetFallbackUsed=%d",
        kind, bsdf.GetMaterialID(), (u_int)bsdf.GetMaterialType(),
        packetBefore ? 1 : 0, packetAfter ? 1 : 0, helpersCalled ? 1 : 0,
        applied ? 1 : 0, mode, rrProb, laneCount,
        GetMLDispersionUsed() ? 1 : 0, GetMLHeroPacketFallbackUsed() ? 1 : 0);
    for (u_int lane = 0; lane < laneCount; ++lane) {
        fprintf(f, " lane%uLambda=%.9g lane%uHelperOK=%d lane%uValue=%.9g",
            lane, GetMLHeroWaveLengthAt(lane), lane, laneOK[lane] ? 1 : 0, lane, laneValue[lane]);
        if (sampled)
            fprintf(f, " lane%uTPBefore=%.9g lane%uTPAfter=%.9g",
                lane, before[lane].c[0], lane, after[lane].c[0]);
    }
    fprintf(f, "\n");
    fclose(f);
}

// GLASS diagnostics only: the material's debug helper never replaces the
// sampled transport. Separate reflection/transmission budgets avoid starvation.
static unsigned long long MLHeroPathLogGlassSample15ev(const u_int depth,
        const BSDF &bsdf, const Vector &dir, const BSDFEvent event,
        const float pdfW, const Spectrum &classicSample, const bool packetValid,
        const bool snapshotTaken, const u_int laneCount) {
    if (bsdf.GetMaterialType() != GLASS || !(event & SPECULAR))
        return 0ull;
    std::atomic<unsigned long long> &counter = (event & TRANSMIT) ?
        mlHeroPathGlassTransmitBudget15ev : mlHeroPathGlassReflectBudget15ev;
    unsigned long long budget = counter.load(std::memory_order_relaxed);
    while (budget > 0ull && !counter.compare_exchange_weak(
            budget, budget - 1ull, std::memory_order_relaxed)) { }
    if (budget == 0ull)
        return 0ull;
    const unsigned long long id = mlHeroPathGlassOrdinal15ev.fetch_add(1ull,
        std::memory_order_relaxed) + 1ull;
    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return 0ull;
    fprintf(f, "phase15ev GLASS_SAMPLE id=%llu depth=%u materialID=%u event=%u branch=%s samplePdfW=%.9g packetBefore=%d snapshotBefore=%d dispersionUsed=%d packetFallbackUsed=%d laneCount=%u classicPreRR=(%.9g,%.9g,%.9g) scalar=%d\n",
        id, depth, bsdf.GetMaterialID(), (u_int)event,
        (event & TRANSMIT) ? "TRANSMIT" : "REFLECT", pdfW,
        packetValid ? 1 : 0, snapshotTaken ? 1 : 0, GetMLDispersionUsed() ? 1 : 0,
        GetMLHeroPacketFallbackUsed() ? 1 : 0, laneCount, classicSample.c[0], classicSample.c[1], classicSample.c[2],
        MLHeroPathIsScalarSpectrum15ev(classicSample) ? 1 : 0);
    for (u_int lane = 0; lane < laneCount; ++lane) {
        float exteriorIOR = 0.f, interiorBase = 0.f, interiorLambda = 0.f;
        float fresnel = 0.f, eta = 0.f, eta2 = 0.f, transport = 0.f;
        float delta = 0.f, cosFixed = 0.f, sinI2 = 0.f, sinT2 = 0.f, eventPdf = 0.f;
        bool tir = false;
        Spectrum candidate;
        const bool ok = bsdf.EvaluateMLHeroGlassDebugAtWaveLength(dir, event, pdfW,
            GetMLHeroWaveLengthAt(lane), &exteriorIOR, &interiorBase, &interiorLambda,
            &fresnel, &eta, &eta2, &transport, &delta, &candidate,
            &cosFixed, &sinI2, &sinT2, &tir, &eventPdf);
        fprintf(f, "phase15ev GLASS_LANE id=%llu lane=%u lambda=%.9g helperOK=%d exteriorIOR=%.9g interiorBase=%.9g interiorLambda=%.9g fresnelR=%.9g eta=%.9g eta2=%.9g transport=%.9g directionDelta=%.9g cosFixed=%.9g sinI2=%.9g sinT2=%.9g tir=%d laneEventPdfW=%.9g candidatePreRR=(%.9g,%.9g,%.9g) candidateApplied=0\n",
            id, lane, GetMLHeroWaveLengthAt(lane), ok ? 1 : 0,
            exteriorIOR, interiorBase, interiorLambda, fresnel, eta, eta2,
            transport, delta, cosFixed, sinI2, sinT2, tir ? 1 : 0, eventPdf,
            candidate.c[0], candidate.c[1], candidate.c[2]);
    }
    fclose(f);
    return id;
}

static void MLHeroPathLogGlassTransport15ev(const unsigned long long id,
        const char *mode, const bool packetValid, const bool snapshotTaken,
        const float rrProb, const u_int laneCount, const Spectrum before[8],
        const Spectrum after[8]) {
    if (id == 0ull)
        return;
    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return;
    fprintf(f, "phase15ev GLASS_TRANSPORT id=%llu mode=%s packetAfter=%d snapshotTaken=%d dispersionUsed=%d packetFallbackUsed=%d rrProb=%.9g laneCount=%u",
        id, mode, packetValid ? 1 : 0, snapshotTaken ? 1 : 0,
        GetMLDispersionUsed() ? 1 : 0, GetMLHeroPacketFallbackUsed() ? 1 : 0, rrProb, laneCount);
    for (u_int lane = 0; lane < laneCount; ++lane)
        fprintf(f, " lane%uTPBefore=%.9g lane%uTPAfter=%.9g",
            lane, before[lane].c[0], lane, after[lane].c[0]);
    fprintf(f, "\n");
    fclose(f);
}

static void MLHeroPathLogMaterialAudit15ev(const u_int depth, const BSDF &bsdf,
        const BSDFEvent sampledEvent, const Spectrum &bsdfSample, const float pdfW,
        const float cosSampledDir) {
    // 15ev is intentionally biased toward non-Matte materials so a small log budget
    // cannot be consumed by the large Matte parts of the Lu Yu scene.
    if (bsdf.GetMaterialType() == MATTE)
        return;

    unsigned long long budget = mlHeroPathMaterialAuditBudget15ev.load(std::memory_order_relaxed);
    while (budget > 0ull && !mlHeroPathMaterialAuditBudget15ev.compare_exchange_weak(
            budget, budget - 1ull, std::memory_order_relaxed)) { }
    if (budget == 0ull)
        return;

    const Spectrum albedo = bsdf.Albedo();
    const BSDFEvent eventTypes = bsdf.GetEventTypes();

    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return;

    fprintf(f,
        "phase15ev MATERIAL_AUDIT depth=%u materialID=%u materialType=%u name=\"%s\" "
        "sampledEvent=%u eventTypes=%u flags[R=%u T=%u D=%u G=%u S=%u] glossiness=%.9g "
        "albedo=(%.9g,%.9g,%.9g) bsdfSample=(%.9g,%.9g,%.9g) pdfW=%.9g cos=%.9g\n",
        depth, bsdf.GetMaterialID(), (u_int)bsdf.GetMaterialType(), bsdf.GetMaterialName().c_str(),
        (u_int)sampledEvent, (u_int)eventTypes,
        (sampledEvent & REFLECT) ? 1u : 0u,
        (sampledEvent & TRANSMIT) ? 1u : 0u,
        (sampledEvent & DIFFUSE) ? 1u : 0u,
        (sampledEvent & GLOSSY) ? 1u : 0u,
        (sampledEvent & SPECULAR) ? 1u : 0u,
        bsdf.GetGlossiness(),
        albedo.c[0], albedo.c[1], albedo.c[2],
        bsdfSample.c[0], bsdfSample.c[1], bsdfSample.c[2], pdfW, cosSampledDir);
    fclose(f);
}

static void MLHeroPathLogBounce15ev(const u_int depth, const BSDFEvent event,
        const MaterialType materialType, const char *mode, const bool packetValid,
        const u_int laneCount, const Spectrum laneTp[8]) {
    unsigned long long budget = mlHeroPathBounceLogBudget15ev.load(std::memory_order_relaxed);
    while (budget > 0ull && !mlHeroPathBounceLogBudget15ev.compare_exchange_weak(
            budget, budget - 1ull, std::memory_order_relaxed)) { }
    if (budget == 0ull)
        return;

    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return;

    fprintf(f, "phase15ev bounce depth=%u event=%u materialType=%u mode=%s packetValid=%d laneCount=%u",
            depth, (u_int)event, (u_int)materialType, mode, packetValid ? 1 : 0, laneCount);
    for (u_int lane = 0; lane < laneCount; ++lane)
        fprintf(f, " lane%uTP=%.9g lane%uLambda=%.9g", lane, laneTp[lane].c[0], lane, GetMLHeroWaveLengthAt(lane));
    fprintf(f, "\n");
    fclose(f);
}


//------------------------------------------------------------------------------
// ML HERO 15ev - CIE radiometric spectral endpoint reconstruction
//------------------------------------------------------------------------------

// Exact Smits mixing/interpolation used by BIDIR for the existing ML-HERO
// 380..780 nm illuminant table. Do not extend the stock 380..720 nm SPD by
// holding its last value: all active light endpoints sample this basis.
static float MLHeroPathIllumBasisSample15ev(const RGBColor &s, const float lambda) {
	if ((lambda < mlhero_illumrgb2spect_start) || (lambda > mlhero_illumrgb2spect_end))
		return 0.f;

	const float delta = (mlhero_illumrgb2spect_end - mlhero_illumrgb2spect_start) /
			(mlhero_illumrgb2spect_bins - 1);
	const float pos = (lambda - mlhero_illumrgb2spect_start) / delta;
	u_int i0 = Min((u_int)Floor2UInt(pos), mlhero_illumrgb2spect_bins - 1);
	u_int i1 = Min(i0 + 1, mlhero_illumrgb2spect_bins - 1);
	const float t = Clamp(pos - i0, 0.f, 1.f);

	auto evalBin = [&s](const u_int i) {
		float v = 0.f;
		const float r = s.c[0];
		const float g = s.c[1];
		const float b = s.c[2];

		auto add = [&v, i](const float w, const float *basis) {
			v += w * basis[i];
		};

		if ((r <= g) && (r <= b)) {
			add(r, mlhero_illumrgb2spect_white);
			if (g <= b) {
				add(g - r, mlhero_illumrgb2spect_cyan);
				add(b - g, mlhero_illumrgb2spect_blue);
			} else {
				add(b - r, mlhero_illumrgb2spect_cyan);
				add(g - b, mlhero_illumrgb2spect_green);
			}
		} else if ((g <= r) && (g <= b)) {
			add(g, mlhero_illumrgb2spect_white);
			if (r <= b) {
				add(r - g, mlhero_illumrgb2spect_magenta);
				add(b - r, mlhero_illumrgb2spect_blue);
			} else {
				add(b - g, mlhero_illumrgb2spect_magenta);
				add(r - b, mlhero_illumrgb2spect_red);
			}
		} else {
			add(b, mlhero_illumrgb2spect_white);
			if (r <= g) {
				add(r - b, mlhero_illumrgb2spect_yellow);
				add(g - r, mlhero_illumrgb2spect_green);
			} else {
				add(g - b, mlhero_illumrgb2spect_yellow);
				add(r - g, mlhero_illumrgb2spect_red);
			}
		}

		v *= mlhero_illumrgb2spect_scale;
		return Max(0.f, v);
	};

	const float v0 = evalBin(i0);
	const float v1 = evalBin(i1);
	return Lerp(t, v0, v1);
}

static inline float MLHeroPathRGBIllumSample15ev(const Spectrum &rgb, const float lambda) {
    const RGBColor nonNegative(Max(0.f, rgb.c[0]), Max(0.f, rgb.c[1]), Max(0.f, rgb.c[2]));
    return MLHeroPathIllumBasisSample15ev(nonNegative, lambda);
}

// Header-only audit: no RNG, no film writes, no extra per-path file access.
// The legacy table is evaluated here solely for the A/B diagnostic.
static void MLHeroPathLogIllumBasis15ev(FILE *f) {
    const char *names[] = {"WHITE", "RED", "GREEN", "BLUE", "YELLOW", "CYAN", "MAGENTA"};
    const Spectrum probes[] = {Spectrum(1.f, 1.f, 1.f), Spectrum(1.f, 0.f, 0.f),
        Spectrum(0.f, 1.f, 0.f), Spectrum(0.f, 0.f, 1.f), Spectrum(1.f, 1.f, 0.f),
        Spectrum(0.f, 1.f, 1.f), Spectrum(1.f, 0.f, 1.f)};
    const float wavelengths[] = {380.f, 550.f, 700.f, 720.f, 730.f, 750.f, 780.f};
    for (u_int color = 0u; color < 7u; ++color) {
        const RGBColor rgb(probes[color].c[0], probes[color].c[1], probes[color].c[2]);
        RGBIllumSPD legacy(rgb);
        for (u_int sample = 0u; sample < 7u; ++sample) {
            const float lambda = wavelengths[sample];
            const float active = MLHeroPathRGBIllumSample15ev(probes[color], lambda);
            const float legacyClamped = Max(0.f, legacy.Sample(Clamp(lambda, 380.f, 719.999f)));
            fprintf(f, "phase15ev ILLUM_BASIS_PROBE rgb=%s lambda=%.9g activeSPD=%.9g legacyClampedSPD=%.9g deltaSPD=%.9g table=MLHERO_380_780 appliedToFilm=0\n",
                names[color], lambda, active, legacyClamped, active - legacyClamped);
        }
    }
}


static Spectrum MLHeroPathXYZD65ToFilmRGB(const float x, const float y, const float z) {
    // Linear Rec.709/D65 scene RGB, matching Blender's default OCIO role.
    // Keep signed channels until the per-pixel accumulation is complete.
    return Spectrum( 3.2409699f * x - 1.5373832f * y - 0.4986108f * z,
                    -0.9692436f * x + 1.8759675f * y + 0.0415551f * z,
                     0.0556301f * x - 0.2039770f * y + 1.0569715f * z);
}

// Matching LuxCore SPD::ToXYZ semantics for a uniform HERO Monte Carlo estimate
// over [380,780] nm: (1/N) sum SPD(lambda) * RGB(683 * 400 * CIE_XYZ(lambda)).
static Spectrum MLHeroPathCIEEstimatorColor15ev(const float lambda, const float sampleWeight) {
    if ((lambda < 380.f) || (lambda > 780.f))
        return Spectrum();

    const float ciePos = lambda - (float)CIEstart;
    const u_int i0 = Min((u_int)Floor2UInt(ciePos), nCIE - 1);
    const u_int i1 = Min(i0 + 1u, nCIE - 1);
    const float t = Clamp(ciePos - i0, 0.f, 1.f);

    const float x = Lerp(t, CIE_X[i0], CIE_X[i1]);
    const float y = Lerp(t, CIE_Y[i0], CIE_Y[i1]);
    const float z = Lerp(t, CIE_Z[i0], CIE_Z[i1]);

    return MLHeroPathXYZD65ToFilmRGB(x, y, z) * (683.f * 400.f * sampleWeight);
}

static Spectrum MLHeroPathReconstructEndpoint15ev(const u_int laneCount,
        const float laneScalar[8], const bool supported, Spectrum *rawOut = nullptr,
        Spectrum *whiteOut = nullptr, Spectrum *legacyNormalizedOut = nullptr) {
    Spectrum rawPacketRGB;
    Spectrum whiteResponse;
    Spectrum legacyNormalizedPacketRGB;
    Spectrum ciePacketRGB;

    if (supported && laneCount > 0u) {
        const float invLaneCount = 1.f / (float)laneCount;
        const Spectrum whiteRGB(1.f);
        for (u_int lane = 0; lane < laneCount; ++lane) {
            const float lambda = GetMLHeroWaveLengthAt(lane);

            // 15eb/15ed reconstruction retained only as an A/B diagnostic.
            const Spectrum sampleColor = GetMLHeroSampleColorAt(lane);
            rawPacketRGB += sampleColor * (laneScalar[lane] * invLaneCount);
            const float whiteLane = MLHeroPathRGBIllumSample15ev(whiteRGB, lambda);
            whiteResponse += sampleColor * (whiteLane * invLaneCount);

            // 15ev active film reconstruction: radiometric CIE estimator.
            const Spectrum cieColor = MLHeroPathCIEEstimatorColor15ev(
                lambda, GetMLHeroSampleWeightAt(lane));
            ciePacketRGB += cieColor * (laneScalar[lane] * invLaneCount);
        }

        const float eps = 1e-20f;
        legacyNormalizedPacketRGB.c[0] = (fabsf(whiteResponse.c[0]) > eps) ? rawPacketRGB.c[0] / whiteResponse.c[0] : 0.f;
        legacyNormalizedPacketRGB.c[1] = (fabsf(whiteResponse.c[1]) > eps) ? rawPacketRGB.c[1] / whiteResponse.c[1] : 0.f;
        legacyNormalizedPacketRGB.c[2] = (fabsf(whiteResponse.c[2]) > eps) ? rawPacketRGB.c[2] / whiteResponse.c[2] : 0.f;
    }

    if (rawOut)
        *rawOut = rawPacketRGB;
    if (whiteOut)
        *whiteOut = whiteResponse;
    if (legacyNormalizedOut)
        *legacyNormalizedOut = legacyNormalizedPacketRGB;
    return ciePacketRGB;
}

// Spectral continuation is thread-local and reset per eye path. Logging budgets
// only select log rows. All supported paths use this transport, independently
// of logging. Actual ray directions, PDFs and RR decisions stay with Path.
struct MLHeroPathContinuation15ev {
    bool attempted = false, active = false, valid = false, collapsed = false;
    unsigned long long id = 0ull;
    u_int count = 0u;
    Spectrum tp[8];
    std::vector<Spectrum> cieRadiance;
};
static thread_local MLHeroPathContinuation15ev mlHeroContinuation15ev;
static std::atomic<unsigned long long> mlHeroGlassDetailBudget15ev(64ull);
static std::atomic<unsigned long long> mlHeroContinuationPathBudget15ev(64ull);
static std::atomic<unsigned long long> mlHeroContinuationOrdinal15ev(0ull);
static std::atomic<unsigned long long> mlHeroContinuationRowBudget15ev(512ull);

static void MLHeroPathResetContinuationDiagnostics15ev(const bool heavy) {
    mlHeroGlassDetailBudget15ev.store(heavy ? 64ull : 0ull, std::memory_order_relaxed);
    mlHeroContinuationPathBudget15ev.store(heavy ? 64ull : 0ull, std::memory_order_relaxed);
    mlHeroContinuationOrdinal15ev.store(0ull, std::memory_order_relaxed);
    mlHeroContinuationRowBudget15ev.store(heavy ? 512ull : 0ull, std::memory_order_relaxed);
}

static bool MLHeroPathContinuationClaim15ev(std::atomic<unsigned long long> &counter) {
    unsigned long long n = counter.load(std::memory_order_relaxed);
    while (n > 0ull && !counter.compare_exchange_weak(n, n - 1ull, std::memory_order_relaxed)) { }
    return n > 0ull;
}

static void MLHeroPathContinuationLog15ev(const char *kind, const u_int depth,
        const char *mode, const BSDFEvent event, const float rrProb,
        const float directionDelta, const Spectrum &classic,
        const Spectrum &candidate, const float *factor = nullptr,
        const u_int materialType = 0u, const bool applied = false) {
    const MLHeroPathContinuation15ev &s = mlHeroContinuation15ev;
    if (!s.active || s.id == 0ull || !MLHeroPathContinuationClaim15ev(mlHeroContinuationRowBudget15ev)) return;
    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f) return;
    fprintf(f, "phase15ev HERO_CONTINUATION kind=%s path=%llu depth=%u mode=%s event=%u materialType=%u valid=%d collapsed=%d activeCount=%u rrProb=%.9g maxDirectionDelta=%.9g estimatorScale=1 packetAverage=1/activeCount candidateApplied=%d classicFinalRGB=(%.9g,%.9g,%.9g) candidateCIE=(%.9g,%.9g,%.9g)",
        kind, s.id, depth, mode, (u_int)event, materialType, s.valid ? 1 : 0, s.collapsed ? 1 : 0,
        s.count, rrProb, directionDelta, applied ? 1 : 0, classic.c[0], classic.c[1], classic.c[2],
        candidate.c[0], candidate.c[1], candidate.c[2]);
    for (u_int lane = 0; lane < s.count; ++lane)
        fprintf(f, " lane%uLambda=%.9g lane%uTP=%.9g lane%uFactor=%.9g lane%uSampleWeight=%.9g",
            lane, GetMLHeroWaveLengthAt(lane), lane, s.tp[lane].c[0], lane,
            factor ? factor[lane] : 0.f, lane, GetMLHeroSampleWeightAt(lane));
    fprintf(f, "\n"); fclose(f);
}

static void MLHeroPathContinuationStart15ev(const BSDF &bsdf, const BSDFEvent event,
        const Spectrum &sample, const bool packetValid, const u_int count,
        const Spectrum tp[8], const u_int depth) {
    MLHeroPathContinuation15ev &s = mlHeroContinuation15ev;
    const bool rough = bsdf.GetMaterialType() == ROUGHGLASS;
    const bool glass = bsdf.GetMaterialType() == GLASS;
    if (s.attempted || (!rough && !glass) || sample.Black()) return;
    s.attempted = true;
    s.active = true; s.valid = packetValid && count > 0u && count <= 8u;
    if (MLHeroPathContinuationClaim15ev(mlHeroContinuationPathBudget15ev))
        s.id = mlHeroContinuationOrdinal15ev.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    s.count = count <= 8u ? count : 0u;
    for (u_int lane = 0; lane < s.count; ++lane) s.tp[lane] = tp[lane];
    MLHeroPathContinuationLog15ev("START", depth,
        s.valid ? (rough ? "COPY_PRE_ROUGHGLASS_PACKET" : "COPY_PRE_GLASS_PACKET") : "PRE_GLASS_PACKET_UNSUPPORTED",
        event, 1.f, 0.f, Spectrum(), Spectrum());
}

// Same supported material factors as the existing Path packet. All factors are
// calculated before any spectral throughput update. No scalar mean fallback
// is allowed for rejected chromatic/layered cases.
static bool MLHeroPathContinuationFactors15ev(const BSDF &bsdf, const Vector &dir,
        const BSDFEvent event, const float pdfW, const Spectrum &value,
        const bool sampled, const float rrProb, float factors[8]) {
    const u_int count = mlHeroContinuation15ev.count;
    if (count == 0u || count > 8u || !std::isfinite(rrProb) || rrProb <= 0.f) return false;
// 15fg BEGIN
    if (bsdf.GetMaterialType() == MATTETRANSLUCENT && (!sampled || mlHeroPathNativeSample15fg))
        return MLHeroPathTranslucentLanes15fg(bsdf, dir, event, sampled, count,
            rrProb, mlHeroPathComp15fg, sampled ? 2u : 3u, factors);
// 15fg END
    if (bsdf.GetMaterialType() == METAL2) {
        bool ok[8] = {};
        return MLHeroPathMetal2Lanes15ev(bsdf, dir, sampled, count, rrProb, ok, factors);
    }
    if (bsdf.GetMaterialType() == ROUGHGLASS) {
        if (sampled && (!std::isfinite(pdfW) || pdfW <= 0.f)) return false;
        for (u_int lane = 0; lane < count; ++lane) {
            Spectrum laneValue;
            if (!bsdf.EvaluateMLHeroRoughGlassAtWaveLength(dir, event,
                GetMLHeroWaveLengthAt(lane), &laneValue)) return false;
            factors[lane] = MLHeroPathRoughColor15ev(laneValue, GetMLHeroWaveLengthAt(lane)) /
                ((sampled ? pdfW : 1.f) * rrProb);
            if (!std::isfinite(factors[lane]) || factors[lane] < 0.f) return false;
        }
        return true;
    }
    const bool matte = bsdf.GetMaterialType() == MATTE && (event & DIFFUSE) &&
        (event & REFLECT) && !(event & SPECULAR);
    const bool glossy = bsdf.GetMaterialType() == GLOSSY2 && (event & REFLECT) && !(event & SPECULAR);
    for (u_int lane = 0; lane < count; ++lane) {
        bool ok;
        if (matte) ok = MLHeroPathMatteLaneMultiplier15ev(bsdf.Albedo().Clamp(0.f, 1.f),
            value, GetMLHeroWaveLengthAt(lane), &factors[lane]);
        else if (glossy) ok = MLHeroPathGlossy2LaneMultiplier15ev(bsdf, dir, pdfW,
            event, value, GetMLHeroWaveLengthAt(lane), &factors[lane]);
        else {
            ok = MLHeroPathIsScalarSpectrum15ev(value);
            factors[lane] = (value.c[0] + value.c[1] + value.c[2]) / 3.f;
        }
        factors[lane] /= rrProb;
        if (!ok || !std::isfinite(factors[lane]) || factors[lane] < 0.f) return false;
    }
    return true;
}

static void MLHeroPathContinuationConnection15ev(const Spectrum &connection, const u_int depth) {
    MLHeroPathContinuation15ev &s = mlHeroContinuation15ev;
    if (!s.active || !s.valid) return;
    if (!MLHeroPathIsScalarSpectrum15ev(connection)) {
        s.valid = false;
        MLHeroPathContinuationLog15ev("CONNECTION", depth, "CHROMATIC_CONNECTION_REJECT",
            (BSDFEvent)0, 1.f, 0.f, Spectrum(), Spectrum());
        return;
    }
    const float factor = (connection.c[0] + connection.c[1] + connection.c[2]) / 3.f;
    for (u_int lane = 0; lane < s.count; ++lane) s.tp[lane] *= Spectrum(factor);
}

static void MLHeroPathLogRough15ev(const BSDF &bsdf, const char *kind,
        const BSDFEvent event, const float rrProb, const float factors[8], const bool ok) {
    if (bsdf.GetMaterialType() != ROUGHGLASS) return;
    auto &budget = (kind[0] == 'B') ? mlHeroRoughBounceBudget15ev : mlHeroRoughDLSBudget15ev;
    unsigned long long remaining = budget.load(std::memory_order_relaxed);
    while (remaining && !budget.compare_exchange_weak(remaining, remaining - 1ull,
        std::memory_order_relaxed)) {}
    if (!remaining) return;
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f) return;
    const auto &state = mlHeroContinuation15ev;
    fprintf(f, "phase15ev ROUGHGLASS_%s materialID=%u name=\"%s\" event=%u dispersion=%d valid=%d collapsed=%d activeCount=%u rrProb=%.9g helperOK=%d sampledPdfOwner=HERO_SHARED activeAverage=1/activeCount",
        kind, bsdf.GetMaterialID(), bsdf.GetMaterialName().c_str(), (u_int)event,
        bsdf.HasMLHeroRoughGlassDispersion() ? 1 : 0, state.valid ? 1 : 0,
        state.collapsed ? 1 : 0, state.count, rrProb, ok ? 1 : 0);
    for (u_int lane = 0; lane < state.count; ++lane)
        fprintf(f, " lane%uLambda=%.9g lane%uFactor=%.9g", lane,
            GetMLHeroWaveLengthAt(lane), lane, factors[lane]);
    fprintf(f, "\n"); fclose(f);
}

static void MLHeroPathContinuationBounce15ev(const BSDF &bsdf, const Vector &dir,
        const BSDFEvent event, const float pdfW, const Spectrum &preRR,
        const float rrProb, const u_int depth) {
    MLHeroPathContinuation15ev &s = mlHeroContinuation15ev;
    if (!s.active || !s.valid) return;
    float factors[8] = {};
    float maxDelta = 0.f;
    bool ok = true;
    const char *mode = "MATERIAL_SPECTRAL";
    if (bsdf.GetMaterialType() == ROUGHGLASS) {
        const bool dispersiveTX = (event & TRANSMIT) && bsdf.HasMLHeroRoughGlassDispersion();
        if (dispersiveTX && !s.collapsed) {
            for (u_int lane = 1; lane < s.count; ++lane) s.tp[lane] = Spectrum();
            s.count = 1u; s.collapsed = true;
        }
        if (event & SPECULAR) {
            // The finite-solid-angle helper cannot represent the exact delta lobe.
            // Its native sampled multiplier is safe for a single HERO or a
            // non-dispersive packet; keep the legacy path for dispersive reflection.
            ok = (s.collapsed || !bsdf.HasMLHeroRoughGlassDispersion()) &&
                std::isfinite(rrProb) && rrProb > 0.f;
            if (ok) for (u_int lane = 0; lane < s.count; ++lane) {
                factors[lane] = MLHeroPathRoughColor15ev(preRR, GetMLHeroWaveLengthAt(lane)) / rrProb;
                ok = ok && std::isfinite(factors[lane]) && factors[lane] >= 0.f;
            }
        } else
            ok = MLHeroPathContinuationFactors15ev(bsdf, dir, event, pdfW, preRR, true, rrProb, factors);
        mode = (event & TRANSMIT) ? (s.collapsed ? "ROUGHGLASS_TX_HERO_ONLY" : "ROUGHGLASS_TX_PACKET") :
            (s.collapsed ? "ROUGHGLASS_REFLECT_HERO_ONLY" : "ROUGHGLASS_REFLECT_PACKET");
    } else if (bsdf.GetMaterialType() == GLASS && (event & SPECULAR)) {
        const bool dispersion = bsdf.HasMLHeroGlassDispersion();
        const bool firstCollapse = (event & TRANSMIT) && dispersion && !s.collapsed;
        if (firstCollapse) {
            for (u_int lane = 1; lane < s.count; ++lane) s.tp[lane] = Spectrum();
            s.count = 1u; s.collapsed = true;
        }
        bool allHelpersOK = true;
        for (u_int lane = 0; lane < s.count; ++lane) {
            Spectrum multiplier;
            float delta = 0.f;
            const bool helperOK = bsdf.EvaluateMLHeroGlassSampleAtWaveLength(dir, event, pdfW,
                GetMLHeroWaveLengthAt(lane), &multiplier, &delta);
            allHelpersOK = allHelpersOK && helperOK;
            maxDelta = Max(maxDelta, delta);
            // Native Sample already contains the selected HERO PDF. Only use
            // it at a rejected numerical boundary, keeping wavelength color.
            // 15sy: keep the glass multiplier continuous at neutral RGB.
            factors[lane] = mlhero15sy::SampleGlassColor(helperOK ? multiplier : preRR,
                GetMLHeroWaveLengthAt(lane), MLHeroPathBasisCompensatedReflectance15ev) / rrProb;
            ok = ok && std::isfinite(rrProb) && rrProb > 0.f &&
                std::isfinite(factors[lane]) && factors[lane] >= 0.f;
        }
        mode = (event & REFLECT) ? (s.collapsed ? "GLASS_REFLECT_HERO_ONLY" : "GLASS_REFLECT_PACKET") :
            (s.collapsed ? "GLASS_TX_HERO_ONLY" : "GLASS_TX_PACKET");
        if (MLHeroPathContinuationClaim15ev(mlHeroGlassDetailBudget15ev)) {
            std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
            FILE *f = MLHeroPathOpenLog15gj("a");
            if (f) {
                fprintf(f, "phase15ev GLASS_CONTINUATION materialID=%u name=\"%s\" event=%u dispersion=%u helperOK=%u nativeSampleFallback=%u firstCollapse=%u collapsed=%u activeCount=%u rrProb=%.9g heroDirectionDelta=%.9g heroFactor=%.9g colorTransport=SPECTRAL activeAverage=1/activeCount extraN=0\n",
                    bsdf.GetMaterialID(), bsdf.GetMaterialName().c_str(), (u_int)event,
                    dispersion ? 1u : 0u, allHelpersOK ? 1u : 0u, allHelpersOK ? 0u : 1u,
                    firstCollapse ? 1u : 0u, s.collapsed ? 1u : 0u, s.count, rrProb, maxDelta, factors[0]);
                fclose(f);
            }
        }
    } else {
        ok = MLHeroPathContinuationFactors15ev(bsdf, dir, event, pdfW, preRR, true, rrProb, factors);
        if (bsdf.GetMaterialType() == METAL2) mode = "METAL2_SPECTRAL";
        else if (bsdf.GetMaterialType() == MATTE) mode = "MATTE_SPECTRAL";
        else if (bsdf.GetMaterialType() == GLOSSY2) mode = "GLOSSY2_SPECTRAL";
// 15fg BEGIN
        else if (bsdf.GetMaterialType() == MATTETRANSLUCENT && mlHeroPathNativeSample15fg)
            mode = "MATTETRANSLUCENT_NATIVE_SPECTRAL";
// 15fg END
        else mode = "SCALAR_SHARED";
    }
    if (ok)
        for (u_int lane = 0; lane < s.count; ++lane) s.tp[lane] *= Spectrum(factors[lane]);
    else { s.valid = false; mode = "CONTINUATION_HELPER_REJECT"; }
// 15fg BEGIN
    if (ok && bsdf.GetMaterialType() == MATTETRANSLUCENT && mlHeroPathNativeSample15fg)
        MLHeroPathTranslucentApplied15fg(2u,event,s.tp,s.count,true);
// 15fg END
    MLHeroPathLogRough15ev(bsdf, "BOUNCE", event, rrProb, factors, ok);
    MLHeroPathContinuationLog15ev("BOUNCE", depth, mode, event, rrProb, maxDelta,
        Spectrum(), Spectrum(), factors, (u_int)bsdf.GetMaterialType(), ok);
}

static bool MLHeroPathContinuationEndpoint15ev(const char *kind, const u_int depth,
        Spectrum *applied, const Spectrum &classic, const Spectrum &light, const float scale,
        const Spectrum &connection, const BSDF *bsdf = nullptr,
        const Vector *dir = nullptr, const BSDFEvent event = (BSDFEvent)0,
        const float pdfW = 1.f, const Spectrum &bsdfValue = Spectrum(1.f)) {
    MLHeroPathContinuation15ev &s = mlHeroContinuation15ev;
    if (!s.active || !s.valid || !applied) return false;
    float factors[8] = {1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f};
    const bool supported = MLHeroPathIsScalarSpectrum15ev(connection) &&
        (!bsdf || (dir && MLHeroPathContinuationFactors15ev(*bsdf, *dir, event, pdfW,
            bsdfValue, false, 1.f, factors)));
    float lanes[8] = {};
    if (supported) {
        const float conn = (connection.c[0] + connection.c[1] + connection.c[2]) / 3.f;
        for (u_int lane = 0; lane < s.count; ++lane)
            lanes[lane] = s.tp[lane].c[0] * factors[lane] * scale * conn *
                MLHeroPathRGBIllumSample15ev(light, GetMLHeroWaveLengthAt(lane));
    }
    if (bsdf) MLHeroPathLogRough15ev(*bsdf, "DLS", event, 1.f, factors, supported);
    const Spectrum candidate = MLHeroPathReconstructEndpoint15ev(s.count, lanes, supported);
    // Log the legacy counterfactual alongside the CIE value submitted to film.
    MLHeroPathContinuationLog15ev(kind, depth, supported ? "CIE_ACTIVE" : "ENDPOINT_REJECT",
        event, 1.f, 0.f, classic * GetMLDispersionSampleColor(), candidate, factors,
        bsdf ? (u_int)bsdf->GetMaterialType() : 0u, supported);
    if (supported) *applied = candidate;
    return supported;
}

// Track only CIE contributions actually submitted to this radiance group.
// They stay outside the legacy RGB color operation even after a later fallback.
static void MLHeroPathContinuationRecord15ev(const u_int lightID, const Spectrum &value) {
    std::vector<Spectrum> &cie = mlHeroContinuation15ev.cieRadiance;
    if (cie.size() <= lightID) cie.resize(lightID + 1u);
    cie[lightID] += value;
}

static Spectrum MLHeroPathContinuationSplit15ev(const Spectrum &before,
        const Spectrum &total, const Spectrum &cie, const Spectrum &legacyColor) {
    return before + (total - before - cie) * legacyColor + cie;
}

static bool MLHeroPathTakeEndpointBudget15ev() {
    unsigned long long budget = mlHeroPathEndpointBudget15ev.load(std::memory_order_relaxed);
    while (budget > 0ull && !mlHeroPathEndpointBudget15ev.compare_exchange_weak(
            budget, budget - 1ull, std::memory_order_relaxed)) { }
    return budget > 0ull;
}

static void MLHeroPathLogEndpoint15ev(const char *kind, const Spectrum &classicContribution,
        const u_int laneCount, const float laneScalar[8], const bool supported) {
    if (!MLHeroPathTakeEndpointBudget15ev())
        return;

    Spectrum rawPacketRGB;
    Spectrum whiteResponse;
    Spectrum legacyNormalizedPacketRGB;
    const Spectrum ciePacketRGB = MLHeroPathReconstructEndpoint15ev(
        laneCount, laneScalar, supported, &rawPacketRGB, &whiteResponse, &legacyNormalizedPacketRGB);

    Spectrum ratio;
    const float ratioEps = 1e-12f;
    for (u_int c = 0; c < 3u; ++c)
        ratio.c[c] = (fabsf(classicContribution.c[c]) > ratioEps) ?
            ciePacketRGB.c[c] / classicContribution.c[c] : 0.f;

    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f)
        return;

    fprintf(f, "phase15ev endpoint kind=%s supported=%d laneCount=%u classicRGB=(%.9g,%.9g,%.9g) rawPacketRGB=(%.9g,%.9g,%.9g) whiteResponse=(%.9g,%.9g,%.9g) legacyNormalizedRGB=(%.9g,%.9g,%.9g) ciePacketRGB=(%.9g,%.9g,%.9g) ratio=(%.9g,%.9g,%.9g)",
        kind, supported ? 1 : 0, laneCount,
        classicContribution.c[0], classicContribution.c[1], classicContribution.c[2],
        rawPacketRGB.c[0], rawPacketRGB.c[1], rawPacketRGB.c[2],
        whiteResponse.c[0], whiteResponse.c[1], whiteResponse.c[2],
        legacyNormalizedPacketRGB.c[0], legacyNormalizedPacketRGB.c[1], legacyNormalizedPacketRGB.c[2],
        ciePacketRGB.c[0], ciePacketRGB.c[1], ciePacketRGB.c[2],
        ratio.c[0], ratio.c[1], ratio.c[2]);
    if (supported) {
        for (u_int lane = 0; lane < laneCount; ++lane)
            fprintf(f, " lane%u=%.9g@%.9gnm", lane, laneScalar[lane], GetMLHeroWaveLengthAt(lane));
    }
    fprintf(f, "\n");
    fclose(f);
}

//------------------------------------------------------------------------------
// ML HERO Sampling 2.0 - O1 CPU PATH diagnostic
// 16 wavelength bins; 80% CIE-Y-like photopic importance + 20% uniform floor.
// sampleWeight = p_uniform / p_sampling2, so the existing uniform-normalized
// WaveLength2RGB estimator remains energy-correct.
//------------------------------------------------------------------------------
static float MLHeroSampling2Sample(const float u, float *sampleWeight) {
	static const float binProb[16] = {
		0.0126331286f, 0.0133533552f, 0.0166194938f, 0.0275044480f,
		0.0568548852f, 0.1352293344f, 0.1936849374f, 0.1927480102f,
		0.1493873570f, 0.0880972731f, 0.0418778055f, 0.0203700156f,
		0.0139428652f, 0.0126807265f, 0.0125154610f, 0.0125009033f
	};

	const float uu = Clamp(u, 0.f, 0.99999994f);
	float cdf0 = 0.f;
	for (u_int i = 0; i < 16u; ++i) {
		const float cdf1 = cdf0 + binProb[i];
		if ((uu < cdf1) || (i == 15u)) {
			const float localU = Clamp((uu - cdf0) / binProb[i], 0.f, 0.99999994f);
			*sampleWeight = 1.f / (16.f * binProb[i]);
			return 380.f + (i + localU) * 25.f;
		}
		cdf0 = cdf1;
	}
	*sampleWeight = 1.f;
	return 780.f;
}

//------------------------------------------------------------------------------
// ML HERO Sampling 3.0 - O2 CPU PATH diagnostic
//
// "RGB sensor weighted" here means importance sampled against LuxCore's own
// wavelength-to-RGB output response, not a physical camera sensor model.
// We integrate the current WaveLength2RGB response into 16 x 25 nm bins and
// use an 80% sensor-importance / 20% uniform mixture.
//
// sampleWeight = p_uniform / p_sampling3, preserving the same uniform-spectrum
// estimator used by Sampling 1.0 and keeping the estimator unbiased.
//------------------------------------------------------------------------------
static float MLHeroSampling3Sample(const float u, float *sampleWeight) {
    static const float binProb[16] = {
        0.05676103f, 0.08028577f, 0.08038660f, 0.10020402f,
        0.10460621f, 0.06266096f, 0.07141445f, 0.08194949f,
        0.07852106f, 0.06112917f, 0.04512863f, 0.04199809f,
        0.04186904f, 0.03748120f, 0.03102849f, 0.02457578f
    };

    const float uu = Clamp(u, 0.f, 0.99999994f);
    float cdf0 = 0.f;
    for (u_int i = 0; i < 16u; ++i) {
        const float cdf1 = cdf0 + binProb[i];
        if ((uu < cdf1) || (i == 15u)) {
            const float localU = Clamp((uu - cdf0) / binProb[i], 0.f, 0.99999994f);
            *sampleWeight = 1.f / (16.f * binProb[i]);
            return 380.f + (i + localU) * 25.f;
        }
        cdf0 = cdf1;
    }

    *sampleWeight = 1.f;
    return 780.f;
}


//------------------------------------------------------------------------------
// PathTracer
//------------------------------------------------------------------------------

PathTracerThreadState::PathTracerThreadState(IntersectionDevice *dev,
		const SamplerUPtr& eSampler,
		const SamplerUPtr& lSampler,
		SceneConstRef scn, FilmRef flm,
		const VarianceClamping *varClamping,
		const bool useFilmSplat) : device(dev),
		eyeSampler(eSampler), lightSampler(lSampler), scene(scn), film(flm),
		varianceClamping(varClamping) {
	// Initialize Eye SampleResults
	eyeSampleResults.resize(1);
	PathTracer::InitEyeSampleResults(film, eyeSampleResults, useFilmSplat);

	eyeSampleCount = 0.0;
	// Using 1.0 instead of 0.0 to avoid a division by zero
	lightSampleCount = 1.0;
}

PathTracerThreadState::~PathTracerThreadState() {
}

//------------------------------------------------------------------------------
// PathTracer
//------------------------------------------------------------------------------

const Film::FilmChannels PathTracer::eyeSampleResultsChannels({
	Film::RADIANCE_PER_PIXEL_NORMALIZED, Film::ALPHA, Film::DEPTH,
	Film::POSITION, Film::GEOMETRY_NORMAL, Film::SHADING_NORMAL, Film::MATERIAL_ID,
	Film::DIRECT_DIFFUSE, Film::DIRECT_DIFFUSE_REFLECT, Film::DIRECT_DIFFUSE_TRANSMIT,
	Film::DIRECT_GLOSSY, Film::DIRECT_GLOSSY_REFLECT, Film::DIRECT_GLOSSY_TRANSMIT,
	Film::EMISSION,
	Film::INDIRECT_DIFFUSE, Film::INDIRECT_DIFFUSE_REFLECT, Film::INDIRECT_DIFFUSE_TRANSMIT,
	Film::INDIRECT_GLOSSY, Film::INDIRECT_GLOSSY_REFLECT, Film::INDIRECT_GLOSSY_TRANSMIT,
	Film::INDIRECT_SPECULAR, Film::INDIRECT_SPECULAR_REFLECT, Film::INDIRECT_SPECULAR_TRANSMIT,
	Film::DIRECT_SHADOW_MASK, Film::INDIRECT_SHADOW_MASK, Film::UV, Film::RAYCOUNT,
	Film::IRRADIANCE, Film::OBJECT_ID, Film::SAMPLECOUNT, Film::CONVERGENCE,
	Film::MATERIAL_ID_COLOR, Film::ALBEDO, Film::AVG_SHADING_NORMAL, Film::NOISE
});

const Film::FilmChannels PathTracer::lightSampleResultsChannels({
	Film::RADIANCE_PER_SCREEN_NORMALIZED
}); 

PathTracer::PathTracer() : pixelFilterDistribution(nullptr),
		photonGICache(nullptr), mlHeroEnabled(false), mlHeroRoughGlassFresnelImportanceConfig(false), mlHeroSamplingMode(1), mlHeroWavelengthCount(1), mlHeroQuarterCycling(true), mlHeroGenericReflectanceCompensation(true), mlHeroDiagnostics15fg(false), mlHeroRRGlassEtaExperiment(false), mlHeroRRMaterialExperiment(false), mlHeroRRCPUPath15fz(false) {
	mlHeroMNEEAvailable15rb = false;
	mlHeroMNEEDiagnostic15rb = false;
	mlHeroMNEEEye15rb = true;
	mlHeroMNEEHybridAudit15rb = false;
}

PathTracer::~PathTracer() {
	delete pixelFilterDistribution;
}

// 15fg BEGIN
// 15fh BEGIN diagnostic-only
void PathTracer::ResetMLHeroEstimator15fh() const {
    const bool heavy = mlHeroPathHeavyDiagnostics15gf.load(std::memory_order_relaxed);
    MLHeroReset15fh(mlHeroEnabled && mlHeroWavelengthCount > 1 && (mlHeroDiagnostics15fg || heavy));
    mlHeroPathRRStats15fz=MLHeroPathRRStats15fz();
    mlHeroEyeHybrid15pv=MLHeroEyeHybridStats15pv();
    mlHeroHybridMIS15pw=MLHeroHybridMIS15pw();
    mlHeroHybridPrevious15pw=MLHeroHybridPrevious15pw();
}
// 15fh END
void PathTracer::LogMLHeroMatteTranslucent15fg(const u_int threadIndex) const {
    const bool heavy = mlHeroPathHeavyDiagnostics15gf.load(std::memory_order_relaxed);
    if ((!mlHeroDiagnostics15fg && !heavy) || !mlHeroEnabled) return;
    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
    FILE *f = MLHeroPathOpenLog15gj("a");
    if (!f) return;
    if (!heavy) {
        MLHeroWrite15fh(f, "PATHCPU", threadIndex, false);
        fclose(f);
        return;
    }
    for(u_int i=0u;i<8u;++i)
        fprintf(f,"phase15fg TRANSLUCENT_SUMMARY thread=%u stage=%u transmit=%u preparations=%llu helperRejected=%llu applied=%llu globalCumulativeSnapshot=1 doNotSumSnapshots=1 stageNames=packetBounce,packetDLS,continuationBounce,continuationDLS\n",threadIndex,i/2u,i%2u,mlHero15fgPrepared[i].load(),mlHero15fgRejected[i].load(),mlHero15fgApplied[i].load());
    fprintf(f,"phase15fg TRANSPORT_AUDIT thread=%u eyeResults=%llu eyeNonfinite=%llu appliedNonfinite=%llu nonNeutralOrInvalidAppliedLanes=%llu globalCumulativeSnapshot=1 doNotSumSnapshots=1 onlyNewMaterialStages=1\n",threadIndex,mlHero15fgEyeResults.load(),mlHero15fgEyeNonfinite.load(),mlHero15fgAppliedNonfinite.load(),mlHero15fgRgbLanes.load());
    // 15fh BEGIN diagnostic-only
fprintf(f,"phase15fi DEPTH_CONFIG engine=PATHCPU thread=%u total=%u diffuse=%u glossy=%u specular=%u rrStart=%u rrLimit=%.9g rrCounter=diffusePlusGlossy rrAfterSampledBounce=1 rrSkipSpecularBaseline=1 glassOverrideSee15fzConfig=1 lastVertexTest=nextPossibleEvent lastVertexDLS=firstVertexOnly rendererPhysicsChanged=1\n",threadIndex,maxPathDepth.depth,maxPathDepth.diffuseDepth,maxPathDepth.glossyDepth,maxPathDepth.specularDepth,rrDepth,rrImportanceCap);
fprintf(f,"phase15fm PATH_MIS_CONFIG engine=PATHCPU thread=%u rendererPhysicsChanged=1 nativeBSDFEvalDlsPDF=RAW_DIRECTIONAL rrCompensation=THROUGHPUT_ONLY hybridEnabled=%u hybridRawExperiment=%u bakeBaselineRetained=1 unchangedTransparencyFactor=1 BIDIR_UNCHANGED=1\n",threadIndex,hybridBackForwardEnable?1u:0u,mlHeroHybridMISRawExperiment15px?1u:0u);
fprintf(f,"phase15px PATH_HYBRID_MIS_EXPERIMENT_CONFIG engine=PATHCPU thread=%u configured=%u effective=%u hybrid=%u mode=%s scoped=PATHCPU_HYBRID_EYE_DLS extraSamplerDimensions=0 lightTracingTransportUnchanged=1 hybridEyeGlassRR=%u diagnosticIndependent=1\n",threadIndex,mlHeroHybridMISRawExperiment15px?1u:0u,(mlHeroHybridMISRawExperiment15px&&hybridBackForwardEnable&&mlHeroRRCPUPath15fz)?1u:0u,hybridBackForwardEnable?1u:0u,(mlHeroHybridMISRawExperiment15px&&hybridBackForwardEnable&&mlHeroRRCPUPath15fz)?"RAW_DIRECTIONAL":"BASELINE",(mlHeroRRGlassEtaExperiment&&hybridBackForwardEnable)?1u:0u);
MLHeroWrite15fh(f,"PATHCPU",threadIndex);
    MLHeroPathRRWrite15fz(f,threadIndex,mlHeroRRCPUPath15fz,mlHeroRRGlassEtaExperiment,mlHeroRRMaterialExperiment,hybridBackForwardEnable&&mlHeroRRGlassEtaExperiment);
    MLHeroEyeHybridWrite15pv(f,threadIndex,hybridBackForwardEnable,mlHeroRRGlassEtaExperiment,rrDepth,rrImportanceCap);
    MLHeroMISWrite15pw(f,threadIndex,hybridBackForwardEnable);
    MLHeroPathLightRRWrite15pt(f,"PATHCPU",threadIndex,hybridBackForwardEnable,
        mlHeroRRGlassEtaExperiment,mlHeroRRMaterialExperiment);
    MLHeroPathLightRRWrite15pu(f,"PATHCPU",threadIndex,hybridBackForwardEnable,
        mlHeroRRGlassLightTracingEnable,mlHeroRRGlassLightTracingDepth,
        mlHeroRRGlassLightTracingCap);
// 15fh END
    fclose(f);
}
// 15fg END

// 15rb BEGIN active MNEE prototype and diagnostics
struct slg::MNEE15rbNativeMeshPrefix {
	struct GlassBounce {
		Ray ray;
		RayHit hit;
		Normal geometryNormal;
		float passThrough, eventMass, rr;
	};
	std::array<GlassBounce, 2> glass;
	Ray receiverRay;
	RayHit receiverHit;
	Point receiver;
	Normal receiverSamplingNormal;
	unsigned receiverDepth = 0u;
	float receiverPassThrough = 0.f, receiverPdfW = 0.f, receiverRR = 0.f;
	std::array<double, 8> receiverMatteFactors{};
	unsigned receiverMatteLaneCount = 0;
	bool valid = false, rrInactive = false, filmEligible = false;
	bool cameraHeroOnly = false, lightDispersive = false;
};

namespace {

enum MNEE15rbEstimatorQuantity : unsigned {
	MNEE15RB_EST_DIRECT_PDF_W,
	MNEE15RB_EST_DIRECT_PDF_A,
	MNEE15RB_EST_LIGHT_PICK_PDF,
	MNEE15RB_EST_LIGHT_PDF_A,
	MNEE15RB_EST_RECEIVER_PDF_W,
	MNEE15RB_EST_RAW_GEOMETRY,
	MNEE15RB_EST_ESTIMATOR_FACTOR,
	MNEE15RB_EST_MNEE_EQUIVALENT_PDF_W,
	MNEE15RB_EST_MNEE_OVER_RECEIVER_RATIO,
	MNEE15RB_EST_PROVISIONAL_POWER_MIS_WEIGHT,
	MNEE15RB_EST_RECEIVER_EVAL_Y,
	MNEE15RB_EST_GLASS_TRANSMISSION_Y,
	MNEE15RB_EST_LIGHT_RADIANCE_Y,
	MNEE15RB_EST_INCOMING_RADIANCE_Y,
	MNEE15RB_EST_QUANTITY_COUNT
};

enum MNEE15rbRadianceClass : unsigned {
	MNEE15RB_RADIANCE_LT_1,
	MNEE15RB_RADIANCE_LT_1E3,
	MNEE15RB_RADIANCE_GE_1E3,
	MNEE15RB_RADIANCE_CLASS_COUNT
};

enum MNEE15rbRatioClass : unsigned {
	MNEE15RB_RATIO_LT_1,
	MNEE15RB_RATIO_LT_1E3,
	MNEE15RB_RATIO_GE_1E3,
	MNEE15RB_RATIO_CLASS_COUNT
};

enum MNEE15rbMISWeightBin : unsigned {
	MNEE15RB_MIS_LT_05,
	MNEE15RB_MIS_LT_09,
	MNEE15RB_MIS_LT_099,
	MNEE15RB_MIS_LT_0999,
	MNEE15RB_MIS_LT_09999,
	MNEE15RB_MIS_LT_099999,
	MNEE15RB_MIS_LT_0999999,
	MNEE15RB_MIS_GE_0999999,
	MNEE15RB_MIS_BIN_COUNT
};

enum MNEE15rbGlassBin : unsigned {
	MNEE15RB_GLASS_LT_1, MNEE15RB_GLASS_LT_2, MNEE15RB_GLASS_LT_4,
	MNEE15RB_GLASS_LT_16, MNEE15RB_GLASS_LT_64, MNEE15RB_GLASS_LT_256,
	MNEE15RB_GLASS_GE_256, MNEE15RB_GLASS_BIN_COUNT
};

static const char *const mnee15rbEstimatorQuantityNames[MNEE15RB_EST_QUANTITY_COUNT] = {
	"directPdfW", "directPdfA", "lightPickPdf", "lightPdfA",
	"receiverPdfW", "rawGeometry", "estimatorFactor",
	"mneeEquivalentPdfW", "mneeOverReceiverPdfRatio",
	"provisionalPowerMISWeight", "receiverEvalY", "glassTransmissionY",
	"lightRadianceY", "incomingRadianceY"
};

static constexpr float MNEE15RB_OUTLIER_MIN_Y = 1.f;
static constexpr double MNEE15RB_ESTIMATOR_REL_TOLERANCE = 1.e-6;

struct MNEE15rbSphereReference {
	const char *status = "invalid";
	double radius = 0.;
	double directionLength = 0.;
	double limbMarginOverRadius = 0.;
	double seedRadialErrorOverRadius = 0.;
	double referenceT = 0.;
	double deltaT = 0.;
	double referenceCos = 0.;
	double referenceDirectPdfA = 0.;
	double referenceLightPdfA = 0.;
	float originalLightPdfA = 0.f;
	float originalLightCos = 0.f;
	Vector normal;
	bool nearHit = false;
};

static MNEE15rbSphereReference CheckMNEE15rbSphereEndpoint(const Ray &ray,
		const Point &center, const double radius, const float directPdfW,
		const float lightPickPdf) {
	MNEE15rbSphereReference check;
	check.radius = radius;
	const double dx = ray.d.x, dy = ray.d.y, dz = ray.d.z;
	const double length = std::sqrt(dx * dx + dy * dy + dz * dz);
	check.directionLength = length;
	if (!(radius > 0.) || !std::isfinite(radius) || !(length > 0.) || !std::isfinite(length))
		return check;

	const double cx = static_cast<double>(center.x) - ray.o.x;
	const double cy = static_cast<double>(center.y) - ray.o.y;
	const double cz = static_cast<double>(center.z) - ray.o.z;
	const double projection = (cx * dx + cy * dy + cz * dz) / length;
	// The cross product avoids subtracting squared distances at the silhouette.
	const double px = cy * dz - cz * dy;
	const double py = cz * dx - cx * dz;
	const double pz = cx * dy - cy * dx;
	const double perpendicular = std::sqrt(px * px + py * py + pz * pz) / length;
	const double seedX = ray.maxt * dx - cx;
	const double seedY = ray.maxt * dy - cy;
	const double seedZ = ray.maxt * dz - cz;
	const double seedRadius = std::sqrt(seedX * seedX + seedY * seedY + seedZ * seedZ);
	if (!std::isfinite(projection) || !std::isfinite(perpendicular) || !std::isfinite(seedRadius))
		return check;
	check.seedRadialErrorOverRadius = (seedRadius - radius) / radius;
	check.limbMarginOverRadius = (radius - perpendicular) / radius;
	if (perpendicular > radius) {
		check.status = "ray_miss";
		return check;
	}

	const double halfChord = std::sqrt((radius - perpendicular) * (radius + perpendicular));
	double distance = projection - halfChord;
	// Avoid cancellation when the near root is close to the ray origin.
	const double farDistance = projection + halfChord;
	if (projection > 0. && distance < .5 * projection) {
		const double centerDistance = std::sqrt(cx * cx + cy * cy + cz * cz);
		distance = (centerDistance - radius) * (centerDistance + radius) / farDistance;
	}
	// The seed ray's maxt is the endpoint under test, so it cannot be a bound here.
	check.status = "near_hit";
	check.nearHit = true;
	if (distance <= ray.mint * length) {
		distance = farDistance;
		check.status = "far_hit";
		check.nearHit = false;
	}
	if (distance <= ray.mint * length || !std::isfinite(distance)) {
		check.status = "no_forward_hit";
		check.nearHit = false;
		return check;
	}
	check.referenceT = distance / length;
	check.deltaT = check.referenceT - ray.maxt;
	check.referenceCos = halfChord / radius;
	check.normal = Vector(static_cast<float>((check.referenceT * dx - cx) / radius),
		static_cast<float>((check.referenceT * dy - cy) / radius),
		static_cast<float>((check.referenceT * dz - cz) / radius));
	// Reuse the sampled solid-angle and light-pick PDFs to isolate the
	// geometry of the solid-angle to area conversion.
	check.referenceDirectPdfA = (static_cast<double>(directPdfW) *
		check.referenceCos) / (distance * distance);
	check.referenceLightPdfA = check.referenceDirectPdfA * lightPickPdf;
	return check;
}

struct MNEE15rbSphereEndpointCounters {
	std::atomic<unsigned long long> corrected{0};
	std::atomic<unsigned long long> rejected{0};
	std::atomic<unsigned long long> pdfRaised1000x{0};
};

static MNEE15rbSphereEndpointCounters mnee15rbSphereEndpointCounters;

enum class MNEE15rbLTSupport : unsigned {
	CameraPrefix,
	DepthLimit,
	Receiver,
	Emitter,
	Candidate,
	Count
};

static constexpr const char *mnee15rbLTSupportNames[] = {
	"cameraPrefix", "depthLimit", "receiver", "emitter", "candidate"
};

struct MNEE15rbCoverageCounters {
	std::array<std::atomic<unsigned long long>,
		static_cast<unsigned>(MNEE15rbLTSupport::Count)> ltSupport{};
	std::atomic<unsigned long long> eyePrimary{0};
	std::atomic<unsigned long long> eyeNearlySpecularPrefix{0};
	std::atomic<unsigned long long> eyeOtherPrefix{0};
	std::atomic<unsigned long long> lightReceiverAttempts{0};
	std::atomic<unsigned long long> hybridEyeCandidates{0};
	std::atomic<unsigned long long> lightCameraConnections{0};
};

static std::array<MNEE15rbCoverageCounters, mnee15rb::MAX_VERTICES> mnee15rbCoverage;

static void RecordMNEE15rbEyeCoverage(const unsigned vertexCount, const EyePathInfo &pathInfo) {
	if (vertexCount == 0 || vertexCount > mnee15rb::MAX_VERTICES)
		return;
	auto &counts = mnee15rbCoverage[vertexCount - 1];
	if (pathInfo.depth.depth == 0)
		counts.eyePrimary.fetch_add(1ull, std::memory_order_relaxed);
	else if (pathInfo.IsSpecularPath())
		counts.eyeNearlySpecularPrefix.fetch_add(1ull, std::memory_order_relaxed);
	else
		counts.eyeOtherPrefix.fetch_add(1ull, std::memory_order_relaxed);
}

static void RecordMNEE15rbLTSupport(const mnee15rb::ActiveResult &result,
		const EyePathInfo &pathInfo, const BSDF &receiver, const unsigned maxDepth) {
	const unsigned vertexCount = result.vertexCount;
	if (vertexCount == 0 || vertexCount > mnee15rb::MAX_VERTICES)
		return;

	// The existing MNEE solution audit supplies the valid glass chain.
	// These tests screen for support of a direct camera connection.
	// They do not replay adjoint BSDF sampling or estimate a path PDF.
	MNEE15rbLTSupport outcome = MNEE15rbLTSupport::Candidate;
	if (pathInfo.depth.depth != 0)
		outcome = MNEE15rbLTSupport::CameraPrefix;
	else if (vertexCount >= maxDepth)
		outcome = MNEE15rbLTSupport::DepthLimit;
	else if (receiver.IsVolume() || receiver.IsDelta() ||
			!(result.receiverEvent & REFLECT) || (result.receiverEvent & TRANSMIT))
		outcome = MNEE15rbLTSupport::Receiver;
	else if (!std::isfinite(result.solvedEmissionCos) || !(result.solvedEmissionCos > 0.f))
		outcome = MNEE15rbLTSupport::Emitter;

	auto &counts = mnee15rbCoverage[vertexCount - 1];
	counts.ltSupport[static_cast<unsigned>(outcome)].fetch_add(1ull, std::memory_order_relaxed);
}

static void RecordMNEE15rbLightCoverage(const unsigned glassTransmissions, const BSDF &receiver,
		const bool connected) {
	if (glassTransmissions == 0 || glassTransmissions > mnee15rb::MAX_VERTICES ||
			receiver.IsVolume() || receiver.IsDelta())
		return;
	const BSDFEvent events = receiver.GetEventTypes();
	if (!(events & REFLECT) || (events & TRANSMIT))
		return;
	auto &counts = mnee15rbCoverage[glassTransmissions - 1];
	counts.lightReceiverAttempts.fetch_add(1ull, std::memory_order_relaxed);
	if (connected)
		counts.lightCameraConnections.fetch_add(1ull, std::memory_order_relaxed);
}

struct MNEE15rbOutlier {
	float radianceY = 0.f;
	float rawGeometry = 0.f;
	float lightPdfA = 0.f;
	float estimatorFactor = 0.f;
	float dx1DxLight = 0.f;
	float dhDx = 0.f;
	float receiverEvalY = 0.f;
	float glassTransmissionY = 0.f;
	float lightRadianceY = 0.f;
	double relativeError = 0.;
	float directPdfW = 0.f;
	float directPdfA = 0.f;
	float lightPickPdf = 0.f;
	float lightCos = 0.f;
	float lightDistance = 0.f;
	MNEE15rbSphereReference sphere;
};

struct MNEE15rbEstimatorAudit {
	std::atomic<unsigned long long> contributed{0};
	std::atomic<unsigned long long> receiverCompetitorPositive{0};
	std::array<std::array<std::atomic<unsigned long long>,
		mnee15rb::VALUE_BIN_COUNT>, MNEE15RB_EST_QUANTITY_COUNT> values{};
	std::array<std::atomic<unsigned long long>,
		MNEE15RB_EST_QUANTITY_COUNT> nonFinite{};
	std::array<std::atomic<unsigned long long>,
		MNEE15RB_RADIANCE_CLASS_COUNT * MNEE15RB_RATIO_CLASS_COUNT>
		radianceRatioCorrelation{};
	std::array<std::atomic<unsigned long long>,
		MNEE15RB_MIS_BIN_COUNT> fineMISWeights{};
	std::array<std::atomic<unsigned long long>,
		MNEE15RB_GLASS_BIN_COUNT> fineGlassTransmission{};
	std::array<std::atomic<double>,
		MNEE15RB_RADIANCE_CLASS_COUNT> radianceEnergySum{};
	std::array<std::atomic<float>,
		MNEE15RB_RADIANCE_CLASS_COUNT> radianceMaximum{};
	std::atomic<unsigned long long> estimatorChecked{0};
	std::atomic<unsigned long long> estimatorMismatches{0};
	std::atomic<double> estimatorMaxRelativeError{0.};
	mutable std::mutex outlierMutex;
	std::atomic<float> outlierCutoffY{MNEE15RB_OUTLIER_MIN_Y};
	std::array<MNEE15rbOutlier, 16> outliers{};
};

static std::array<MNEE15rbEstimatorAudit,
	mnee15rb::MAX_VERTICES> mnee15rbEstimatorAudit;

static void ResetMNEE15rbEstimatorAudit() {
	for (auto &entry : mnee15rbEstimatorAudit) {
		entry.contributed.store(0ull, std::memory_order_relaxed);
		entry.receiverCompetitorPositive.store(0ull, std::memory_order_relaxed);
		for (auto &quantity : entry.values)
			for (auto &bin : quantity)
				bin.store(0ull, std::memory_order_relaxed);
		for (auto &count : entry.nonFinite)
			count.store(0ull, std::memory_order_relaxed);
		for (auto &count : entry.radianceRatioCorrelation)
			count.store(0ull, std::memory_order_relaxed);
		for (auto &count : entry.fineMISWeights)
			count.store(0ull, std::memory_order_relaxed);
		for (auto &count : entry.fineGlassTransmission)
			count.store(0ull, std::memory_order_relaxed);
		for (auto &sum : entry.radianceEnergySum)
			sum.store(0., std::memory_order_relaxed);
		for (auto &maximum : entry.radianceMaximum)
			maximum.store(0.f, std::memory_order_relaxed);
		entry.estimatorChecked.store(0ull, std::memory_order_relaxed);
		entry.estimatorMismatches.store(0ull, std::memory_order_relaxed);
		entry.estimatorMaxRelativeError.store(0., std::memory_order_relaxed);
		std::lock_guard<std::mutex> lock(entry.outlierMutex);
		entry.outliers.fill(MNEE15rbOutlier{});
		entry.outlierCutoffY.store(MNEE15RB_OUTLIER_MIN_Y, std::memory_order_relaxed);
	}
}

static unsigned ClassifyMNEE15rbRadiance(const float value) {
	if (value < 1.f)
		return MNEE15RB_RADIANCE_LT_1;
	if (value < 1e3f)
		return MNEE15RB_RADIANCE_LT_1E3;
	return MNEE15RB_RADIANCE_GE_1E3;
}

static unsigned ClassifyMNEE15rbRatio(const float value) {
	if (value < 1.f)
		return MNEE15RB_RATIO_LT_1;
	if (value < 1e3f)
		return MNEE15RB_RATIO_LT_1E3;
	return MNEE15RB_RATIO_GE_1E3;
}

static unsigned ClassifyMNEE15rbMISWeight(const float value) {
	if (value < .5f) return MNEE15RB_MIS_LT_05;
	if (value < .9f) return MNEE15RB_MIS_LT_09;
	if (value < .99f) return MNEE15RB_MIS_LT_099;
	if (value < .999f) return MNEE15RB_MIS_LT_0999;
	if (value < .9999f) return MNEE15RB_MIS_LT_09999;
	if (value < .99999f) return MNEE15RB_MIS_LT_099999;
	if (value < .999999f) return MNEE15RB_MIS_LT_0999999;
	return MNEE15RB_MIS_GE_0999999;
}

static unsigned ClassifyMNEE15rbGlass(const float value) {
	if (value < 1.f) return MNEE15RB_GLASS_LT_1;
	if (value < 2.f) return MNEE15RB_GLASS_LT_2;
	if (value < 4.f) return MNEE15RB_GLASS_LT_4;
	if (value < 16.f) return MNEE15RB_GLASS_LT_16;
	if (value < 64.f) return MNEE15RB_GLASS_LT_64;
	if (value < 256.f) return MNEE15RB_GLASS_LT_256;
	return MNEE15RB_GLASS_GE_256;
}

static constexpr unsigned MNEE15rbSpectralBandCount = 8u;

enum MNEE15rbSpectralOutcome : unsigned {
	MNEE_SPECTRAL_APPLIED, MNEE_SPECTRAL_INDIRECT, MNEE_SPECTRAL_NON_MATTE,
	MNEE_SPECTRAL_TRANSPARENT_PREFIX, MNEE_SPECTRAL_INVALID_WAVELENGTH,
	MNEE_SPECTRAL_CHROMATIC_PREFIX, MNEE_SPECTRAL_INVALID_GLASS,
	MNEE_SPECTRAL_MATTE_FIT, MNEE_SPECTRAL_INVALID_VALUE, MNEE_SPECTRAL_OUTCOME_COUNT
};

static constexpr std::array<const char *, MNEE_SPECTRAL_OUTCOME_COUNT> mnee15rbSpectralOutcomeNames{{
	"applied", "indirectCameraPath", "nonMatteReceiver", "transparentPrefix",
	"invalidWavelengthOrWeight", "chromaticPrefixThroughput", "invalidGlassSpectrum",
	"matteFitRejected", "invalidSpectralValue"
}};

struct MNEE15rbFilmPair {
	std::atomic<unsigned long long> samples{0};
	std::atomic<double> rgbY{0.}, spectralY{0.};
};

enum MNEE15rbPrefixSource : unsigned {
	MNEE_PREFIX_PACKET, MNEE_PREFIX_CONTINUATION, MNEE_PREFIX_COLLAPSED,
	MNEE_PREFIX_LEGACY, MNEE_PREFIX_SOURCE_COUNT
};

static constexpr std::array<const char *, MNEE_PREFIX_SOURCE_COUNT> mnee15rbPrefixSourceNames{{
	"packet", "continuation", "collapsedContinuation", "legacyOrInvalid"
}};

static constexpr unsigned MNEE15rbIndirectDepthBins = 4;

struct MNEE15rbIndirectPrefix {
	std::atomic<unsigned long long> samples{0}, lastReflect{0}, lastTransmit{0},
		lastSpecular{0}, lastGlossy{0}, lastDiffuse{0}, nearlySpecularPrefix{0},
		transmittedPrefix{0}, scalarLane0{0}, matteWithNeutralGlass{0}, bothSupported{0};
	std::atomic<double> lane0Sum{0.}, legacyYSum{0.};
};

struct MNEE15rbSplitProbe {
	unsigned lightGroup = 0, contributions = 0;
	bool completed = false;
	Spectrum mneeRgb, finalRgb, legacyColor;
	std::array<double, 3> observedDelta{};
	double maxCieInsertError = 0., maxPreservedError = 0., tintDifference = 0.;
};

struct MNEE15rbSplitProbePool {
	std::atomic<unsigned> tickets{0};
	std::array<MNEE15rbSplitProbe, 8> probes{};
};

enum MNEE15rbSplitPathClass : unsigned {
	MNEE_SPLIT_DEPTH2_REFLECTION, MNEE_SPLIT_DEEP_COLLAPSED, MNEE_SPLIT_DEEP_PACKET, MNEE_SPLIT_CLASS_COUNT
};
static constexpr std::array<const char *, MNEE_SPLIT_CLASS_COUNT> mnee15rbSplitPathNames{{
	"depth2Reflection", "deepCollapsed", "deepPacketReflection"
}};

struct MNEE15rbFilmRegion {
	const char *name;
	double minX, maxX, minY, maxY;
	std::atomic<unsigned long long> cameraSamples{0}, solverAttempts{0}, converged{0},
		noProgress{0}, contributed{0};
	std::atomic<double> mneeY{0.};
	std::array<MNEE15rbFilmPair, MNEE15rbSpectralBandCount> pairedBands{};
	std::array<std::atomic<unsigned long long>, MNEE_SPECTRAL_OUTCOME_COUNT> spectralOutcomes{};
	std::atomic<unsigned long long> indirectReflectionBeforeSnapshot{0}, indirectReflectionAfterSnapshot{0};
	std::atomic<unsigned long long> indirectDeepCollapsedReflect{0}, indirectDeepCollapsedTransmit{0};
	std::atomic<unsigned long long> indirectDeepPacketReflect{0};
	std::atomic<unsigned long long> tintedGlassApplied{0};
	std::array<MNEE15rbSplitProbePool, mnee15rbSplitPathNames.size()> splitProbePools{};
	std::array<std::array<MNEE15rbIndirectPrefix, MNEE_PREFIX_SOURCE_COUNT>,
		MNEE15rbIndirectDepthBins> indirectPrefixes{};
	mnee15rb::NewtonNoProgressAudit noProgressAudit;
};

// Normalized full-film coordinates, measured from the lower left of the
// side-view test image. Both regions lie on the floor below the plate.
static MNEE15rbFilmRegion mnee15rbFilmRegions[] = {
	{"core", .46, .51, .25, .30},
	{"nearby", .62, .65, .25, .30}
};
static thread_local MNEE15rbFilmRegion *mnee15rbCurrentFilmRegion = nullptr;
static thread_local std::array<MNEE15rbSplitProbe *, mnee15rbSplitPathNames.size()> mnee15rbCurrentSplitProbes{};

static MNEE15rbSplitProbe *ClaimMNEE15rbSplitProbe(const unsigned lightGroup, const MNEE15rbSplitPathClass pathClass) {
	auto *&current = mnee15rbCurrentSplitProbes[pathClass];
	if (!current && mnee15rbCurrentFilmRegion) {
		auto &pool = mnee15rbCurrentFilmRegion->splitProbePools[pathClass];
		unsigned slot = pool.tickets.load(std::memory_order_relaxed);
		while (slot < pool.probes.size() && !pool.tickets.compare_exchange_weak(
				slot, slot + 1u, std::memory_order_relaxed)) {}
		if (slot < pool.probes.size()) {
			current = &pool.probes[slot];
			*current = {};
			current->lightGroup = lightGroup;
		}
	}
	return current && current->lightGroup == lightGroup ? current : nullptr;
}

static void FinishMNEE15rbSplitProbe(MNEE15rbSplitProbe &probe, const Spectrum &before,
		const Spectrum &total, const Spectrum &cie, const Spectrum &legacyColor, const Spectrum &finalRgb) {
	probe.finalRgb = finalRgb;
	probe.legacyColor = legacyColor;
	for (unsigned c = 0; c < 3; ++c) {
		const double mnee = probe.mneeRgb.c[c];
		const double totalWithoutMnee = static_cast<double>(total.c[c]) - mnee;
		const double cieWithoutMnee = static_cast<double>(cie.c[c]) - mnee;
		const double nonMnee = before.c[c] +
			(totalWithoutMnee - before.c[c] - cieWithoutMnee) * legacyColor.c[c] + cieWithoutMnee;
		probe.observedDelta[c] = finalRgb.c[c] - nonMnee;
		probe.maxPreservedError = std::max(probe.maxPreservedError, std::abs(probe.observedDelta[c] - mnee));
		probe.tintDifference = std::max(probe.tintDifference, std::abs(mnee * (legacyColor.c[c] - 1.)));
	}
	probe.completed = true;
}

struct MNEE15rbSpectralProbe {
	float wavelength = 0.f, sampleWeight = 0.f, lightAtLambda = 0.f;
	float throughput = 0.f, receiver = 0.f, glass = 0.f, estimator = 0.f, laneValue = 0.f;
	float receiverFitError = 0.f;
	bool receiverChromatic = false;
	unsigned tintedInterfaces = 0;
	Spectrum lightRgb, receiverRgb, legacyPreFilmRgb, cieLane0Rgb;
};

struct MNEE15rbSpectralBand {
	std::atomic<unsigned> count{0};
	std::array<MNEE15rbSpectralProbe, 2> probes{};
};

static std::array<MNEE15rbSpectralBand, MNEE15rbSpectralBandCount> mnee15rbSpectralBands;

static unsigned MNEE15rbSpectralBandIndex(const float lambda) {
	return std::min(static_cast<unsigned>((lambda - 380.f) / 50.f), MNEE15rbSpectralBandCount - 1u);
}

struct MNEE15rbGlassColorProbe {
	float wavelength = 0.f;
	unsigned vertexCount = 0, tintedInterfaces = 0;
	Spectrum activeGlassRgb;
	std::array<mnee15rb::GlassInterfaceAudit, mnee15rb::MAX_VERTICES> interfaces{};
	std::array<float, mnee15rb::MAX_VERTICES> tintAtLambda{};
};

struct MNEE15rbGlassColorBand {
	std::atomic<unsigned> count{0};
	std::array<MNEE15rbGlassColorProbe, 2> probes{};
};

static std::array<MNEE15rbGlassColorBand,
	2 * mnee15rb::MAX_VERTICES * MNEE15rbSpectralBandCount> mnee15rbGlassColorBands;

static void RecordMNEE15rbGlassColorProbe(const mnee15rb::ActiveResult &result) {
	const float lambda = GetMLHeroWaveLengthAt(0u);
	if (!(lambda >= 380.f && lambda <= 780.f) || !result.vertexCount ||
			result.vertexCount > mnee15rb::MAX_VERTICES)
		return;
	unsigned tintedInterfaces = 0;
	for (unsigned i = 0; i < result.vertexCount; ++i)
		if (!MLHeroPathIsScalarSpectrum15ev(result.glassInterfaces[i].tint))
			++tintedInterfaces;
	const unsigned chainClass = 2 * (result.vertexCount - 1u) + (tintedInterfaces != 0u);
	auto &band = mnee15rbGlassColorBands[chainClass * MNEE15rbSpectralBandCount +
		MNEE15rbSpectralBandIndex(lambda)];
	unsigned slot = band.count.load(std::memory_order_relaxed);
	while (slot < band.probes.size() && !band.count.compare_exchange_weak(
			slot, slot + 1u, std::memory_order_relaxed)) {}
	if (slot >= band.probes.size())
		return;
	auto &probe = band.probes[slot];
	probe.wavelength = lambda;
	probe.vertexCount = result.vertexCount;
	probe.tintedInterfaces = tintedInterfaces;
	probe.activeGlassRgb = result.glassTransmission;
	probe.interfaces = result.glassInterfaces;
	for (unsigned i = 0; i < result.vertexCount; ++i)
		probe.tintAtLambda[i] = MLHeroPathKdReflectance15fx(probe.interfaces[i].tint, lambda);
}

static bool IsMNEE15rbDeepPacketReflection(const EyePathInfo &pathInfo) {
	const auto &continuation = mlHeroContinuation15ev;
	const auto event = pathInfo.lastBSDFEvent;
	return pathInfo.depth.depth >= 4u && (event & SPECULAR) && (event & REFLECT) && !(event & TRANSMIT) &&
		continuation.active && continuation.valid && !continuation.collapsed && continuation.count > 1u;
}

static bool EvaluateMNEE15rbGlassAtWavelength(const mnee15rb::ActiveResult &result,
		const float lambda, float &glassAtLambda, unsigned &tintedInterfaces) {
	if (!result.vertexCount)
		return false;
	tintedInterfaces = 0;
	double product = 1.;
	for (unsigned i = 0; i < result.vertexCount; ++i) {
		const auto &side = result.GlassInterface(i);
		if (side.tint.IsNaN() || side.tint.IsInf() || side.tint.IsNeg() ||
				!std::isfinite(side.transportFactor) || !(side.transportFactor > 0.f))
			return false;
		if (!MLHeroPathIsScalarSpectrum15ev(side.tint))
			++tintedInterfaces;
		const float tint = MLHeroPathKdReflectance15fx(side.tint, lambda);
		if (!std::isfinite(tint) || tint < 0.f || tint > 1.f)
			return false;
		// The spectrally evaluated tint filters the transmitted light at
		// this interface; native branch-selection masses are not factors.
		product *= static_cast<double>(tint) * side.transportFactor;
	}
	glassAtLambda = tintedInterfaces ? static_cast<float>(product) : result.glassTransmission.c[0];
	return std::isfinite(glassAtLambda) && glassAtLambda >= 0.f;
}

static MNEE15rbSpectralOutcome EvaluateMNEE15rbSpectralFilm(const mnee15rb::ActiveResult &result,
		const BSDF &receiver, const EyePathInfo &pathInfo, const bool firstPathVertex,
		const bool afterDispersionSnapshot, const Spectrum &pathThroughput,
		const Spectrum &lightRgb, Spectrum &filmRgb, unsigned &tintedInterfaces,
		const bool recordProbe) {
	const Spectrum *spectralThroughput = &pathThroughput;
	if (!firstPathVertex) {
		const auto &continuation = mlHeroContinuation15ev;
		const auto event = pathInfo.lastBSDFEvent;
		const bool reflected = (event & REFLECT) != 0;
		const bool transmitted = (event & TRANSMIT) != 0;
		const bool depth2Reflection = pathInfo.depth.depth == 2u && reflected && !transmitted;
		const bool deepCollapsed = pathInfo.depth.depth >= 4u && afterDispersionSnapshot &&
			continuation.collapsed && continuation.count == 1u && (reflected != transmitted);
		const bool deepPacketReflection = afterDispersionSnapshot && IsMNEE15rbDeepPacketReflection(pathInfo);
		if (!(event & SPECULAR) || !continuation.active || !continuation.valid || !continuation.count ||
				!(depth2Reflection || deepCollapsed || deepPacketReflection))
			return MNEE_SPECTRAL_INDIRECT;
		// The manifold was solved at the first packet wavelength. Use
		// the continuation throughput of that wavelength alone.
		spectralThroughput = &continuation.tp[0];
	}
	// 15sv BEGIN evaluate the solved Metal2 connection on the Hero wavelength
	const bool metal2 = receiver.GetMaterialType() == METAL2;
	if (receiver.GetMaterialType() != MATTE && !metal2)
		return MNEE_SPECTRAL_NON_MATTE;
	// 15sv END evaluate the solved Metal2 connection on the Hero wavelength
	if (receiver.hitPoint.throughShadowTransparency)
		return MNEE_SPECTRAL_TRANSPARENT_PREFIX;
	const float lambda = GetMLHeroWaveLengthAt(0u);
	const float sampleWeight = GetMLHeroSampleWeightAt(0u);
	if (!(lambda >= 380.f && lambda <= 780.f) || !std::isfinite(sampleWeight) || !(sampleWeight > 0.f))
		return MNEE_SPECTRAL_INVALID_WAVELENGTH;
	if (spectralThroughput->IsNaN() || spectralThroughput->IsInf() ||
			spectralThroughput->IsNeg() || !MLHeroPathIsScalarSpectrum15ev(*spectralThroughput))
		return MNEE_SPECTRAL_CHROMATIC_PREFIX;
	float glassAtLambda = 0.f;
	if (!EvaluateMNEE15rbGlassAtWavelength(result, lambda, glassAtLambda, tintedInterfaces))
		return MNEE_SPECTRAL_INVALID_GLASS;

	const bool receiverChromatic = !MLHeroPathIsScalarSpectrum15ev(result.receiverEval);
	float receiverAtLambda = result.receiverEval.c[0], receiverFitError = 0.f;
	// 15sv BEGIN use the same conductor evaluation as PATH direct lighting
	if (metal2) {
		bool laneOK[8] = {};
		float factors[8] = {};
		if (result.receiverEvent != (GLOSSY | REFLECT) ||
				!MLHeroPathMetal2Lanes15ev(receiver, result.receiverDirection, false, 1u, 1.f, laneOK, factors))
			return MNEE_SPECTRAL_INVALID_VALUE;
		receiverAtLambda = factors[0];
	} else if (receiverChromatic && !MLHeroPathMatteLaneMultiplier15ev(receiver.Albedo(),
			result.receiverEval, lambda, &receiverAtLambda, &receiverFitError))
		return MNEE_SPECTRAL_MATTE_FIT;
	// 15sv END use the same conductor evaluation as PATH direct lighting
	const float lightAtLambda = MLHeroPathRGBIllumSample15ev(lightRgb, lambda);
	const float laneValue = spectralThroughput->c[0] * receiverAtLambda *
		glassAtLambda * result.estimatorFactor * lightAtLambda;
	if (!std::isfinite(laneValue) || laneValue < 0.f)
		return MNEE_SPECTRAL_INVALID_VALUE;
	// MNEE solved only lane zero. Its CIE contribution has unit lane
	// multiplicity, independent of the configured HERO packet width.
	const Spectrum cie = MLHeroPathCIEEstimatorColor15ev(lambda, sampleWeight) * laneValue;
	if (cie.IsNaN() || cie.IsInf())
		return MNEE_SPECTRAL_INVALID_VALUE;
	filmRgb = cie;
	if (!recordProbe)
		return MNEE_SPECTRAL_APPLIED;

	const unsigned bandIndex = MNEE15rbSpectralBandIndex(lambda);
	auto &band = mnee15rbSpectralBands[bandIndex];
	unsigned slot = band.count.load(std::memory_order_relaxed);
	while (slot < band.probes.size() && !band.count.compare_exchange_weak(
			slot, slot + 1u, std::memory_order_relaxed)) {}
	if (slot >= band.probes.size())
		return MNEE_SPECTRAL_APPLIED;

	auto &probe = band.probes[slot];
	probe.wavelength = lambda;
	probe.sampleWeight = sampleWeight;
	probe.lightRgb = lightRgb;
	probe.lightAtLambda = lightAtLambda;
	probe.throughput = spectralThroughput->c[0];
	probe.receiver = receiverAtLambda;
	probe.receiverRgb = result.receiverEval;
	probe.receiverChromatic = receiverChromatic;
	probe.receiverFitError = receiverFitError;
	probe.glass = glassAtLambda;
	probe.tintedInterfaces = tintedInterfaces;
	probe.estimator = result.estimatorFactor;
	probe.laneValue = laneValue;
	probe.legacyPreFilmRgb = pathThroughput * result.incomingRadiance;
	probe.cieLane0Rgb = cie;
	return MNEE_SPECTRAL_APPLIED;
}

static void AtomicAddMNEE15rb(std::atomic<double> &target, const double value) {
	double observed = target.load(std::memory_order_relaxed);
	while (!target.compare_exchange_weak(observed, observed + value,
			std::memory_order_relaxed, std::memory_order_relaxed)) {
	}
}

static void RecordMNEE15rbIndirectPrefix(MNEE15rbFilmRegion &region, const EyePathInfo &pathInfo,
		const BSDF &receiver, const mnee15rb::ActiveResult &result,
		const Spectrum *packetThroughput, const unsigned packetCount, const bool packetValid,
		const float legacyY) {
	const auto &continuation = mlHeroContinuation15ev;
	MNEE15rbPrefixSource source = MNEE_PREFIX_LEGACY;
	const Spectrum *lane0 = nullptr;
	if (continuation.active) {
		if (continuation.valid && continuation.count > 0) {
			source = continuation.collapsed ? MNEE_PREFIX_COLLAPSED : MNEE_PREFIX_CONTINUATION;
			lane0 = &continuation.tp[0];
		}
	} else if (packetValid && packetThroughput && packetCount > 0) {
		source = MNEE_PREFIX_PACKET;
		lane0 = &packetThroughput[0];
	}

	const unsigned depthIndex = std::min(std::max(pathInfo.depth.depth, 1u), MNEE15rbIndirectDepthBins) - 1u;
	auto &entry = region.indirectPrefixes[depthIndex][source];
	entry.samples.fetch_add(1, std::memory_order_relaxed);
	const auto last = pathInfo.lastBSDFEvent;
	const auto countIf = [](std::atomic<unsigned long long> &counter, const bool condition) {
		if (condition)
			counter.fetch_add(1, std::memory_order_relaxed);
	};
	countIf(entry.lastReflect, last & REFLECT);
	countIf(entry.lastTransmit, last & TRANSMIT);
	countIf(entry.lastSpecular, last & SPECULAR);
	countIf(entry.lastGlossy, last & GLOSSY);
	countIf(entry.lastDiffuse, last & DIFFUSE);
	countIf(entry.nearlySpecularPrefix, pathInfo.IsSpecularPath());
	countIf(entry.transmittedPrefix, pathInfo.isTransmittedPath);
	const bool scalarLane0 = lane0 && !lane0->IsNaN() && !lane0->IsInf() &&
		!lane0->IsNeg() && MLHeroPathIsScalarSpectrum15ev(*lane0);
	const bool matteWithNeutralGlass = receiver.GetMaterialType() == MATTE &&
		!receiver.hitPoint.throughShadowTransparency &&
		MLHeroPathIsScalarSpectrum15ev(result.glassTransmission);
	countIf(entry.scalarLane0, scalarLane0);
	countIf(entry.matteWithNeutralGlass, matteWithNeutralGlass);
	countIf(entry.bothSupported, scalarLane0 && matteWithNeutralGlass);
	if (scalarLane0)
		AtomicAddMNEE15rb(entry.lane0Sum, lane0->c[0]);
	if (std::isfinite(legacyY))
		AtomicAddMNEE15rb(entry.legacyYSum, legacyY);
}

template <typename T>
static void AtomicMaxMNEE15rb(std::atomic<T> &target, const T value) {
	T observed = target.load(std::memory_order_relaxed);
	while (observed < value && !target.compare_exchange_weak(observed, value,
			std::memory_order_relaxed, std::memory_order_relaxed)) {
	}
}

struct MNEE15rbTriangleEndpointAudit {
	static constexpr unsigned poolBudget = 32;
	static constexpr unsigned poolCount = 2;
	static constexpr unsigned sampleBudget = poolBudget * poolCount;
	static constexpr float strictThreshold = 1.e-5f;

	enum SolveOutcome {
		NOT_RUN, UNSUPPORTED_RECEIVER, SEED_FAILED, NEWTON_FAILED,
		EMISSION_REJECTED, TRANSFER_FAILED, TRANSPORT_FAILED, SOLVED, SOLVE_OUTCOME_COUNT
	};
	enum PdfOutcome { PDF_NOT_TESTED, PDF_INDIRECT, PDF_NON_MATTE, PDF_TRANSPARENT_PREFIX,
		PDF_DEPTH_LIMIT, PDF_GLASS_COUNT, PDF_GLASS_MESH, PDF_REQUIRES_RR, PDF_INVALID, PDF_COMPARED };
	enum ConeOutcome { CONE_NOT_TESTED, CONE_UNSUPPORTED_OPTICS, CONE_DISJOINT, CONE_NOT_EXCLUDED };

	struct RefractionCones {
		ConeOutcome outcome = CONE_NOT_TESTED;
		double entryEta = 0., exitEta = 0.;
		double axisAngle = 0., entryLimit = 0., exitLimit = 0., gap = 0.;
	};

	struct SeedInterface {
		unsigned meshIndex = 0, triangleIndex = 0;
		Point point;
		Vector normal;
	};

	// 15rc BEGIN dispersion probe data
	struct DispersionProbe {
		const char *status = nullptr;
		float wavelength = 0.f, eta = 0.f, residual = 0.f, geometry = 0.f, transmission = 0.f;
		double snellGeometry = 0.;
		Point entry, exit;
	};

	// 15rc END dispersion probe data
	struct Connection {
		SolveOutcome outcome = NOT_RUN;
		// 15rc BEGIN dispersion results
		std::array<DispersionProbe, 2> dispersion;
		// 15rc END dispersion results
		mnee15rb::Result solver, strictSolver;
		unsigned meshIndex = 0, triangleIndex = 0;
		Point receiver, endpoint;
		Normal receiverNormal;
		std::array<SeedInterface, 2> seedInterfaces{};
		RefractionCones refractionCones;
		mnee15rb::NewtonTerminalProjection terminalProjection;
		float wavelength = 0.f, seedCos = 0.f, solvedCos = 0.f;
		float dx1DxLight = 0.f, dhDx = 0.f, geometry = 0.f;
		float strictGeometry = 0.f;
		Spectrum transmission;
		double differenceStep = 0., numericalGeometry = 0., halfStepGeometry = 0.;
		PdfOutcome pdfOutcome = PDF_NOT_TESTED;
		float receiverPdfW = 0.f;
		std::array<float, 2> nativeGlassMass{};
		double nativePdfA = 0., meshPdfA = 0., nativePowerWeight = 0., meshPowerWeight = 0.;
	};

	struct Sample {
		unsigned meshIndex = 0, triangleIndex = 0;
		Point endpoint;
		Normal normal;
		double pdfW = 0., lightPickPdf = 0., pdfA = 0., expectedPdfA = 0.;
		bool valid = false;
	};

	std::array<std::atomic<unsigned>, poolCount> inspected{};
	std::atomic<unsigned> unsupportedEmission{0}, invalid{0}, pdfMismatches{0};
	std::atomic<double> maxPdfRelativeError{0.}, maxShadowEndpointOffset{0.};
	std::array<Sample, poolCount> firstSamples{};
	std::array<Connection, sampleBudget> connections{};

	void Reset() {
		for (auto &pool : inspected)
			pool.store(0, std::memory_order_relaxed);
		unsupportedEmission.store(0, std::memory_order_relaxed);
		invalid.store(0, std::memory_order_relaxed);
		pdfMismatches.store(0, std::memory_order_relaxed);
		maxPdfRelativeError.store(0., std::memory_order_relaxed);
		maxShadowEndpointOffset.store(0., std::memory_order_relaxed);
		firstSamples.fill(Sample());
		connections.fill(Connection());
	}
};

static MNEE15rbTriangleEndpointAudit mnee15rbTriangleEndpoints;

static double MNEE15rbPowerWeight(const double pdf, const double competingPdf) {
	const double ratio = competingPdf / pdf;
	return 1. / (1. + ratio * ratio);
}

static bool MNEE15rbTwoGlassRRInactive(const unsigned rrDepth, const bool glassRR,
		const unsigned receiverDepth = 0u) {
	return rrDepth > 1u && (!glassRR || rrDepth > receiverDepth + 3u);
}

static constexpr float MNEE_MESH_FILM_SELECTION15rb = 1.f / 32.f;

struct MNEE15rbMeshFilmConnection {
	std::array<mnee15rb::Vertex, mnee15rb::MAX_VERTICES> glass;
	Spectrum lightRadiance;
	double nativePdfA = 0., meshPdfA = 0.;
	double matteFactorToUnweighted = 0.;
	std::array<float, 8> unweightedFactors{};
	float glassTransmission = 0.f;
	bool chromaticReceiver = false, dispersive = false;
};

struct MNEE15rbNativeMeshFallback {
	struct GlassHit {
		unsigned mesh, triangle;
		Point point;
		Vector normal;
		bool entering;
	};

	const char *reason = "weightRoundedToOne";
	const char *topologyCheck = nullptr;
	unsigned seedGlassCount = 0;
	std::array<GlassHit, mnee15rb::MAX_VERTICES> seedGlass{};
	std::array<GlassHit, 2> nativeGlass{};
	unsigned pixelX = 0, pixelY = 0;
	unsigned mesh = 0, triangle = 0;
	unsigned tracedMesh = NULL_INDEX, tracedTriangle = NULL_INDEX;
	float lightPickPdf = 0.f, contributionY = 0.f, wavelengthNm = 0.f;
	float positionError = 0.f, positionTolerance = 0.f;
};

struct MNEE15rbNativeMeshFallbackLog {
	std::array<MNEE15rbNativeMeshFallback, 64> hits;
	std::atomic<unsigned long long> count{0};
};

static MNEE15rbNativeMeshFallbackLog mnee15rbNativeMeshFallbacks;
// 15re BEGIN dispersive fallback storage
static MNEE15rbNativeMeshFallbackLog mnee15reNativeMeshFallbacks;
// 15re END dispersive fallback storage

static void LogMNEE15rbNativeMeshFallbacks(FILE *f, const char *label,
		const MNEE15rbNativeMeshFallbackLog &fallbacks) {
	const auto fallbackCount = fallbacks.count.load(std::memory_order_relaxed);
	const auto loggedFallbackCount = std::min<unsigned long long>(fallbackCount, fallbacks.hits.size());
	fprintf(f, "%s_FALLBACK_SUMMARY total=%llu logged=%llu\n",
		label, fallbackCount, loggedFallbackCount);
	for (unsigned long long i = 0; i < loggedFallbackCount; ++i) {
		const auto &hit = fallbacks.hits[i];
		fprintf(f, "%s_FALLBACK reason=%s pixel=(%u,%u) "
			"mesh=%u triangle=%u tracedMesh=%u tracedTriangle=%u lightPickPdf=%.9g "
			"positionError=%.9g positionTolerance=%.9g wavelengthNm=%.9g contributionY=%.9g\n",
			label, hit.reason, hit.pixelX, hit.pixelY, hit.mesh, hit.triangle, hit.tracedMesh,
			hit.tracedTriangle, hit.lightPickPdf, hit.positionError, hit.positionTolerance,
			hit.wavelengthNm, hit.contributionY);
		if (hit.topologyCheck) {
			fprintf(f, "%s_SEED_TOPOLOGY pixel=(%u,%u) check=%s seedCount=%u\n",
				label, hit.pixelX, hit.pixelY, hit.topologyCheck, hit.seedGlassCount);
			const auto logGlass = [&](const char *path, const unsigned index,
					const MNEE15rbNativeMeshFallback::GlassHit &glassHit) {
				fprintf(f, "%s_INTERFACE pixel=(%u,%u) "
					"path=%s index=%u mesh=%u triangle=%u entering=%u "
					"point=(%.9g,%.9g,%.9g) normal=(%.9g,%.9g,%.9g)\n",
					label, hit.pixelX, hit.pixelY, path, index, glassHit.mesh, glassHit.triangle,
					glassHit.entering ? 1u : 0u, glassHit.point.x, glassHit.point.y, glassHit.point.z,
					glassHit.normal.x, glassHit.normal.y, glassHit.normal.z);
			};
			for (unsigned j = 0; j < hit.seedGlassCount; ++j)
				logGlass("seed", j, hit.seedGlass[j]);
			for (unsigned j = 0; j < hit.nativeGlass.size(); ++j)
				logGlass("native", j, hit.nativeGlass[j]);
		}
	}
}

struct MNEE15rbMeshPdfAudit {
	std::atomic<unsigned long long> compared{0}, invalid{0}, nonUnitRR{0};
	std::atomic<double> maxNativeRelativeError{0.}, maxMeshRelativeError{0.}, maxNativeWeightError{0.};
};

static MNEE15rbMeshPdfAudit mnee15rbThroughGlassPdfAudit;
// 15rd BEGIN dispersive Mesh MIS counters
static MNEE15rbMeshPdfAudit mnee15rdDispersivePdfAudit;
static std::atomic<unsigned long long> mnee15rdDispersiveAdded{0}, mnee15rdDispersiveEligible{0},
	mnee15rdDispersiveWeighted{0};
// 15rd END dispersive Mesh MIS counters

struct MNEE15rbThroughGlassMatteAudit {
	std::atomic<unsigned long long> comparedPaths{0}, comparedLanes{0}, skippedPaths{0};
	std::atomic<double> maxAbsoluteError{0.}, maxRelativeError{0.};
};

static MNEE15rbThroughGlassMatteAudit mnee15rbThroughGlassMatteAudit;
// 15rg BEGIN dispersive Matte audit storage
struct MNEE15rgDispersiveMatteAudit {
	MNEE15rbThroughGlassMatteAudit replay;
	std::atomic<unsigned long long> added{0};
};

static std::array<MNEE15rgDispersiveMatteAudit, 2> mnee15rgDispersiveMatteAudits;
// 15rg END dispersive Matte audit storage
static std::atomic<unsigned long long> mnee15rbSlabTransmissionCompared{0}, mnee15rbSlabTransmissionSkipped{0};
static std::atomic<double> mnee15rbSlabTransmissionMaxRelativeError{0.};

struct MNEE15rbCameraTransmissionAudit {
	static constexpr unsigned long long pathBudget = 4096;
	std::atomic<unsigned long long> remaining{pathBudget}, comparedPaths{0}, comparedLanes{0}, skippedPaths{0};
	std::atomic<double> maxRelativeError{0.};
};

static MNEE15rbCameraTransmissionAudit mnee15rbCameraTransmissionAudit;
// 15rf BEGIN dispersive camera audit counters
static MNEE15rbCameraTransmissionAudit mnee15rfCameraTransmissionAudit;
static MNEE15rbMeshPdfAudit mnee15rfCameraPdfAudit;
static std::atomic<unsigned long long> mnee15rfCameraAdded{0}, mnee15rfCameraCieAfterSnapshot{0};
// 15rf END dispersive camera audit counters

struct MNEE15rbMeshFilmCounters {
	std::atomic<unsigned long long> selected{0}, added{0}, nativeEligible{0}, nativeWeighted{0};
	std::atomic<unsigned long long> chromaticAdded{0};
};

static std::array<MNEE15rbMeshFilmCounters, 2> mnee15rbMeshFilmCounters;

static bool MNEE15rbConstantTexture(const TextureConstPtr &texture) {
	return !texture || texture->GetType() == CONST_FLOAT || texture->GetType() == CONST_FLOAT3;
}

static bool MNEE15rbMeshFilmOpaque(const Material &material, const HitPoint &hitPoint) {
	const auto opaque = [&](const TextureConstPtr &texture) {
		return !texture || (MNEE15rbConstantTexture(texture) && texture->GetFloatValue(hitPoint) >= 1.f);
	};
	return !material.GetBumpTexture() && opaque(material.GetFrontTransparencyTexture()) &&
		opaque(material.GetBackTransparencyTexture()) && material.GetPassThroughShadowTransparency().Black();
}

static bool MNEE15rbMeshFilmMatte(const BSDF &receiver) {
	if (receiver.GetMaterialType() != MATTE || receiver.IsShadowCatcher() ||
			receiver.hitPoint.throughShadowTransparency ||
			receiver.hitPoint.interiorVolume || receiver.hitPoint.exteriorVolume)
		return false;
	const auto &matte = static_cast<const MatteMaterial &>(receiver.GetSceneObject().GetMaterial());
	return MNEE15rbMeshFilmOpaque(matte, receiver.hitPoint) && MNEE15rbConstantTexture(matte.GetKd());
}

// 15sh BEGIN use the same eligibility checks for rendering and diagnostics
static sms15sg::GlassRejection MNEE15rbMeshFilmGlassRejection(const GlassMaterial &glass,
		const HitPoint &hitPoint, const bool allowDispersion, const bool allowSmoothNormals = false) {
	using Rejection = sms15sg::GlassRejection;
	const auto kt = glass.GetKt();
	if (hitPoint.interiorVolume || hitPoint.exteriorVolume)
		return Rejection::Volume;
	if (glass.GetBumpTexture())
		return Rejection::Bump;
	if (!MNEE15rbMeshFilmOpaque(glass, hitPoint))
		return Rejection::Transparency;
	if (!MNEE15rbConstantTexture(glass.GetKr()))
		return Rejection::ReflectionTexture;
	if (!MNEE15rbConstantTexture(kt))
		return Rejection::TransmissionTexture;
	if (!MNEE15rbConstantTexture(glass.GetExteriorIOR()) || !MNEE15rbConstantTexture(glass.GetInteriorIOR()))
		return Rejection::IorTexture;
	if (!MNEE15rbConstantTexture(glass.GetCauchyB()))
		return Rejection::DispersionTexture;
	if (!MNEE15rbConstantTexture(glass.GetFilmThickness()) || !MNEE15rbConstantTexture(glass.GetFilmIOR()))
		return Rejection::FilmTexture;
	if (!allowDispersion && glass.HasMLHeroDispersion(hitPoint))
		return Rejection::Dispersion;
	if (!MLHeroPathIsScalarSpectrum15ev(kt->GetSpectrumValue(hitPoint), 0.f))
		return Rejection::TransmissionTint;
	if (allowSmoothNormals)
		return Rejection::None;
	if (!((Vector(hitPoint.shadeN) - Vector(hitPoint.geometryN)).LengthSquared() <= 1e-10f))
		return Rejection::ShadingNormal;
	if (!(Vector(hitPoint.dndu).LengthSquared() <= 1e-10f && Vector(hitPoint.dndv).LengthSquared() <= 1e-10f))
		return Rejection::NormalDerivatives;
	return Rejection::None;
}

static bool MNEE15rbMeshFilmGlass(const GlassMaterial &glass, const HitPoint &hitPoint,
		const bool allowDispersion = false) {
	return MNEE15rbMeshFilmGlassRejection(glass, hitPoint, allowDispersion) == sms15sg::GlassRejection::None;
}
// 15sh END use the same eligibility checks for rendering and diagnostics
static bool SolveMNEE15rbMeshFilm(IntersectionDevice *device, SceneConstRef scene,
		const BSDF &receiver, const TriangleLight &light, const Point &endpoint,
		const Normal &lightNormal, const float b1, const float b2, const float time,
		const float lightPickPdf, const unsigned laneCount, const bool allowDispersion,
		MNEE15rbMeshFilmConnection &solution,
		MNEE15rbNativeMeshFallback *diagnostic = nullptr) {
	const auto reject = [diagnostic](const char *reason) {
		if (diagnostic)
			diagnostic->reason = reason;
		return false;
	};
	const auto &material = light.sceneObject->GetMaterial();
	if (!light.IsDirectLightSamplingEnabled() || !light.IsVisibleIndirectSpecular() ||
			material.GetEmissionFunc() || !MNEE15rbConstantTexture(material.GetEmitTexture()) ||
			!MNEE15rbMeshFilmMatte(receiver))
		return reject("emitterOrReceiverUnsupported");
	if (!(lightPickPdf > 0.f))
		return reject("lightPickPdfNotPositive");
	const Point &start = receiver.hitPoint.p;
	const Vector delta = endpoint - start;
	const float lightDistance = delta.Length();
	if (!std::isfinite(lightDistance) || lightDistance <= mnee15rb::MIN_DISTANCE)
		return reject("endpointDistance");
	const Vector direct = delta / lightDistance;
	const float emissionMin = material.GetEmittedCosThetaMax() + DEFAULT_COS_EPSILON_STATIC;
	if (Dot(lightNormal, -direct) < emissionMin)
		return reject("seedEmissionCosine");

	const Point origin = receiver.GetRayOrigin(direct);
	const Vector offset = endpoint + Vector(lightNormal * MachineEpsilon::E(endpoint)) - origin;
	const float offsetDistance = offset.Length();
	if (!std::isfinite(offsetDistance) || offsetDistance <= mnee15rb::MIN_DISTANCE)
		return reject("seedDistance");
	const Ray seed(origin, offset / offsetDistance, 0.f, offsetDistance, time);
	BSDFEvent event;
	float receiverPdfW = 0.f;
	if (receiver.Evaluate(seed.d, &event, &receiverPdfW).Black())
		return reject("seedReceiverBsdf");

	struct SpectralScope {
		SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
		~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
	} spectralScope;
	const float wavelength = GetMLHeroWaveLengthAt(0u);
	PathVolumeInfo volume;
	auto &glass = solution.glass;
	mnee15rb::Result result;
	if (!mnee15rb::BuildSeed(device, scene, volume, seed, wavelength, glass.data(), &result))
		return reject("seedTrace");
	const char *topologyCheck = nullptr;
	if (result.vertexCount != 2u)
		topologyCheck = "vertexCount";
	else if (glass[0].meshIndex != glass[1].meshIndex)
		topologyCheck = "differentMeshes";
	else if (glass[0].glassMaterial != glass[1].glassMaterial)
		topologyCheck = "differentMaterials";
	else if (!glass[0].materialHitPoint.intoObject || glass[1].materialHitPoint.intoObject)
		topologyCheck = "entryExitOrder";
	else if (Dot(glass[0].ng, glass[1].ng) > -1.f + 1e-5f)
		topologyCheck = "nonParallelNormals";
	else if (!MNEE15rbMeshFilmGlass(*glass[0].glassMaterial, glass[0].materialHitPoint, allowDispersion) ||
			!MNEE15rbMeshFilmGlass(*glass[1].glassMaterial, glass[1].materialHitPoint, allowDispersion))
		topologyCheck = "unsupportedGlass";
	if (topologyCheck) {
		if (diagnostic) {
			diagnostic->topologyCheck = topologyCheck;
			diagnostic->seedGlassCount = result.vertexCount;
			for (unsigned i = 0; i < result.vertexCount; ++i) {
				const auto &v = glass[i];
				diagnostic->seedGlass[i] = {v.meshIndex, v.triangleIndex, v.p, v.ng,
					v.materialHitPoint.intoObject};
			}
		}
		return reject("seedGlassTopology");
	}
	solution.dispersive = glass[0].glassMaterial->HasMLHeroDispersion(glass[0].materialHitPoint);
	const Vector entryNormal = glass[0].ng, exitNormal = glass[1].ng;
	if (!mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, time, glass.data(),
			&result, wavelength, nullptr, MNEE15rbTriangleEndpointAudit::strictThreshold, false))
		return reject("newtonSolve");
	if (Dot(entryNormal, glass[0].ng) < 1.f - 1e-5f || Dot(exitNormal, glass[1].ng) < 1.f - 1e-5f)
		return reject("solvedGlassNormals");

	const auto toGlass = Normalize(glass[1].p - endpoint);
	if (Dot(lightNormal, toGlass) < emissionMin)
		return reject("solvedEmissionCosine");
	const float finalDistance = (endpoint - glass[1].p).Length();
	const float finalTolerance = mnee15rb::SegmentTolerance(glass[1].p, endpoint, finalDistance);
	Ray lightRay(glass[1].p, -toGlass);
	lightRay.time = time;
	lightRay.maxt = finalDistance + finalTolerance;
	RayHit lightRayHit;
	if (!device->TraceRay(&lightRay, &lightRayHit))
		return reject("emitterRayMiss");
	const float finalError = fabsf(lightRayHit.t - finalDistance);
	if (lightRayHit.meshIndex != light.meshIndex || lightRayHit.triangleIndex != light.triangleIndex ||
			finalError > finalTolerance) {
		if (diagnostic) {
			diagnostic->tracedMesh = lightRayHit.meshIndex;
			diagnostic->tracedTriangle = lightRayHit.triangleIndex;
			diagnostic->positionError = finalError;
			diagnostic->positionTolerance = finalTolerance;
		}
		return reject(lightRayHit.meshIndex != light.meshIndex ? "emitterMeshMismatch" :
			lightRayHit.triangleIndex != light.triangleIndex ? "emitterTriangleMismatch" : "emitterDistanceMismatch");
	}
	HitPoint lightHit{};
	light.sceneObject->GetExtMesh().GetLocal2World(time, lightHit.localToWorld);
	lightHit.Init(false, false, scene, light.meshIndex, light.triangleIndex, endpoint, toGlass, b1, b2, .5f);
	if (!MNEE15rbMeshFilmOpaque(material, lightHit))
		return reject("emitterOpacity");
	float trianglePdfA = 0.f;
	solution.lightRadiance = light.GetRadiance(lightHit, &trianglePdfA);
	if (solution.lightRadiance.Black() || solution.lightRadiance.IsNaN() ||
			solution.lightRadiance.IsInf() || !(trianglePdfA > 0.f))
		return reject("emitterRadianceOrPdf");

	const auto toEntry = Normalize(glass[0].p - start);
	const Spectrum receiverEval = receiver.Evaluate(toEntry, &event, &receiverPdfW);
	if (event != (DIFFUSE | REFLECT) || receiverEval.Black() || receiverEval.IsNaN() ||
			receiverEval.IsInf() || !(receiverPdfW > 0.f))
		return reject("solvedReceiverBsdf");
	Spectrum transmission;
	std::array<mnee15rb::GlassInterfaceAudit, mnee15rb::MAX_VERTICES> interfaces;
	if (!mnee15rb::AuditSolutionPath(device, 2u, glass.data(), start, endpoint, wavelength,
			time, &transmission, &interfaces, false) || !MLHeroPathIsScalarSpectrum15ev(transmission, 0.f))
		return reject("glassSegmentAudit");

	float dx1DxLight, dhDx, geometry;
	if (mnee15rb::ComputeTransferDiagnostics(2u, glass.data(), start, endpoint, Vector(lightNormal),
			true, &dx1DxLight, &dhDx, &geometry) != mnee15rb::TRANSFER_OK || !(geometry > 0.f))
		return reject("transferJacobian");
	solution.nativePdfA = static_cast<double>(receiverPdfW) * interfaces[0].nativeEventMass *
		interfaces[1].nativeEventMass * geometry;
	solution.meshPdfA = static_cast<double>(lightPickPdf) * trianglePdfA * MNEE_MESH_FILM_SELECTION15rb;
	if (!(solution.nativePdfA > 0. && std::isfinite(solution.nativePdfA) &&
			solution.meshPdfA > 0. && std::isfinite(solution.meshPdfA)))
		return reject("invalidPdfOrFactor");

	solution.glassTransmission = transmission.c[0];
	solution.chromaticReceiver = !MLHeroPathIsScalarSpectrum15ev(receiverEval, 0.f);
	if (!solution.chromaticReceiver) {
		const float factor = receiverEval.c[0] * solution.glassTransmission * geometry / solution.meshPdfA;
		if (!(factor > 0.f && std::isfinite(factor)))
			return reject("invalidPdfOrFactor");
		solution.unweightedFactors.fill(factor);
		return true;
	}

	// Use the same Matte reflectance conversion as native PATH. Evaluate the
	// same wavelengths when checking the proposal in either direction.
	const unsigned receiverLanes = solution.dispersive ? 1u : laneCount;
	solution.matteFactorToUnweighted = static_cast<double>(receiverPdfW) *
		solution.glassTransmission * geometry / solution.meshPdfA;
	const Spectrum kd = receiver.Albedo().Clamp(0.f, 1.f);
	for (unsigned lane = 0; lane < receiverLanes; ++lane) {
		float receiverAtLambda;
		if (!MLHeroPathMatteLaneMultiplier15ev(kd, receiverEval, GetMLHeroWaveLengthAt(lane), &receiverAtLambda))
			return reject("spectralReceiverFit");
		const float factor = receiverAtLambda * solution.glassTransmission * geometry / solution.meshPdfA;
		if (factor < 0.f || !std::isfinite(factor))
			return reject("invalidPdfOrFactor");
		solution.unweightedFactors[lane] = factor;
	}
	return true;
}

static void AuditMNEE15rbMeshMatte(MNEE15rbThroughGlassMatteAudit &audit,
		const MNEE15rbNativeMeshPrefix &prefix, const MNEE15rbMeshFilmConnection &replay,
		const unsigned laneCount) {
	if (prefix.receiverMatteLaneCount != laneCount || !(replay.matteFactorToUnweighted > 0.)) {
		audit.skippedPaths.fetch_add(1, std::memory_order_relaxed);
		return;
	}

	double maxAbsoluteError = 0., maxRelativeError = 0.;
	for (unsigned lane = 0; lane < laneCount; ++lane) {
		const double native = prefix.receiverMatteFactors[lane];
		const double reconstructed = replay.unweightedFactors[lane] / replay.matteFactorToUnweighted;
		const double error = std::abs(native - reconstructed);
		const double scale = std::max(native, reconstructed);
		maxAbsoluteError = std::max(maxAbsoluteError, error);
		if (scale > 0.)
			maxRelativeError = std::max(maxRelativeError, error / scale);
	}
	AtomicMaxMNEE15rb(audit.maxAbsoluteError, maxAbsoluteError);
	AtomicMaxMNEE15rb(audit.maxRelativeError, maxRelativeError);
	audit.comparedLanes.fetch_add(laneCount, std::memory_order_relaxed);
	audit.comparedPaths.fetch_add(1, std::memory_order_relaxed);
}

static void AuditMNEE15rbMeshPdf(MNEE15rbMeshPdfAudit &audit, SceneConstRef scene,
		const MNEE15rbNativeMeshPrefix &prefix, const HitPoint &emitter, const float lightPickPdf,
		const float directPdfA, const MNEE15rbMeshFilmConnection &replay) {
	PathVolumeInfo volume;
	std::array<mnee15rb::Vertex, 2> vertices;
	const float wavelength = GetMLHeroWaveLengthAt(0u);
	double nativePdfW = static_cast<double>(prefix.receiverPdfW) * prefix.receiverRR;
	bool nonUnitRR = prefix.receiverRR != 1.f;
	for (unsigned i = 0; i < vertices.size(); ++i) {
		const auto &bounce = prefix.glass[i];
		const BSDF glass(false, false, scene, bounce.ray, bounce.hit, bounce.passThrough, &volume);
		if (!mnee15rb::SetupVertex(glass, bounce.hit.meshIndex, wavelength, &vertices[i])) {
			audit.invalid.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		volume.Update(static_cast<BSDFEvent>(SPECULAR | TRANSMIT), glass);
		nativePdfW *= static_cast<double>(bounce.eventMass) * bounce.rr;
		nonUnitRR |= bounce.rr != 1.f;
	}
	if (nonUnitRR)
		audit.nonUnitRR.fetch_add(1, std::memory_order_relaxed);
	float dx1DxLight, dhDx, geometry;
	if (!mnee15rb::ComputeConstraintDerivatives(vertices.size(), vertices.data(), prefix.receiver, emitter.p) ||
			mnee15rb::ComputeTransferDiagnostics(vertices.size(), vertices.data(), prefix.receiver, emitter.p,
				Vector(emitter.geometryN), true, &dx1DxLight, &dhDx, &geometry) != mnee15rb::TRANSFER_OK) {
		audit.invalid.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	const double nativePdfA = nativePdfW * geometry;
	const double meshPdfA = static_cast<double>(lightPickPdf) * directPdfA * MNEE_MESH_FILM_SELECTION15rb;
	if (!(nativePdfA > 0. && std::isfinite(nativePdfA) && meshPdfA > 0. && std::isfinite(meshPdfA))) {
		audit.invalid.fetch_add(1, std::memory_order_relaxed);
		return;
	}

	AtomicMaxMNEE15rb(audit.maxNativeRelativeError, std::abs(replay.nativePdfA - nativePdfA) / nativePdfA);
	AtomicMaxMNEE15rb(audit.maxMeshRelativeError, std::abs(replay.meshPdfA - meshPdfA) / meshPdfA);
	const double nativeWeight = MNEE15rbPowerWeight(nativePdfA, meshPdfA);
	const double replayWeight = MNEE15rbPowerWeight(replay.nativePdfA, replay.meshPdfA);
	AtomicMaxMNEE15rb(audit.maxNativeWeightError, std::abs(replayWeight - nativeWeight));
	audit.compared.fetch_add(1, std::memory_order_relaxed);
}

// Power transmission from unpolarized dielectric Fresnel, independent of the BSDF.
static double MNEE15rbDielectricTransmission(const double cosIncident, const double eta) {
	const double cosRefractedSquared = 1. - (1. - cosIncident * cosIncident) / (eta * eta);
	if (!(cosIncident > 0. && eta > 0. && cosRefractedSquared > 0.))
		return 0.;
	const double cosRefracted = std::sqrt(cosRefractedSquared);
	const double rs = (cosIncident - eta * cosRefracted) / (cosIncident + eta * cosRefracted);
	const double rp = (eta * cosIncident - cosRefracted) / (eta * cosIncident + cosRefracted);
	return 1. - .5 * (rs * rs + rp * rp);
}

static double MNEE15rbCameraInterfaceTransmission(const GlassMaterial &glass, const HitPoint &hitPoint) {
	const auto film = glass.GetFilmThickness();
	if (film && film->GetFloatValue(hitPoint) > 0.f)
		return 0.;
	const double exteriorIor = ExtractExteriorIors(hitPoint, glass.GetExteriorIOR());
	const double interiorIor = glass.GetMLHeroInteriorIorAtWavelength(hitPoint, GetMLHeroWaveLengthAt(0u));
	if (!(exteriorIor > 0. && interiorIor > 0.))
		return 0.;
	const double eta = hitPoint.intoObject ? interiorIor / exteriorIor : exteriorIor / interiorIor;
	const double cosine = Clamp(static_cast<double>(std::abs(Dot(hitPoint.fixedDir, hitPoint.geometryN))), 0., 1.);
	const double tint = glass.GetKt()->GetSpectrumValue(hitPoint).Clamp().c[0];
	return tint * MNEE15rbDielectricTransmission(cosine, eta) / (eta * eta);
}

static void AuditMNEE15rbCameraTransmission(MNEE15rbCameraTransmissionAudit &audit,
		const std::array<float, 8> &initial, const double eventMass, const double expected) {
	if (!MLHeroPathContinuationClaim15ev(audit.remaining))
		return;
	const auto &packet = mlHeroContinuation15ev;
	double maxRelativeError = 0.;
	if (!(expected > 0. && std::isfinite(expected) && eventMass > 0. && std::isfinite(eventMass))) {
		audit.skippedPaths.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	for (unsigned lane = 0; lane < packet.count; ++lane) {
		const double factor = static_cast<double>(packet.tp[lane].c[0]) / initial[lane] * eventMass;
		if (!(initial[lane] > 0.f && std::isfinite(factor))) {
			audit.skippedPaths.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		maxRelativeError = std::max(maxRelativeError, std::abs(factor - expected) / expected);
	}
	AtomicMaxMNEE15rb(audit.maxRelativeError, maxRelativeError);
	audit.comparedLanes.fetch_add(packet.count, std::memory_order_relaxed);
	audit.comparedPaths.fetch_add(1, std::memory_order_relaxed);
}

static void AuditMNEE15rbSlabTransmission(const Point &receiver, const MNEE15rbMeshFilmConnection &replay) {
	const auto &entry = replay.glass[0];
	const auto &exit = replay.glass[1];
	const auto film = entry.glassMaterial->GetFilmThickness();
	if (entry.eta != exit.eta || (entry.ng + exit.ng).LengthSquared() > 1e-10f ||
			(film && (film->GetFloatValue(entry.materialHitPoint) > 0.f ||
				film->GetFloatValue(exit.materialHitPoint) > 0.f))) {
		mnee15rbSlabTransmissionSkipped.fetch_add(1, std::memory_order_relaxed);
		return;
	}

	const Vector direction = entry.p - receiver;
	const double length = std::hypot(direction.x, direction.y, static_cast<double>(direction.z));
	const double cosExterior = Clamp(std::abs((direction.x * static_cast<double>(entry.ng.x) +
		direction.y * static_cast<double>(entry.ng.y) + direction.z * static_cast<double>(entry.ng.z)) /
		length), 0., 1.);
	// Fresnel reflectance is reciprocal and the radiance eta factors cancel across the slab.
	const double transmission = MNEE15rbDielectricTransmission(cosExterior, entry.eta);
	const auto kt = entry.glassMaterial->GetKt();
	const double entryTint = kt->GetSpectrumValue(entry.materialHitPoint).Clamp().c[0];
	const double exitTint = kt->GetSpectrumValue(exit.materialHitPoint).Clamp().c[0];
	const double expected = entryTint * exitTint * transmission * transmission;
	if (!(expected > 0. && std::isfinite(expected))) {
		mnee15rbSlabTransmissionSkipped.fetch_add(1, std::memory_order_relaxed);
		return;
	}

	AtomicMaxMNEE15rb(mnee15rbSlabTransmissionMaxRelativeError,
		std::abs(replay.glassTransmission - expected) / expected);
	mnee15rbSlabTransmissionCompared.fetch_add(1, std::memory_order_relaxed);
}

static double MNEE15rbNativeMeshFilmWeight(IntersectionDevice *device, SceneConstRef scene,
		const MNEE15rbNativeMeshPrefix &prefix, const BSDF &emitter, const TriangleLight &light,
		const float directPdfA, const unsigned laneCount,
		// 15rd BEGIN dispersive replay audit parameter
		MNEE15rbMeshPdfAudit *dispersiveAudit,
		// 15rd END dispersive replay audit parameter
		// 15rg BEGIN dispersive Matte audit parameter
		const bool auditMatte,
		// 15rg END dispersive Matte audit parameter
		MNEE15rbNativeMeshFallback *diagnostic) {
	PathVolumeInfo volume;
	const BSDF receiver(false, false, scene, prefix.receiverRay, prefix.receiverHit,
		prefix.receiverPassThrough, &volume);
	if ((receiver.hitPoint.p - prefix.receiver).LengthSquared() >
			Sqr(MachineEpsilon::E(prefix.receiver))) {
		if (diagnostic)
			diagnostic->reason = "receiverPositionMismatch";
		return 1.;
	}
	const auto &source = emitter.hitPoint;
	const float pickPdf = scene.GetLightSources().GetIlluminateLightStrategy().SampleLightPdf(
		light, prefix.receiver, prefix.receiverSamplingNormal, false);
	if (diagnostic)
		diagnostic->lightPickPdf = pickPdf;
	MNEE15rbMeshFilmConnection candidate;
	if (!SolveMNEE15rbMeshFilm(device, scene, receiver, light, source.p, source.geometryN,
			source.triangleBariCoord1, source.triangleBariCoord2, prefix.receiverRay.time, pickPdf,
			laneCount, prefix.receiverDepth == 0u || prefix.cameraHeroOnly, candidate, diagnostic))
		return 1.;
	if (candidate.dispersive != prefix.lightDispersive) {
		// 15re BEGIN mismatched dispersion mode
		if (diagnostic)
			diagnostic->reason = "dispersionModeMismatch";
		// 15re END mismatched dispersion mode
		return 1.;
	}
	Point previous = prefix.receiver;
	for (unsigned i = 0; i < prefix.glass.size(); ++i) {
		const auto &native = prefix.glass[i];
		const Point point = native.ray(native.hit.t);
		const float tolerance = mnee15rb::SegmentTolerance(previous, point, (point - previous).Length());
		const float errorSquared = (candidate.glass[i].p - point).LengthSquared();
		if (candidate.glass[i].meshIndex != native.hit.meshIndex ||
				Dot(candidate.glass[i].ng, native.geometryNormal) < 1.f - 1e-5f ||
				errorSquared > tolerance * tolerance) {
			if (diagnostic) {
				diagnostic->reason = "nativeGlassMismatch";
				diagnostic->positionError = sqrtf(errorSquared);
				diagnostic->positionTolerance = tolerance;
			}
			return 1.;
		}
		previous = point;
	}
	if (diagnostic && prefix.receiverDepth == 2u) {
		auto &pdfAudit =
			// 15rf BEGIN dispersive camera PDF routing
			prefix.cameraHeroOnly ? mnee15rfCameraPdfAudit :
			// 15rf END dispersive camera PDF routing
			mnee15rbThroughGlassPdfAudit;
		AuditMNEE15rbMeshPdf(pdfAudit, scene, prefix, source, pickPdf, directPdfA, candidate);
		AuditMNEE15rbSlabTransmission(prefix.receiver, candidate);
		if (candidate.chromaticReceiver && !prefix.cameraHeroOnly)
			AuditMNEE15rbMeshMatte(mnee15rbThroughGlassMatteAudit, prefix, candidate, laneCount);
	}
	// 15rd BEGIN dispersive replay PDF comparison
	if (dispersiveAudit)
		AuditMNEE15rbMeshPdf(*dispersiveAudit, scene, prefix, source, pickPdf, directPdfA, candidate);
	// 15rd END dispersive replay PDF comparison
	// 15rg BEGIN dispersive Matte comparison
	if (auditMatte && candidate.chromaticReceiver && (prefix.cameraHeroOnly || candidate.dispersive))
		AuditMNEE15rbMeshMatte(mnee15rgDispersiveMatteAudits[prefix.receiverDepth == 2u].replay,
			prefix, candidate, 1u);
	// 15rg END dispersive Matte comparison
	return MNEE15rbPowerWeight(candidate.nativePdfA, candidate.meshPdfA);
}

static bool AddMNEE15rbMeshFilmSample(IntersectionDevice *device, SceneConstRef scene,
		const BSDF &receiver, const TriangleLight &light, const float time,
		const float u0, const float u1, const float lightPickPdf, const Spectrum *laneThroughput,
		const unsigned laneCount, const unsigned receiverDepth, const bool afterDispersionSnapshot,
		SampleResult &sampleResult, const bool diagnosticsEnabled) {
	const auto &mesh = light.sceneObject->GetExtMesh();
	Transform localToWorld;
	mesh.GetLocal2World(time, localToWorld);
	Point endpoint;
	float b0, b1, b2;
	mesh.Sample(localToWorld, light.triangleIndex, u0, u1, &endpoint, &b0, &b1, &b2);
	const auto normal = mesh.GetGeometryNormal(localToWorld, light.triangleIndex);
	const bool cameraHeroOnly = receiverDepth == 2u && laneCount == 1u;
	MNEE15rbMeshFilmConnection candidate;
	if (!SolveMNEE15rbMeshFilm(device, scene, receiver, light, endpoint, normal,
			b1, b2, time, lightPickPdf, laneCount, receiverDepth == 0u || cameraHeroOnly, candidate))
		return false;
	const double weight = MNEE15rbPowerWeight(candidate.meshPdfA, candidate.nativePdfA);
	// A dispersive manifold is specific to the sampled HERO wavelength.
	// Use the same one-lane CIE estimate as the native collapsed continuation.
	const unsigned activeLanes = candidate.dispersive ? 1u : laneCount;
	float lanes[8]{};
	for (unsigned i = 0; i < activeLanes; ++i)
		lanes[i] = laneThroughput[i].c[0] * candidate.unweightedFactors[i] * weight *
			MLHeroPathRGBIllumSample15ev(candidate.lightRadiance, GetMLHeroWaveLengthAt(i));
	const auto rgb = MLHeroPathReconstructEndpoint15ev(activeLanes, lanes, true);
	if (rgb.IsNaN() || rgb.IsInf())
		return false;
	sampleResult.AddDirectLight(light.GetID(), DIFFUSE | REFLECT, Spectrum(1.f), rgb, 1.f);
	// CIE radiance added after the snapshot must bypass legacy HERO coloring.
	if (afterDispersionSnapshot)
		MLHeroPathContinuationRecord15ev(light.GetID(), rgb);
	// 15rf BEGIN dispersive camera film accounting
	if (diagnosticsEnabled && cameraHeroOnly) {
		mnee15rfCameraAdded.fetch_add(1, std::memory_order_relaxed);
		if (afterDispersionSnapshot)
			mnee15rfCameraCieAfterSnapshot.fetch_add(1, std::memory_order_relaxed);
	}
	// 15rf END dispersive camera film accounting
	if (diagnosticsEnabled && candidate.chromaticReceiver)
		mnee15rbMeshFilmCounters[receiverDepth == 2u].chromaticAdded.fetch_add(1, std::memory_order_relaxed);
	// 15rd BEGIN dispersive film contribution count
	if (diagnosticsEnabled && candidate.dispersive && receiverDepth == 0u)
		mnee15rdDispersiveAdded.fetch_add(1, std::memory_order_relaxed);
	// 15rd END dispersive film contribution count
	// 15rg BEGIN dispersive Matte contribution count
	if (diagnosticsEnabled && candidate.chromaticReceiver && (candidate.dispersive || cameraHeroOnly))
		mnee15rgDispersiveMatteAudits[receiverDepth == 2u].added.fetch_add(1, std::memory_order_relaxed);
	// 15rg END dispersive Matte contribution count
	MLHeroRecord15fh(receiverDepth == 0u ? 0u : 1u, rgb, true, receiverDepth + 1u);
	return true;
}

// 15rn BEGIN isolated SMS film contribution for four flat clear slabs
using SMS15rnChain = mnee15rb::ChainScratch<mnee15rb::Vertex, 8u>;

// 15sf BEGIN apply the configured chain lengths within the global path budget
static unsigned SMS15sfAvailableInterfaces(const unsigned limit, const unsigned total, const unsigned specular,
		const unsigned cameraDepth = 0u) {
	if (total <= cameraDepth || specular <= cameraDepth)
		return 0u;
	const unsigned remainingTotal = total - cameraDepth;
	const unsigned remainingSpecular = specular - cameraDepth;
	return remainingTotal > 2u ? std::min({limit, remainingTotal - 2u, remainingSpecular - 1u}) : 0u;
}

// 15sm BEGIN use the slab histogram only for complete pairs of interfaces
static bool SMS15smHasSlabBin(const unsigned interfaces, const std::size_t bins) {
	return interfaces >= 2u && interfaces % 2u == 0u && interfaces / 2u <= bins;
}
// 15sm END use the slab histogram only for complete pairs of interfaces

static std::atomic<unsigned> sms15sfLongestCamera{0u}, sms15sfLongestLight{0u}, mnee15sfLongestLight{0u};
static std::atomic<unsigned long long> sms15sfLongAdded{0u}, sms15sfLongNative{0u}, mnee15sfLongAdded{0u};
static std::atomic<unsigned long long> sms15sfHdrLongAdded{0u}, sms15sfHdrLongNative{0u};

static void SMS15sfRecordLength(const unsigned camera, const unsigned light, const bool native) {
	AtomicMaxMNEE15rb(sms15sfLongestCamera, camera);
	AtomicMaxMNEE15rb(sms15sfLongestLight, light);
	if (camera > 8u || light > 8u)
		(native ? sms15sfLongNative : sms15sfLongAdded).fetch_add(1u, std::memory_order_relaxed);
}
// 15sf END apply the configured chain lengths within the global path budget
static constexpr float SMS15rnSelectionProbability = 1.f;
static constexpr unsigned SMS15tjUsePathDepth = std::numeric_limits<unsigned>::max();
// 15su BEGIN sphere seed mixture
static constexpr float SMS15suStraightStartProbability = .5f;
// 15su END sphere seed mixture

static sms15sg::GlassRejection SMS15ruGlassRejection(const GlassMaterial &glass, const HitPoint &hitPoint,
		const bool allowSmoothNormals = false) {
	using Rejection = sms15sg::GlassRejection;
	const auto rejection = MNEE15rbMeshFilmGlassRejection(glass, hitPoint, true, allowSmoothNormals);
	if (rejection != Rejection::None)
		return rejection;
	const auto film = glass.GetFilmThickness();
	return film && !(film->GetFloatValue(hitPoint) <= 0.f) ? Rejection::ThinFilm : Rejection::None;
}

static bool SMS15ruSupportedGlass(const GlassMaterial &glass, const HitPoint &hitPoint) {
	return SMS15ruGlassRejection(glass, hitPoint) == sms15sg::GlassRejection::None;
}
// Trace from the actual dielectric interface. Only discard a rounded hit on
// that surface, so a nearby transmission interface still reaches Scene::Intersect.
static bool PretraceSMSGlassContinuation(IntersectionDevice &device, const Ray &ray,
        const HitPoint &origin, const unsigned originMesh, RayHit &hit) {
    Ray search = ray;
    search.mint = std::numeric_limits<float>::min();
    const float tolerance = mnee15rb::GlassSegmentRoundoff15tt(ray.o, ray.o);
    for (unsigned retry = 0u; retry < 4u; ++retry) {
        if (!device.TraceRay(&search, &hit)) {
            hit.SetMiss();
            return true;
        }
        // An unbeveled triangle can only meet the outgoing line once.
        // For a neighboring triangle, still require a local coplanar edge hit.
        if (hit.meshIndex != originMesh || (hit.triangleIndex != origin.triangleIndex &&
                (hit.t > tolerance ||
                    !mnee15rb::IsAdjacentGlassTriangle15tr(origin, origin.triangleIndex, hit.triangleIndex))))
            return true;
        if (!mnee15rb::AdvanceGlassTraversal15ts(search, hit.t))
            break;
    }
    return false;
}
enum class SMSFaceReplay { NotTested, NewtonRejected, SidesRejected, PathRejected, Valid };

struct SMSSphereReplaySample {
	SMSFaceReplay faceReplay = SMSFaceReplay::NotTested;
	luxrays::Vector retryDirection;
	sms15sg::SeedOutcome outcome = sms15sg::SeedOutcome::NoGlass;
	mnee15rb::Result solve;
	mnee15rb::NewtonTerminalProjection projection;
	mnee15rb::NewtonTerminalTransmission transmission;
	bool stalledAudit = false, transmissionSides = false;
	unsigned firstBlockedSegment = 0, firstInvalidRefraction = 0;
	float maxDirectionDelta = 0.f;
	bool transferValid = false;
	float retryDirectionDelta = -1.f;
	float receiverDirectionDelta = 0.f, geometryRatio = 0.f, transmissionRatio = 0.f;
	float firstCosineRatio = 0.f, transferDeterminantRatio = 0.f;
	std::array<float, 3> finiteGeometryOverSMS{};
	bool mixedEye = false;
	unsigned mneeInterfaces = 0, receiverMaterial = 0;
	std::array<char, 33> eyeEvents{};
};

static std::array<SMSSphereReplaySample, 512> smsSphereReplaySamples;
static std::atomic<unsigned> smsSphereReplayCount{0};
static bool smsProfileSeedReplay = false, smsProfileReflectedReplay = false;
static sms15sg::SpherePathStages smsCarportStages;
struct SMSSpherePdfCheck {
	unsigned matches = 0, lockedMatches = 0, strictMatches = 0;
	double meanRetryWeight = 0., ratio = 0., basePdf = 0., geometry = 0.;
	std::array<float, 3> finiteOverGeometry{};
};
static constexpr unsigned smsPdfEndpoints = 8, smsPdfStarts = 512, smsPdfWeightSamples = 96;
static bool smsCheckCarportPdf = false, smsReferenceFaceSolver = false;
static constexpr unsigned smsLongRetryInterfaces = 12u;
static constexpr unsigned smsLongRetryScale = 12u;
static constexpr unsigned smsLongRetrySurvivalMultiplier = 4u;
static constexpr unsigned smsLongRetryWarmupTrials = sms15rm::batchSize * (smsLongRetryScale + 1u);
static std::atomic<std::uint64_t> smsLongRetryPaths{0}, smsLongRetryBoosted{0}, smsLongRetryTrialCount{0};
static std::atomic<std::uint64_t> smsLongRetryAbove8192{0};
static std::atomic<unsigned> smsLongRetryMaxInterfaces{0};
static std::array<std::atomic<unsigned>, 2> smsPdfSlots{};
static std::array<std::array<SMSSpherePdfCheck, smsPdfEndpoints>, 2> smsPdfResults{};
struct SMSRarePdfCheck {
	unsigned candidates = 0, hits = 0, legacyHits = 0, pixelX = 0, pixelY = 0;
	double geometry = 0., wavelength = 0., legacyWeight = 0., meanWeight = 0., weightSE = 0.;
	luxrays::Point receiver, endpoint;
};
static constexpr unsigned rareProbabilityTrials = 4096, rareWeightTrials = 4096;
static constexpr unsigned rareProbabilitySeed = 526777u, rareWeightSeed = 925067u, rareRouletteSeed = 742399u;
static bool smsCheckRarePdf = false;
static std::atomic<unsigned> smsRareProbes{0};
static std::array<std::atomic<bool>, 2> smsRareClaims{};
static std::array<SMSRarePdfCheck, 2> smsRareResults{};

static bool FindSMS15rnPath(IntersectionDevice *device, SceneConstRef scene, const BSDF &receiver,
		const PathVolumeInfo &volume, const unsigned endpointMesh, const Point &endpoint,
		const Ray &seed, const float wavelength, std::span<mnee15rb::Vertex> &vertices, Spectrum &transmission,
		double *nativeEventProduct = nullptr, const bool variableLength = false,
		sms15sg::Region *sphereAudit = nullptr, const bool useSphereManifold = false,
		// 15st BEGIN expose the first failure category to the alternate-start audit
		sms15sg::SeedOutcome *seedOutcome = nullptr, SMSSphereReplaySample *pairAudit = nullptr,
		const bool sphereFaceFallback = false, sms15sg::SeedStages *stages = nullptr,
		const bool initialSearch = false) {
	using Outcome = sms15sg::SeedOutcome;
	mnee15rb::Result result;
	const auto finish = [&](const Outcome outcome) {
		if (sphereAudit)
			sphereAudit->RecordSeed(outcome, result.vertexCount);
		if (seedOutcome)
			*seedOutcome = outcome;
		if (stages)
			stages->interfaces = result.vertexCount;
		if (pairAudit) {
			pairAudit->outcome = outcome;
			pairAudit->solve = result;
		}
		return outcome == Outcome::Solved;
	};
	// 15st END expose the first failure category to the alternate-start audit
	const Point &origin = receiver.hitPoint.p;
	// 15sg BEGIN classify the first sphere seed using the production checks
	MaterialType blockingMaterial = MATTE;
	if (!mnee15rb::BuildSeed(device, scene, volume, seed, wavelength, vertices.data(),
			&result, vertices.size(), endpointMesh, sphereAudit ? &blockingMaterial : nullptr)) {
		switch (result.failure) {
			case mnee15rb::FAIL_NO_GLASS: return finish(Outcome::NoGlass);
			case mnee15rb::FAIL_NON_GLASS_BLOCKER:
				if (sphereAudit && blockingMaterial == METAL2)
					sphereAudit->metal2Blockers.fetch_add(1, std::memory_order_relaxed);
				return finish(Outcome::Blocked);
			case mnee15rb::FAIL_VERTEX_OVERFLOW: return finish(Outcome::Capacity);
			default: return finish(Outcome::VertexSetup);
		}
	}
	if (result.vertexCount % 2u != 0u || (!variableLength && result.vertexCount != vertices.size()))
		return finish(Outcome::Length);
	vertices = vertices.first(result.vertexCount);
	for (unsigned i = 0u; i < vertices.size(); i += 2u) {
		const auto &enter = vertices[i];
		const auto &exit = vertices[i + 1u];
		if (!enter.materialHitPoint.intoObject || exit.materialHitPoint.intoObject ||
				enter.meshIndex != exit.meshIndex || enter.glassMaterial != exit.glassMaterial)
			return finish(Outcome::InterfacePair);
		// 15sk BEGIN solve each sphere interface in its own triangle plane
		if (!useSphereManifold && (Dot(enter.ng, vertices.front().ng) < 1.f - 1e-5f ||
				Dot(enter.ng, exit.ng) > -1.f + 1e-5f))
			return finish(Outcome::NonParallel);
		// 15sk END solve each sphere interface in its own triangle plane
		// 15sh BEGIN record the first rejected interface
		for (auto *vertex : {&vertices[i], &vertices[i + 1u]}) {
			const auto &hit = vertex->materialHitPoint;
			const auto rejection = SMS15ruGlassRejection(*vertex->glassMaterial, hit, useSphereManifold);
			if (rejection == sms15sg::GlassRejection::None) {
				if (useSphereManifold && !sms15sj::PrepareVertex(*vertex))
					return finish(Outcome::VertexSetup);
				continue;
			}
			if (sphereAudit) {
				sphereAudit->RecordGlassRejection(rejection);
				// 15si BEGIN measure the exported normals at the rejected hit
				if (rejection == sms15sg::GlassRejection::ShadingNormal)
					sms15si::Record(*sphereAudit, vertex->meshIndex, hit.geometryN, hit.shadeN);
				// 15si END measure the exported normals at the rejected hit
			}
			return finish(Outcome::Material);
		}
		// 15sh END record the first rejected interface
	}
	// 15so BEGIN record why the first sampled sphere seed stopped
	mnee15rb::NewtonTerminalProjection terminalProjection;
	// 15sq BEGIN capture terminal transmission rejection for the first sphere seed
	mnee15rb::NewtonTerminalTransmission terminalTransmission;
	const auto prepareVertex = useSphereManifold ? sms15sj::PrepareVertex : nullptr;
	const bool optimize = sphereFaceFallback && !smsReferenceFaceSolver;
	bool converged;
	{
		const sms15tn::Scope timing(initialSearch ? sms15tn::InitialLockedNewton : sms15tn::StageCount);
		converged = mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, seed.time, vertices.data(),
			&result, wavelength, nullptr, 1e-5f, false, (sphereAudit || pairAudit) ? &terminalProjection : nullptr, true,
			prepareVertex, (sphereAudit || pairAudit || sphereFaceFallback) ? &terminalTransmission : nullptr,
			false, false, sphereAudit || pairAudit, optimize);
	}
	// The first solver leaves the last accepted chain in place. Retry on that chain
	// only when the projected face changed but the glass crossing side stayed the same.
	if (!converged && useSphereManifold && sphereFaceFallback &&
			terminalTransmission.outcome == mnee15rb::NEWTON_TRANS_PLANE) {
		if (stages)
			stages->usedFallback = true;
		const sms15tn::Scope timing(initialSearch ? sms15tn::InitialFallbackNewton : sms15tn::StageCount);
		mnee15rb::Result retry;
		retry.vertexCount = result.vertexCount;
		converged = mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, seed.time, vertices.data(),
			&retry, wavelength, nullptr, 1e-5f, false, nullptr, true, prepareVertex, nullptr, false, true, false, optimize);
		result = retry;
	}
	if (stages)
		stages->converged = converged;
	if (!converged) {
		if (pairAudit) {
			pairAudit->projection = terminalProjection;
			pairAudit->transmission = terminalTransmission;
			if (smsProfileSeedReplay && !smsProfileReflectedReplay &&
					terminalTransmission.outcome == mnee15rb::NEWTON_TRANS_PLANE) {
				// Measure recovery on a private chain. Keep the same mesh and entering/exiting side.
				std::vector<mnee15rb::Vertex> candidate(vertices.begin(), vertices.end());
				mnee15rb::Result retry;
				retry.vertexCount = result.vertexCount;
				if (!mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, seed.time,
						candidate.data(), &retry, wavelength, nullptr, 1e-5f, false, nullptr, true,
						useSphereManifold ? sms15sj::PrepareVertex : nullptr, nullptr, false, true))
					pairAudit->faceReplay = SMSFaceReplay::NewtonRejected;
				else if (useSphereManifold && !sms15sj::ValidTransmissionSides(candidate, origin, endpoint))
					pairAudit->faceReplay = SMSFaceReplay::SidesRejected;
				else {
					Spectrum retryTransmission;
					pairAudit->faceReplay = mnee15rb::AuditSolutionPath(device, candidate.size(), candidate.data(),
						origin, endpoint, wavelength, seed.time, &retryTransmission, nullptr, false) ?
						SMSFaceReplay::Valid : SMSFaceReplay::PathRejected;
					pairAudit->retryDirection = Normalize(candidate.front().p - origin);
				}
			}
			if (result.failure == mnee15rb::FAIL_PROGRESS) {
				pairAudit->stalledAudit = true;
				pairAudit->transmissionSides = sms15sj::ValidTransmissionSides(vertices, origin, endpoint);
				for (unsigned i = 0; i < vertices.size(); ++i) {
					const auto *previous = i ? &vertices[i - 1u] : nullptr;
					const auto segment = mnee15rb::TraceExpectedGlassSegment(device,
						previous ? previous->p : origin, vertices[i], seed.time, previous);
					if (!pairAudit->firstBlockedSegment && segment != mnee15rb::SOLUTION_SEGMENT_EXACT_TRIANGLE &&
							segment != mnee15rb::SOLUTION_SEGMENT_ADJACENT_TRIANGLE)
						pairAudit->firstBlockedSegment = i + 1u;
					float delta;
					const auto material = mnee15rb::AuditMaterialInterface(vertices.size(), i, vertices.data(),
						origin, endpoint, wavelength, nullptr, &delta, nullptr);
					if (!pairAudit->firstInvalidRefraction && (material != mnee15rb::MATERIAL_OK ||
							!(delta <= mnee15rb::SOLVER_THRESHOLD)))
						pairAudit->firstInvalidRefraction = i + 1u;
					pairAudit->maxDirectionDelta = std::max(pairAudit->maxDirectionDelta, delta);
				}
				if (!pairAudit->firstBlockedSegment && mnee15rb::TraceLightSegment(device,
						vertices.back().p, endpoint, vertices.back().meshIndex, seed.time) != mnee15rb::LIGHT_SEGMENT_CLEAR)
					pairAudit->firstBlockedSegment = vertices.size() + 1u;
			}
		}
		if (sphereAudit) {
			auto &counters = sms15so::counters[sphereAudit - sms15sg::regions];
			counters.Record(result, terminalProjection, terminalTransmission);
			// 15ss BEGIN replay both projectors on the same last accepted chain
			if (terminalTransmission.laterProjection == mnee15rb::PROJECTION_OK) {
				const auto replay = [&](const bool useLaterHit) {
					using Replay = sms15so::ReplayOutcome;
					std::vector<mnee15rb::Vertex> chain(vertices.begin(), vertices.end());
					mnee15rb::Result replayResult;
					replayResult.vertexCount = result.vertexCount;
					if (!mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, seed.time, chain.data(),
							&replayResult, wavelength, nullptr, 1e-5f, false, nullptr, true,
							useSphereManifold ? sms15sj::PrepareVertex : nullptr, nullptr, useLaterHit))
						return Replay::Newton;
					if (useSphereManifold && !sms15sj::ValidTransmissionSides(chain, origin, endpoint))
						return Replay::Sides;
					Spectrum replayTransmission;
					double replayNativeEventProduct;
					return mnee15rb::AuditSolutionPath(device, chain.size(), chain.data(), origin, endpoint,
							wavelength, seed.time, &replayTransmission, nullptr, false,
							nativeEventProduct ? &replayNativeEventProduct : nullptr) ? Replay::Valid : Replay::Path;
				};
				const auto control = replay(false);
				counters.RecordReplay(control, replay(true));
			}
			// 15ss END replay both projectors on the same last accepted chain
		}
		// 15sq END capture terminal transmission rejection for the first sphere seed
		return finish(Outcome::Newton);
	}
	// 15so END record why the first sampled sphere seed stopped
	if (useSphereManifold && !sms15sj::ValidTransmissionSides(vertices, origin, endpoint))
		return finish(Outcome::Validation);
	return finish(mnee15rb::AuditSolutionPath(device, vertices.size(), vertices.data(), origin, endpoint,
			wavelength, seed.time, &transmission, nullptr, false, nativeEventProduct) ?
			Outcome::Solved : Outcome::Validation);
	// 15sg END classify the first sphere seed using the production checks
}

// Probe the same smooth path branch with centered offsets along the sphere.
static void AuditSMSProfileGeometry(IntersectionDevice *device, SceneConstRef scene,
		const BSDF &receiver, const PathVolumeInfo &volume, const float time, const float wavelength,
		const Point &center, const float radius, const Point &endpoint,
		const std::span<const mnee15rb::Vertex> chain, const float smsGeometry, SMSSphereReplaySample &audit) {
	if (!(smsGeometry > 0.f) || !(radius > 0.f))
		return;
	const Point &origin = receiver.hitPoint.p;
	const Vector normal = Normalize(endpoint - center);
	Vector lightU, lightV;
	CoordinateSystem(normal, &lightU, &lightV);
	SMS15rnChain storage(chain.size());
	const std::span perturbed(storage.data(), chain.size());
	const auto receiverDirection = [&](const Vector &offset, Vector &direction) {
		const Point lightPoint = center + radius * Normalize(normal + offset / radius);
		std::copy(chain.begin(), chain.end(), perturbed.begin());
		mnee15rb::Result result;
		result.vertexCount = chain.size();
		if (!mnee15rb::NewtonSolve(device, scene, volume, receiver, lightPoint, time,
				perturbed.data(), &result, wavelength, nullptr, 1e-6f, false, nullptr, true,
				sms15sj::PrepareVertex))
			return false;
		Spectrum transmission;
		if (!std::equal(chain.begin(), chain.end(), perturbed.begin(), [](const auto &a, const auto &b) {
				return a.meshIndex == b.meshIndex && a.triangleIndex == b.triangleIndex &&
					a.materialHitPoint.intoObject == b.materialHitPoint.intoObject;
			}) || !sms15sj::ValidTransmissionSides(perturbed, origin, lightPoint) ||
				!mnee15rb::AuditSolutionPath(device, result.vertexCount, perturbed.data(), origin,
					lightPoint, wavelength, time, &transmission, nullptr, false))
			return false;
		direction = Normalize(perturbed.front().p - origin);
		return true;
	};
	const Vector axis = Normalize(chain.front().p - origin);
	for (unsigned i = 0; i < audit.finiteGeometryOverSMS.size(); ++i) {
		const float step = radius * (.008f * static_cast<float>(1u << i));
		Vector uPlus, uMinus, vPlus, vMinus;
		if (receiverDirection(step * lightU, uPlus) && receiverDirection(-step * lightU, uMinus) &&
				receiverDirection(step * lightV, vPlus) && receiverDirection(-step * lightV, vMinus)) {
			const Vector du = (uPlus - uMinus) / (2.f * step);
			const Vector dv = (vPlus - vMinus) / (2.f * step);
			audit.finiteGeometryOverSMS[i] = std::abs(Dot(Cross(du, dv), axis)) / smsGeometry;
		}
	}
}

static bool SameSMS15rnPath(const std::span<const mnee15rb::Vertex> reference,
		const std::span<const mnee15rb::Vertex> replay, const float tolerance,
		const bool preserveTriangle = false) {
	return std::equal(reference.begin(), reference.end(), replay.begin(), replay.end(), [&](const auto &a, const auto &b) {
		return a.meshIndex == b.meshIndex && (!preserveTriangle || a.triangleIndex == b.triangleIndex) &&
			a.materialHitPoint.intoObject == b.materialHitPoint.intoObject &&
			Dot(a.ng, b.ng) > 1.f - 1e-5f && Distance(a.p, b.p) <= tolerance;
	});
}

// 15rs BEGIN transport the camera-side spectral packet to the SMS receiver
static bool SMS15rsValidCameraLanes(const Spectrum *throughput, const unsigned lanes) {
	return lanes > 0u && lanes <= 8u && std::all_of(throughput, throughput + lanes, [](const Spectrum &lane) {
		return !lane.IsNaN() && !lane.IsInf() && !lane.IsNeg() &&
			MLHeroPathIsScalarSpectrum15ev(lane, 0.f);
	});
}
// 15rs END transport the camera-side spectral packet to the SMS receiver

// 15ru BEGIN spectral support shared by the SMS and native PATH proposals
static bool SMS15ruDispersive(const std::span<const mnee15rb::Vertex> vertices) {
	return std::any_of(vertices.begin(), vertices.end(), [](const mnee15rb::Vertex &vertex) {
		return vertex.glassMaterial->HasMLHeroDispersion(vertex.materialHitPoint);
	});
}

static bool SMS15ruMatteFactors(const BSDF &receiver, const Spectrum &response,
		const unsigned lanes, std::array<float, 8> &factors) {
	if (MLHeroPathIsScalarSpectrum15ev(response, 0.f)) {
		std::fill_n(factors.begin(), lanes, response.c[0]);
		return true;
	}
	const Spectrum kd = receiver.Albedo();
	for (unsigned i = 0u; i < lanes; ++i) {
		if (!MLHeroPathMatteLaneMultiplier15ev(kd, response, GetMLHeroWaveLengthAt(i), &factors[i]))
			return false;
	}
	return true;
}
// 15ru END spectral support shared by the SMS and native PATH proposals

// 15sa BEGIN HDRI sampling through clear, plane-parallel slabs
// 15sb BEGIN HDRI chain lengths from two to eight interfaces
struct SMS15sbEnvironmentCounters {
	std::atomic<unsigned long long> added{0u}, nativeWeighted{0u};
};

static std::array<SMS15sbEnvironmentCounters, 4> sms15sbEnvironmentCounters;

// 15sc BEGIN count contributions by camera-side and light-side chain length
static std::array<std::array<SMS15sbEnvironmentCounters, 4>, 4> sms15scCameraCounters;
// 15sc END count contributions by camera-side and light-side chain length
// 15sb END HDRI chain lengths from two to eight interfaces

// 15sd BEGIN diagnostics for dispersive HDRI paths on colored Matte
static std::array<SMS15sbEnvironmentCounters, 2> sms15sdSpectralCounters;
static constexpr unsigned long long SMS15sdPairBudget = 64u;
static std::atomic<unsigned long long> sms15sdRemaining{0u}, sms15sdCompared{0u};
static std::atomic<double> sms15sdTransportError{0.}, sms15sdEventMassError{0.};
// 15sd END diagnostics for dispersive HDRI paths on colored Matte

// 15se BEGIN HDRI Glossy2 with a spectral base and achromatic coating
static std::array<SMS15sbEnvironmentCounters, 2> sms15seGlossy2Counters;
static std::atomic<double> sms15seReceiverPdfError{0.};

static bool SMS15seGlossy2Receiver(const BSDF &receiver) {
	if (receiver.GetMaterialType() != GLOSSY2 || receiver.IsShadowCatcher() ||
			receiver.hitPoint.throughShadowTransparency || !receiver.hitPoint.intoObject ||
			receiver.hitPoint.interiorVolume || receiver.hitPoint.exteriorVolume)
		return false;
	const auto &glossy = static_cast<const Glossy2Material &>(receiver.GetSceneObject().GetMaterial());
	const auto &hit = receiver.hitPoint;
	return MNEE15rbMeshFilmOpaque(glossy, hit) &&
		MNEE15rbConstantTexture(glossy.GetKd()) && MNEE15rbConstantTexture(glossy.GetKs()) &&
		MNEE15rbConstantTexture(glossy.GetKa()) && MNEE15rbConstantTexture(glossy.GetDepth()) &&
		MNEE15rbConstantTexture(glossy.GetNu()) && MNEE15rbConstantTexture(glossy.GetNv()) &&
		MNEE15rbConstantTexture(glossy.GetIndex()) &&
		MLHeroPathIsScalarSpectrum15ev(glossy.GetKs()->GetSpectrumValue(hit), 0.f) &&
		MLHeroPathIsScalarSpectrum15ev(glossy.GetKa()->GetSpectrumValue(hit), 0.f) &&
		!receiver.Albedo().Black();
}

// 15sv BEGIN admit opaque, surface-only Metal2 receivers
static bool SMS15svMetal2Receiver(const BSDF &receiver) {
	return receiver.GetMaterialType() == METAL2 && !receiver.IsShadowCatcher() &&
		!receiver.hitPoint.throughShadowTransparency && !receiver.hitPoint.interiorVolume &&
		!receiver.hitPoint.exteriorVolume &&
		MNEE15rbMeshFilmOpaque(receiver.GetSceneObject().GetMaterial(), receiver.hitPoint);
}
// 15sv END admit opaque, surface-only Metal2 receivers

static bool SMS15svReceiverFactors(const BSDF &receiver, const Vector &direction,
		const BSDFEvent event, const Spectrum &response, const unsigned lanes, std::array<float, 8> &factors) {
	if (response.Black())
		return false;
	if (receiver.GetMaterialType() == MATTE)
		return event == (DIFFUSE | REFLECT) && SMS15ruMatteFactors(receiver, response, lanes, factors);
	if (event != (GLOSSY | REFLECT))
		return false;
	// 15sv BEGIN use the spectral conductor evaluator for Metal2
	if (receiver.GetMaterialType() == METAL2) {
		bool laneOK[8] = {};
		return MLHeroPathMetal2Lanes15ev(receiver, direction, false, lanes, 1.f, laneOK, factors.data());
	}
	// 15sv END use the spectral conductor evaluator for Metal2
	// Evaluate returns f*cos. The shared Glossy2 helper takes a unit PDF
	// here, whereas PATH's sampled continuation supplies the mixture PDF.
	for (unsigned i = 0u; i < lanes; ++i) {
		if (!MLHeroPathGlossy2LaneMultiplier15ev(receiver, direction, 1.f, event,
				response, GetMLHeroWaveLengthAt(i), &factors[i]))
			return false;
	}
	return true;
}
// 15se END HDRI Glossy2 with a spectral base and achromatic coating

// 15ta BEGIN single rough Metal2 reflection for analytic lights
static std::atomic<unsigned long long> smsMetalSeeds15ta{0}, smsMetalSolved15ta{0},
	smsMetalAdded15ta{0}, smsMetalNative15ta{0};
static std::atomic<unsigned long long> smsMetalSphereSeeds15tc{0}, smsMetalSphereSolved15tc{0},
	smsMetalSphereAdded15tc{0}, smsMetalSphereNative15tc{0};

// 15tc BEGIN express both proposals in receiver solid angle times emitter area
static bool SMSMetalLight15tc(const LightSourceType type) {
	return type == TYPE_POINT || type == TYPE_SPHERE;
}

static bool SMSMetalSphereDensities15tc(const SphereLight &light, const Point &center,
		const BSDF &metal, const Point &endpoint,
		double &geometry, double &nativeEndpointPdf) {
	const double pdfW = light.DirectPdfW(metal.hitPoint.p);
	const Vector radial = endpoint - center;
	const float length = radial.Length();
	if (!(length > 0.f) || fabsf(length - light.radius) > 8.f * MachineEpsilon::E(endpoint))
		return false;
	const Vector toEndpoint = endpoint - metal.hitPoint.p;
	const double distanceSquared = toEndpoint.LengthSquared();
	if (!(distanceSquared > 0.))
		return false;
	const double cosine = Dot(radial / length, -toEndpoint) / std::sqrt(distanceSquared);
	if (!(cosine > 0.))
		return false;
	geometry = cosine / distanceSquared;
	nativeEndpointPdf = pdfW * geometry;
	return nativeEndpointPdf > 0. && std::isfinite(nativeEndpointPdf);
}
// 15tc END express both proposals in receiver solid angle times emitter area

static unsigned SMSMetalReflectors15ta(SceneConstRef scene, vector<unsigned> *indices = nullptr) {
	const auto &objects = scene.GetObjects();
	unsigned count = 0u;
	for (unsigned i = 0u; i < objects.GetSize(); ++i) {
		if (sms15ta::EligibleObject(objects.GetSceneObject(i))) {
			++count;
			if (indices)
				indices->push_back(i);
		}
	}
	return count;
}

static double SMSMetalNativeWeight15ta(IntersectionDevice *device, SceneConstRef scene,
		const PointLight &light, const float time, const BSDF &receiver,
		const float receiverPdf, const BSDF &metal, const float lightPickPdf,
		const Ray &shadowRay, const unsigned lanes) {
	const auto &object = metal.GetSceneObject();
	if (!sms15ta::EligibleObject(object) || !SMS15svMetal2Receiver(metal))
		return 1.;
	const unsigned mesh = scene.GetObjects().GetSceneObjectIndex(object);
	const unsigned count = SMSMetalReflectors15ta(scene);
	if (!count)
		return 1.;
	const auto &strategy = scene.GetLightSources().GetIlluminateLightStrategy();
	const Normal n = receiver.hitPoint.intoObject ? receiver.hitPoint.shadeN : -receiver.hitPoint.shadeN;
	const float smsLightPick = strategy.SampleLightPdf(light, receiver.hitPoint.p, n, false);
	if (!(smsLightPick > 0.f))
		return 1.;

	const Point center = sms15ta::Position(light);
	const bool sphere = light.GetType() == TYPE_SPHERE;
	const Point position = sphere ? shadowRay(shadowRay.maxt) : center;
	double smsEndpointPdf = 1., nativeEndpointPdf = 1.;
	if (sphere) {
		const auto &sphereLight = static_cast<const SphereLight &>(light);
		double geometry;
		if (!SMSMetalSphereDensities15tc(sphereLight, center, metal, position,
				geometry, nativeEndpointPdf))
			return 1.;
		smsEndpointPdf = 1.f / (4.f * M_PI * (sphereLight.radius * sphereLight.radius));
	}
	sms15ta::Connection actual, replay;
	actual.bsdf = metal;
	Vector axis;
	if (!sms15ta::Seed(device, scene, receiver, position, time, mesh, replay, axis) ||
		!sms15ta::Slopes(receiver.hitPoint.p, position, axis, actual) ||
		!sms15ta::Replays(device, scene, receiver, position, time, mesh, axis, actual, replay))
		return 1.;

	float metalFactors[8];
	bool laneOK[8];
	if (!MLHeroPathMetal2Lanes15ev(metal, shadowRay.d, false, lanes, 1.f, laneOK, metalFactors))
		return 1.;
	const double smsPdf = sms15ta::PdfW(receiver.hitPoint.p, actual) * smsLightPick * smsEndpointPdf / count;
	const double nativePdf = static_cast<double>(receiverPdf) * lightPickPdf * nativeEndpointPdf;
	return MNEE15rbPowerWeight(nativePdf, smsPdf);
}

static void AddSMSMetalReflection15ta(IntersectionDevice *device, SceneConstRef scene,
		const float time, const BSDF &receiver, const float lightU, const float objectU,
		const float slopeU, const float slopeV, const float endpointU, const float endpointV,
		const float passThrough, const Spectrum *throughput, const unsigned lanes, SampleResult &sample,
		const bool diagnostics, SMSFilm15tf *isolated) {
	const auto &strategy = scene.GetLightSources().GetIlluminateLightStrategy();
	const Normal n = receiver.hitPoint.intoObject ? receiver.hitPoint.shadeN : -receiver.hitPoint.shadeN;
	float lightPickPdf;
	const auto source = strategy.SampleLights(scene, lightU, receiver.hitPoint.p, n, false, &lightPickPdf);
	if (!source || !(lightPickPdf > 0.f) || !SMSMetalLight15tc(source->GetType()))
		return;
	vector<unsigned> reflectors;
	const unsigned count = SMSMetalReflectors15ta(scene, &reflectors);
	if (!count)
		return;
	const unsigned mesh = reflectors[Min(static_cast<unsigned>(objectU * count), count - 1u)];
	const auto &light = static_cast<const PointLight &>(*source);
	const Point center = sms15ta::Position(light);
	const auto *sphere = light.GetType() == TYPE_SPHERE ? static_cast<const SphereLight *>(&light) : nullptr;
	Point position = center;
	Spectrum emission;
	float sphereAreaPdf = 1.f;
	if (sphere) {
		if (!(sphere->radius > 0.f))
			return;
		Ray emitted;
		float emissionPdf;
		emission = sphere->Emit(scene, time, endpointU, endpointV, .5f, .5f, passThrough,
			emitted, emissionPdf, &sphereAreaPdf);
		position = emitted.o;
		if (emission.Black() || !(sphereAreaPdf > 0.f) || !std::isfinite(sphereAreaPdf))
			return;
	}

	Vector axis;
	sms15ta::Connection solved;
	if (!sms15ta::Seed(device, scene, receiver, position, time, mesh, solved, axis) || slopeU <= 0.f)
		return;
	if (diagnostics)
		(sphere ? smsMetalSphereSeeds15tc : smsMetalSeeds15ta).fetch_add(1u, std::memory_order_relaxed);
	const float radius = sqrtf(solved.roughness * (1.f - slopeU) / slopeU);
	const float angle = 2.f * M_PI * slopeV;
	const mnee15rb::Vec2 slope(radius * cosf(angle), radius * sinf(angle));
	const sms15ta::Connection seed = solved;
	if (!sms15ta::Solve(device, scene, receiver, position, time, mesh, axis, slope, solved) ||
		!SMS15svMetal2Receiver(solved.bsdf) ||
		!sms15ta::Replays(device, scene, receiver, position, time, mesh, axis, solved, seed))
		return;
	if (diagnostics)
		(sphere ? smsMetalSphereSolved15tc : smsMetalSolved15ta).fetch_add(1u, std::memory_order_relaxed);

	const Vector receiverDirection = Normalize(solved.bsdf.hitPoint.p - receiver.hitPoint.p);
	float receiverPdf;
	BSDFEvent event;
	const Spectrum response = receiver.Evaluate(receiverDirection, &event, &receiverPdf);
	std::array<float, 8> matteFactors;
	if (!(receiverPdf > 0.f) ||
		!SMS15svReceiverFactors(receiver, receiverDirection, event, response, lanes, matteFactors))
		return;
	Ray shadowRay;
	double geometry, nativeEndpointPdf = 1.;
	if (sphere) {
		const Point origin = solved.bsdf.GetRayOrigin(position - solved.bsdf.hitPoint.p);
		const Vector toEndpoint = position - origin;
		const float distance = toEndpoint.Length();
		if (!(distance > 0.f))
			return;
		shadowRay = Ray(origin, toEndpoint / distance, 0.f, distance, time);
		if (!SMSMetalSphereDensities15tc(*sphere, center, solved.bsdf, position,
				geometry, nativeEndpointPdf))
			return;
	} else {
		float distanceSquared;
		emission = light.Illuminate(scene, solved.bsdf, time, 0.f, 0.f, passThrough,
			shadowRay, distanceSquared);
		if (!(distanceSquared > 0.f))
			return;
		geometry = 1. / distanceSquared;
	}
	float metalFactors[8];
	bool laneOK[8];
	BSDFEvent metalEvent;
	float metalPdf;
	if (emission.Black() ||
		solved.bsdf.Evaluate(shadowRay.d, &metalEvent, &metalPdf).Black() ||
		metalEvent != (GLOSSY | REFLECT) ||
		!MLHeroPathMetal2Lanes15ev(solved.bsdf, shadowRay.d, false, lanes, 1.f, laneOK, metalFactors))
		return;

	PathVolumeInfo volume;
	RayHit shadowHit;
	BSDF blocker;
	Spectrum visibility;
	const float initMint = shadowRay.mint;
	if (scene.Intersect(device, EYE_RAY | SHADOW_RAY, &volume, passThrough,
			&shadowRay, &shadowHit, &blocker, &visibility, nullptr, nullptr, true) ||
		shadowRay.mint != initMint || visibility != Spectrum(1.f) ||
		volume.HasCurrentVolume() || volume.GetListSize() != 0u)
		return;

	const BSDF &metal = solved.bsdf;
	const Normal metalNormal = metal.hitPoint.intoObject ? metal.hitPoint.shadeN : -metal.hitPoint.shadeN;
	const float nativeLightPick = strategy.SampleLightPdf(light, metal.hitPoint.p, metalNormal, false);
	const double nativePdf = static_cast<double>(receiverPdf) * nativeLightPick * nativeEndpointPdf;
	const double smsPdf = sms15ta::PdfW(receiver.hitPoint.p, solved) * lightPickPdf * sphereAreaPdf / count;
	if (!(smsPdf > 0.))
		return;
	const double factor = MNEE15rbPowerWeight(smsPdf, nativePdf) * geometry / smsPdf;
	float spectrum[8] = {};
	for (unsigned i = 0u; i < lanes; ++i)
		spectrum[i] = throughput[i].c[0] * matteFactors[i] * metalFactors[i] * factor *
			MLHeroPathRGBIllumSample15ev(emission, GetMLHeroWaveLengthAt(i));
	const Spectrum rgb = MLHeroPathReconstructEndpoint15ev(lanes, spectrum, true);
	if (rgb.IsNaN() || rgb.IsInf())
		return;
	// This is an indirect diffuse contribution at the camera's Matte vertex.
	AddSMSReflection15tf(sample, isolated, light.GetID(), rgb,
		INV_PI * AbsDot(receiver.hitPoint.shadeN, receiverDirection));
	if (diagnostics)
		(sphere ? smsMetalSphereAdded15tc : smsMetalAdded15ta).fetch_add(1u, std::memory_order_relaxed);
}
// 15ta END single rough Metal2 reflection for analytic lights


// 15td BEGIN one reflection at a flat ideal-glass interface
static std::atomic<unsigned long long> smsGlassReflectPoint15td{0}, smsGlassReflectSphere15td{0};

static bool SMSGlassReflectionObject15td(const SceneObject &object) {
	const auto &material = object.GetMaterial();
	return material.GetType() == GLASS && !material.GetBumpTexture() &&
		object.GetExtMesh().GetBevelRadius() == 0.f;
}

static void AddSMSGlassReflection15td(IntersectionDevice *device, SceneConstRef scene,
		const float time, const BSDF &receiver, const float lightU, const float triangleU,
		const float endpointU, const float endpointV, const float passThrough,
		const Spectrum *throughput, const unsigned lanes, SampleResult &sample,
		const bool diagnostics, SMSFilm15tf *isolated) {
	float lightPickPdf;
	const auto source = scene.GetLightSources().GetEmitLightStrategy().SampleLights(scene, lightU, &lightPickPdf);
	if (!source || !(lightPickPdf > 0.f) || !SMSMetalLight15tc(source->GetType()))
		return;

	const auto &objects = scene.GetObjects();
	size_t triangleCount = 0u;
	for (unsigned i = 0; i < objects.GetSize(); ++i) {
		const auto &object = objects.GetSceneObject(i);
		if (SMSGlassReflectionObject15td(object))
			triangleCount += object.GetExtMesh().GetTotalTriangleCount();
	}
	if (!triangleCount)
		return;
	size_t triangle = Min(static_cast<size_t>(static_cast<double>(triangleU) * triangleCount), triangleCount - 1u);
	unsigned meshIndex = 0u;
	for (; meshIndex < objects.GetSize(); ++meshIndex) {
		const auto &object = objects.GetSceneObject(meshIndex);
		if (!SMSGlassReflectionObject15td(object))
			continue;
		const size_t count = object.GetExtMesh().GetTotalTriangleCount();
		if (triangle < count)
			break;
		triangle -= count;
	}

	const auto &mesh = objects.GetSceneObject(meshIndex).GetExtMesh();
	Transform toWorld;
	mesh.GetLocal2World(time, toWorld);
	const Normal normal = mesh.GetGeometryNormal(toWorld, triangle);
	if (mesh.HasNormals()) {
		for (unsigned i = 0; i < 3u; ++i)
			if ((Vector(mesh.GetShadeNormal(toWorld, triangle, i)) - Vector(normal)).LengthSquared() > 1e-10f)
				return;
	}
	const Point anchor = mesh.GetVertex(toWorld, mesh.GetTriangles()[triangle].v[0]);

	const auto &light = static_cast<const PointLight &>(*source);
	const auto *sphere = light.GetType() == TYPE_SPHERE ? static_cast<const SphereLight *>(&light) : nullptr;
	if (sphere && !(sphere->radius > 0.f))
		return;
	Ray emitted;
	float emissionPdf, areaPdf;
	const Spectrum intensity = light.Emit(scene, time, endpointU, endpointV, .5f, .5f, passThrough,
		emitted, emissionPdf, &areaPdf);
	if (intensity.Black() || !(areaPdf > 0.f) || !std::isfinite(areaPdf))
		return;

	// Reflect the source point in the plane. The virtual source has unit
	// area Jacobian, and its distance includes both real path segments.
	const Point endpoint = emitted.o;
	const float endpointSide = Dot(endpoint - anchor, normal);
	const float receiverSide = Dot(receiver.hitPoint.p - anchor, normal);
	if (!(endpointSide * receiverSide > 0.f))
		return;
	const Point virtualSource = endpoint - 2.f * endpointSide * Vector(normal);
	const Vector toVirtual = virtualSource - receiver.hitPoint.p;
	const float distanceSquared = toVirtual.LengthSquared();
	if (!(distanceSquared > 0.f) || !std::isfinite(distanceSquared))
		return;
	const Point target = receiver.hitPoint.p + (receiverSide / (receiverSide + endpointSide)) * toVirtual;
	sms15ta::Connection connection;
	if (!sms15ta::Trace(device, scene, receiver, target, time, meshIndex, connection) ||
		connection.hit.triangleIndex != triangle)
		return;
	const auto &glass = connection.bsdf;
	const auto &material = static_cast<const GlassMaterial &>(glass.GetSceneObject().GetMaterial());
	if (!MNEE15rbMeshFilmOpaque(material, glass.hitPoint))
		return;

	const Vector receiverDirection = Normalize(toVirtual);
	BSDFEvent event;
	float receiverPdf;
	const Spectrum response = receiver.Evaluate(receiverDirection, &event, &receiverPdf);
	std::array<float, 8> matte;
	if (!SMS15svReceiverFactors(receiver, receiverDirection, event, response, lanes, matte))
		return;

	const Vector toLight = endpoint - glass.GetRayOrigin(endpoint - glass.hitPoint.p);
	const float distance = toLight.Length();
	if (!(distance > 0.f))
		return;
	const Vector towardLight = toLight / distance;
	const float emitterCosine = sphere ? Dot(emitted.d, -towardLight) : 1.f;
	if (!(emitterCosine > 0.f))
		return;
	constexpr BSDFEvent reflect = static_cast<BSDFEvent>(SPECULAR | REFLECT);
	float values[8] = {};
	const double factor = emitterCosine * static_cast<double>(triangleCount) /
		(static_cast<double>(distanceSquared) * areaPdf * lightPickPdf);
	for (unsigned lane = 0u; lane < lanes; ++lane) {
		const float wavelength = GetMLHeroWaveLengthAt(lane);
		Spectrum value;
		if (!glass.EvaluateMLHeroGlassSampleAtWaveLength(towardLight, reflect, 1.f, wavelength, &value))
			return;
		const float fresnel = mlhero15sy::SampleGlassColor(value, wavelength, MLHeroPathBasisCompensatedReflectance15ev);
		values[lane] = throughput[lane].c[0] * matte[lane] * fresnel * factor *
			MLHeroPathRGBIllumSample15ev(intensity, wavelength);
	}
	const Spectrum rgb = MLHeroPathReconstructEndpoint15ev(lanes, values, true);
	if (rgb.Black() || rgb.IsNaN() || rgb.IsInf())
		return;
	Ray shadowRay(glass.GetRayOrigin(towardLight), towardLight, 0.f, distance, time);
	const float mint = shadowRay.mint;
	PathVolumeInfo volume;
	RayHit shadowHit;
	BSDF blocker;
	Spectrum visibility;
	if (scene.Intersect(device, EYE_RAY | SHADOW_RAY, &volume, passThrough,
			&shadowRay, &shadowHit, &blocker, &visibility, nullptr, nullptr, true) ||
		shadowRay.mint != mint || visibility != Spectrum(1.f) ||
		volume.HasCurrentVolume() || volume.GetListSize() != 0u)
		return;

	// Analytic point/sphere lights have no native PATH surface hit, and
	// direct-light sampling at the delta glass vertex is disabled.
	AddSMSReflection15tf(sample, isolated, light.GetID(), rgb,
		INV_PI * AbsDot(receiver.hitPoint.shadeN, receiverDirection));
	if (diagnostics)
		(sphere ? smsGlassReflectSphere15td : smsGlassReflectPoint15td).fetch_add(1u, std::memory_order_relaxed);
}
// 15td END one reflection at a flat ideal-glass interface



static bool SMS15sbTraceEnvironmentSlabs(IntersectionDevice *device, SceneConstRef scene,
		const BSDF &receiver, const Vector &direction, const float time,
		std::span<mnee15rb::Vertex> &vertices, Spectrum &transmission, double &eventMass) {
	struct SpectralScope {
		SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
		~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
	} spectralScope;
	PathVolumeInfo volume;
	const float wavelength = GetMLHeroWaveLengthAt(0u);
	const float infinite = std::numeric_limits<float>::infinity();
	Ray ray(receiver.GetRayOrigin(direction), direction, 0.f, infinite, time);
	RayHit hit;
	unsigned vertexCount = 0u;
	while (device->TraceRay(&ray, &hit)) {
		if (vertexCount + 2u > vertices.size())
			return false;
		const BSDF entry(false, false, scene, ray, hit, .5f, &volume);
		auto &front = vertices[vertexCount];
		if (!entry.hitPoint.intoObject || entry.GetSceneObject().GetExtMesh().GetBevelRadius() > 0.f ||
				!mnee15rb::SetupVertex(entry, hit.meshIndex, wavelength, &front) ||
				!SMS15ruSupportedGlass(*front.glassMaterial, front.materialHitPoint))
			return false;

		// Each complete pair restores the original direction. Only the ray
		// origin changes, so the endpoint solid-angle Jacobian is one.
		const float cosIn = -Dot(direction, front.ng);
		const Vector tangent = (direction + cosIn * front.ng) / front.eta;
		const float cosSquared = 1.f - tangent.LengthSquared();
		if (!(cosIn > DEFAULT_COS_EPSILON_STATIC) || !(cosSquared > 0.f))
			return false;
		const Vector inside = Normalize(tangent - sqrtf(cosSquared) * front.ng);
		volume.Update(static_cast<BSDFEvent>(SPECULAR | TRANSMIT), entry);
		ray = Ray(entry.GetRayOrigin(inside), inside, 0.f, infinite, time);
		if (!device->TraceRay(&ray, &hit) || hit.meshIndex != front.meshIndex)
			return false;
		const BSDF exit(false, false, scene, ray, hit, .5f, &volume);
		auto &back = vertices[vertexCount + 1u];
		if (exit.hitPoint.intoObject || !mnee15rb::SetupVertex(exit, hit.meshIndex, wavelength, &back) ||
				back.glassMaterial != front.glassMaterial || (front.ng + back.ng).LengthSquared() > 1e-10f ||
				!SMS15ruSupportedGlass(*back.glassMaterial, back.materialHitPoint))
			return false;

		volume.Update(static_cast<BSDFEvent>(SPECULAR | TRANSMIT), exit);
		ray = Ray(exit.GetRayOrigin(direction), direction, 0.f, infinite, time);
		vertexCount += 2u;
	}
	if (!vertexCount)
		return false;
	vertices = vertices.first(vertexCount);

	transmission = Spectrum(1.f);
	eventMass = 1.;
	const Point endpoint = vertices.back().p + direction;
	for (unsigned i = 0u; i < vertices.size(); ++i) {
		Spectrum factor;
		float delta;
		mnee15rb::GlassInterfaceAudit audit;
		if (mnee15rb::AuditMaterialInterface(vertices.size(), i, vertices.data(),
				receiver.hitPoint.p, endpoint, wavelength, &factor, &delta, &audit) != mnee15rb::MATERIAL_OK ||
				!(delta <= mnee15rb::SOLVER_THRESHOLD) || !MLHeroPathIsScalarSpectrum15ev(factor, 0.f))
			return false;
		transmission *= factor;
		eventMass *= audit.nativeEventMass;
	}
	return true;
}

// 15sz BEGIN share the solid-angle proposal with the finite Sun disc
enum : unsigned { CAUSTIC_HDRI_15SZ = 1u, CAUSTIC_SUN_15SZ = 2u };

static unsigned DirectionalCausticType15sz(const LightSourceType type) {
	return type == TYPE_IL ? CAUSTIC_HDRI_15SZ : (type == TYPE_SUN ? CAUSTIC_SUN_15SZ : 0u);
}

static bool SunProposalContains15sz(const LightSource &light, const Vector &direction) {
	if (light.GetType() != TYPE_SUN)
		return true;
	// Match the support check of SunLight::Illuminate on both MIS techniques.
	float axis[3], cosThetaMax;
	static_cast<const SunLight &>(light).GetPreprocessedData(axis, nullptr, nullptr,
		nullptr, nullptr, nullptr, &cosThetaMax, nullptr);
	return Dot(direction, Vector(axis[0], axis[1], axis[2])) > cosThetaMax;
}

static std::atomic<unsigned long long> sunCausticsAdded15sz{0}, sunNativeWeighted15sz{0};
static std::atomic<unsigned> sunLongestCamera15sz{0}, sunLongestLight15sz{0};
// 15sz END share the solid-angle proposal with the finite Sun disc

static void SMS15saAddEnvironment(IntersectionDevice *device, SceneConstRef scene,
		const BSDF &receiver, const LightSource &light, const float lightPickPdf, const float time,
		const float u0, const float u1, const Spectrum *cameraThroughput, const unsigned lanes,
		SampleResult &sample, const bool diagnostics, const unsigned vertexBudget,
		const unsigned cameraInterfaces, const bool afterDispersionSnapshot, SMSFilm15tf *isolated) {
	if (!light.IsVisibleIndirectSpecular())
		return;
	Ray proposal;
	float environmentPdfW;
	const Spectrum emission = light.Illuminate(scene, receiver, time, u0, u1, .5f, proposal, environmentPdfW);
	if (emission.Black() || !(environmentPdfW > 0.f) || !std::isfinite(environmentPdfW))
		return;
	// 15sz: keep the forward and native Sun support identical at the disc boundary.
	const bool sun = light.GetType() == TYPE_SUN;
	if (sun && static_cast<const SunLight &>(light).GetRadiance(scene, &receiver, -proposal.d).Black())
		return;
	SMS15rnChain storage(vertexBudget);
	std::span<mnee15rb::Vertex> slab(storage.data(), vertexBudget);
	Spectrum transmission;
	double eventMass;
	if (!SMS15sbTraceEnvironmentSlabs(device, scene, receiver, proposal.d, time, slab, transmission, eventMass))
		return;

	BSDFEvent event;
	float receiverPdfW;
	const Spectrum response = receiver.Evaluate(proposal.d, &event, &receiverPdfW);
	// 15sd BEGIN keep one wavelength for dispersive geometry and film
	const bool lightDispersive = SMS15ruDispersive(slab);
	const unsigned activeLanes = lightDispersive ? 1u : lanes;
	std::array<float, 8> receiverFactors;
	if (!SMS15svReceiverFactors(receiver, proposal.d, event, response, activeLanes, receiverFactors))
		return;
	const double smsPdfW = static_cast<double>(environmentPdfW) * lightPickPdf * SMS15rnSelectionProbability;
	const double nativePdfW = receiverPdfW * eventMass;
	const double factor = transmission.c[0] * MNEE15rbPowerWeight(smsPdfW, nativePdfW) / smsPdfW;
	float values[8]{};
	for (unsigned i = 0u; i < activeLanes; ++i)
		values[i] = cameraThroughput[i].c[0] * receiverFactors[i] * factor *
			MLHeroPathRGBIllumSample15ev(emission, GetMLHeroWaveLengthAt(i));
	const auto rgb = MLHeroPathReconstructEndpoint15ev(activeLanes, values, true);
	// 15sd END keep one wavelength for dispersive geometry and film
	if (!rgb.IsNaN() && !rgb.IsInf()) {
		AddSMSDirect15tf(sample, isolated, light.GetID(), event, rgb);
		// 15sd BEGIN preserve CIE radiance after a camera-side collapse
		if (afterDispersionSnapshot)
			MLHeroPathContinuationRecord15ev(light.GetID(), rgb);
		// 15sz BEGIN record actual Sun contributions separately from HDRI
		if (sun) {
			if (diagnostics) {
				sunCausticsAdded15sz.fetch_add(1u, std::memory_order_relaxed);
				AtomicMaxMNEE15rb(sunLongestCamera15sz, cameraInterfaces);
				AtomicMaxMNEE15rb(sunLongestLight15sz, static_cast<unsigned>(slab.size()));
			}
			return;
		}
		// 15sz END record actual Sun contributions separately from HDRI
		if (diagnostics && receiver.GetMaterialType() == MATTE && (lightDispersive || afterDispersionSnapshot) &&
				!MLHeroPathIsScalarSpectrum15ev(response, 0.f))
			sms15sdSpectralCounters[afterDispersionSnapshot].added.fetch_add(1u, std::memory_order_relaxed);
		// 15sd END preserve CIE radiance after a camera-side collapse
		if (diagnostics) {
			if (receiver.GetMaterialType() == GLOSSY2)
				sms15seGlossy2Counters[afterDispersionSnapshot].added.fetch_add(1u, std::memory_order_relaxed);
			SMS15sfRecordLength(cameraInterfaces, slab.size(), false);
			const auto lightIndex = slab.size() / 2u - 1u;
			if (lightIndex < sms15sbEnvironmentCounters.size()) {
				sms15sbEnvironmentCounters[lightIndex].added.fetch_add(1u, std::memory_order_relaxed);
				if (SMS15smHasSlabBin(cameraInterfaces, sms15scCameraCounters.size()))
					sms15scCameraCounters[cameraInterfaces / 2u - 1u][lightIndex].added.fetch_add(1u, std::memory_order_relaxed);
			} else
				sms15sfHdrLongAdded.fetch_add(1u, std::memory_order_relaxed);
		}
	}
}
// 15sa END HDRI sampling through clear, plane-parallel slabs

// 15th BEGIN deterministic SMS for glass transmission, one side reflection and transmission.
struct SMSGlassSideCounters15th {
    std::array<std::atomic<unsigned long long>, 2> added{}, nativeTaken{};
};

static SMSGlassSideCounters15th smsGlassSide15th;
// 15ti BEGIN analytic sphere endpoints share the planar glass solver.
static std::array<std::atomic<unsigned long long>, 2> smsGlassSideSphereAdded15ti;
// 15tj BEGIN account for actual multi-slab and stochastic starts.
static std::array<std::atomic<unsigned long long>, 2> smsGlassStackAdded15tj;
static std::atomic<unsigned> smsGlassStackLongest15tj;
static std::atomic<unsigned long long> smsStartAttempts15tj;
// 15tj END
// 15ti END

static void CollectSMSGlassSideBoxes15th(SceneConstRef scene, std::vector<sms15th::Box> *boxes,
        std::vector<std::vector<unsigned>> *paneComponents) {
    const auto &objects = scene.GetObjects();
    for (unsigned index = 0; index < objects.GetSize(); ++index) {
        const auto &object = objects.GetSceneObject(index);
        if (!SMSGlassReflectionObject15td(object))
            continue;
        const auto &mesh = object.GetExtMesh();
        if (mesh.GetType() == TYPE_EXT_TRIANGLE_MOTION)
            continue;
        const auto &glass = static_cast<const GlassMaterial &>(object.GetMaterial());
        if (glass.GetInteriorVolume() || glass.GetExteriorVolume() ||
                !MNEE15rbConstantTexture(glass.GetInteriorIOR()) ||
                !MNEE15rbConstantTexture(glass.GetExteriorIOR()) ||
                !MNEE15rbConstantTexture(glass.GetCauchyB()))
            continue;

        // 15tk BEGIN recover closed panes exported as disconnected islands in a single mesh.
        Transform toWorld;
        mesh.GetLocal2World(0.f, toWorld);
        const auto vertexCount = mesh.GetTotalVertexCount();
        const auto triangleCount = mesh.GetTotalTriangleCount();
        const auto *triangles = mesh.GetTriangles();
        std::vector<unsigned> parent(vertexCount);
        std::iota(parent.begin(), parent.end(), 0u);
        const auto root = [&](unsigned i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };

        // Blender can duplicate positions at split normals and UV seams.
        // Match exact positions for component detection without welding the render mesh.
        std::vector<Point> positions;
        positions.reserve(vertexCount);
        std::map<std::tuple<float, float, float>, unsigned> coincident;
        for (unsigned i = 0; i < vertexCount; ++i) {
            const Point p = mesh.GetVertex(toWorld, i);
            positions.push_back(p);
            if (mnee15rb::Finite(p))
                parent[i] = coincident.try_emplace(std::make_tuple(p.x, p.y, p.z), i).first->second;
        }
        for (unsigned i = 0; i < triangleCount; ++i) {
            const auto &v = triangles[i].v;
            const unsigned first = root(v[0]);
            parent[root(v[1])] = first;
            parent[root(v[2])] = first;
        }

        if (paneComponents) {
            auto &objectComponents = (*paneComponents)[index];
            objectComponents.resize(triangleCount);
            for (unsigned i = 0; i < triangleCount; ++i)
                objectComponents[i] = root(triangles[i].v[0]);
        }
        if (!boxes)
            continue;

        struct Component {
            sms15th::Box box;
            unsigned planes = 0u;
        };
        std::map<unsigned, Component> components;
        for (unsigned i = 0; i < triangleCount; ++i) {
            const auto first = triangles[i].v[0];
            auto &component = components.try_emplace(root(first), Component{{index, {}}, 0u}).first->second;
            auto &planes = component.box.planes;
            unsigned &count = component.planes;
            if (count > planes.size())
                continue;
            const auto normal = mesh.GetGeometryNormal(toWorld, i);
            const auto &point = positions[first];
            if (!mnee15rb::Finite(point) || !mnee15rb::Finite(Vector(normal))) {
                count = planes.size() + 1u;
                continue;
            }
            const auto end = planes.begin() + count;
            const auto existing = std::find_if(planes.begin(), end, [&](const auto &plane) {
                return (Vector(plane.normal) - Vector(normal)).LengthSquared() <= 1e-10f &&
                    std::abs(plane.Distance(point)) <= MachineEpsilon::E(point);
            });
            if (existing == end) {
                if (count < planes.size())
                    planes[count] = {point, normal};
                ++count;
            }
        }
        for (const auto &entry : components)
            if (entry.second.planes == entry.second.box.planes.size())
                boxes->push_back(entry.second.box);
        // 15tk END
    }
}

struct SMSGlassSideNative15th {
    Ray receiverRay;
    RayHit receiverHit;
    float pass;
    unsigned depth, lanes;
    unsigned count = 0u;
    std::array<Point, 3> points;
    unsigned meshIndex = NULL_INDEX;
};

static bool TraceSMSGlassSide15th(IntersectionDevice *device, SceneConstRef scene,
        const std::span<const sms15th::StackPath::Hit> hits, const BSDF &receiver,
        const Point &endpoint, const Normal &emitterNormal, const float time,
        const float wavelength, std::span<mnee15rb::Vertex> chain) {
    Point origin = receiver.hitPoint.p;
    PathVolumeInfo volume;
    for (unsigned i = 0; i < chain.size(); ++i) {
        const Point &target = hits[i].point;
        const Vector delta = target - origin;
        const float length = delta.Length();
        if (!mnee15rb::IsResolvableGlassSegment15tt(origin, target, length))
            return false;
        Ray ray(origin, delta / length);
        const auto *previous = i ? &chain[i - 1u] : nullptr;
        const bool surfaceOrigin = mnee15rb::SetGlassSurfaceOrigin(ray, previous, length);
        const float tolerance = surfaceOrigin ?
            mnee15rb::GlassSegmentRoundoff15tt(origin, target) :
            mnee15rb::GlassSegmentTolerance15tt(origin, target, length);
        ray.time = time;
        ray.maxt = length + tolerance;
        RayHit hit;
        if (!mnee15rb::TraceGlassSegment15tt(device, ray, surfaceOrigin ? previous : nullptr, hit) || hit.meshIndex != hits[i].mesh ||
                std::abs(hit.t - length) > tolerance)
            return false;
        const BSDF glass(false, false, scene, ray, hit, .5f, &volume);
        auto &vertex = chain[i];
        if (glass.hitPoint.intoObject != hits[i].entering ||
                !mnee15rb::SetupVertex(glass, hit.meshIndex, wavelength, &vertex) ||
                !SMS15ruSupportedGlass(*vertex.glassMaterial, vertex.materialHitPoint))
            return false;
        origin = vertex.p;
    }
    const Vector toGlass = Normalize(origin - endpoint);
    return Dot(emitterNormal, toGlass) > DEFAULT_COS_EPSILON_STATIC &&
        mnee15rb::TraceLightSegment(device, origin, endpoint, hits.back().mesh, time) ==
            mnee15rb::LIGHT_SEGMENT_CLEAR;
}

// 15ti BEGIN solve the geometry independently of the finite emitter type.
template <typename EvaluateEmission>
static Spectrum EvaluateSMSGlassSide15th(IntersectionDevice *device, SceneConstRef scene,
        const std::vector<sms15th::Box> &boxes, const BSDF &receiver,
        const Point &endpoint, const Normal &lightNormal, const float time, const float lightPickPdf,
        const Spectrum *throughput, const unsigned lanes, const EvaluateEmission &evaluateEmission,
        const SMSGlassSideNative15th *native, bool &matchesNative,
        const unsigned stackBudget = 0u, unsigned *longestStack = nullptr) {
    matchesNative = false;
    Spectrum result(0.f);
    if (!(lightPickPdf > 0.f) || !std::isfinite(lightPickPdf))
        return result;

    struct SpectralScope {
        SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
        ~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
    } spectralScope;
    const float hero = GetMLHeroWaveLengthAt(0u);
    const Point &start = receiver.hitPoint.p;
    const auto shadePath = [&](const std::span<const mnee15rb::Vertex> chain,
            const unsigned reflectionIndex, const double geometry) {
        const Vector toGlass = Normalize(chain.back().p - endpoint);
        float areaPdf = 0.f;
        const Spectrum emission = evaluateEmission(toGlass, areaPdf);
        if (emission.Black() || !(areaPdf > 0.f) || !std::isfinite(areaPdf))
            return Spectrum();

        const auto &reflect = chain[reflectionIndex];
        const Vector wi = Normalize(chain[reflectionIndex - 1].p - reflect.p), wo = Normalize(chain[reflectionIndex + 1].p - reflect.p);
        const Vector wiLocal = reflect.materialFrame.ToLocal(wi), woLocal = reflect.materialFrame.ToLocal(wo);
        if (!(wiLocal.z < 0.f && woLocal.z < 0.f) ||
                (Vector(-wiLocal.x, -wiLocal.y, wiLocal.z) - woLocal).LengthSquared() >
                    (mnee15rb::SOLVER_THRESHOLD * mnee15rb::SOLVER_THRESHOLD))
            return Spectrum();

        float trans = 1.f;
        bool valid = true;
        for (unsigned i = 0u; i < chain.size(); ++i) {
            if (i == reflectionIndex)
                continue;
            Spectrum value;
            float delta;
            if (mnee15rb::AuditMaterialInterface(chain.size(), i, chain.data(), start, endpoint, hero,
                        &value, &delta, nullptr) != mnee15rb::MATERIAL_OK ||
                    !(delta <= mnee15rb::SOLVER_THRESHOLD) || !MLHeroPathIsScalarSpectrum15ev(value, 0.f)) {
                valid = false;
                break;
            }
            trans *= value.c[0];
        }
        if (!valid)
            return Spectrum();

        const unsigned activeLanes = SMS15ruDispersive(chain) ? 1u : lanes;
        BSDFEvent event;
        float receiverPdf;
        const Vector direction = Normalize(chain.front().p - start);
        const Spectrum response = receiver.Evaluate(direction, &event, &receiverPdf);
        std::array<float, 8> matte;
        if (!SMS15svReceiverFactors(receiver, direction, event, response, activeLanes, matte))
            return Spectrum();

        float values[8]{};
        for (unsigned lane = 0; lane < activeLanes; ++lane) {
            const float wavelength = GetMLHeroWaveLengthAt(lane);
            float nc, nt, ntLambda, fresnel, etaR, etaSquared, transport, delta;
            Spectrum reflection;
            if (!reflect.glassMaterial->EvaluateMLHeroDebugAtWaveLength(reflect.materialHitPoint, wiLocal, woLocal,
                    static_cast<BSDFEvent>(SPECULAR | REFLECT), 1.f, wavelength, &nc, &nt, &ntLambda,
                    &fresnel, &etaR, &etaSquared, &transport, &delta, &reflection)) {
                valid = false;
                break;
            }
            const float factor = mlhero15sy::SampleGlassColor(reflection, wavelength,
                MLHeroPathBasisCompensatedReflectance15ev);
            values[lane] = (native ? 1.f : throughput[lane].c[0]) * matte[lane] * trans * factor *
                MLHeroPathRGBIllumSample15ev(emission, wavelength) *
                geometry / (static_cast<double>(areaPdf) * lightPickPdf);
        }
        if (!valid)
            return Spectrum();
        const Spectrum rgb = MLHeroPathReconstructEndpoint15ev(activeLanes, values, true);
        if (rgb.IsNaN() || rgb.IsInf())
            return Spectrum();
        return rgb;
    };
    // 15tl BEGIN cache exact axes and reflected endpoints for this sampled emitter point.
    struct CachedProjection {
        Normal normal;
        float lightSide;
        sms15th::StackProjection projection;
        bool valid;
    };
    struct CachedAxis {
        Vector direction;
        std::vector<sms15th::Layer> layers;
        std::vector<CachedProjection> projections;
        bool valid;
    };
    std::vector<CachedAxis> stackAxes;
    sms15th::StackPath stackPath;
    std::vector<mnee15rb::Vertex> stackChain;
    const HitPoint constantHit{};
    const auto lookupAxis = [&](const Vector &axis) -> CachedAxis & {
        const auto existing = std::find_if(stackAxes.begin(), stackAxes.end(),
            [&axis](const auto &cached) { return cached.direction == axis; });
        if (existing != stackAxes.end())
            return *existing;
        auto &cached = stackAxes.emplace_back(CachedAxis{axis, {}, {}, false});
        const float height = Dot(endpoint - start, axis);
        for (const auto &other : boxes) {
            const auto aligned = [&](const float sign) {
                return std::find_if(other.planes.begin(), other.planes.end(), [&](const auto &plane) {
                    return (Vector(plane.normal) - sign * axis).LengthSquared() <= 1e-10f;
                });
            };
            const auto first = aligned(-1.f), last = aligned(1.f);
            if (first == other.planes.end() || last == other.planes.end())
                continue;
            const float low = first->Distance(start), high = height - last->Distance(endpoint);
            if (!(low > 0.f && high < height && high > low))
                continue;
            const auto &layerGlass = static_cast<const GlassMaterial &>(
                scene.GetObjects().GetSceneObject(other.meshIndex).GetMaterial());
            const float eta = layerGlass.GetMLHeroInteriorIorAtWavelength(constantHit, hero) /
                ExtractExteriorIors(constantHit, layerGlass.GetExteriorIOR());
            if (!(eta > 0.f) || !std::isfinite(eta))
                return cached;
            cached.layers.push_back({low, high, eta, &other});
        }
        auto &layers = cached.layers;
        std::sort(layers.begin(), layers.end(), [](const auto &x, const auto &y) { return x.entry < y.entry; });
        cached.valid = layers.size() > 1u && layers.size() <= (stackBudget - 1u) / 2u &&
            std::adjacent_find(layers.begin(), layers.end(), [](const auto &x, const auto &y) {
                return x.exit >= y.entry;
            }) == layers.end();
        return cached;
    };
    const auto lookupProjection = [&](CachedAxis &cached, const sms15th::Plane &side) -> const sms15th::StackProjection * {
        const float lightSide = side.Distance(endpoint);
        if (!(lightSide < 0.f && side.Distance(start) < 0.f))
            return nullptr;
        auto &projections = cached.projections;
        const auto existing = std::find_if(projections.begin(), projections.end(), [&](const auto &p) {
            return p.lightSide == lightSide && p.normal == side.normal;
        });
        if (existing != projections.end())
            return existing->valid ? &existing->projection : nullptr;
        auto &entry = projections.emplace_back(CachedProjection{side.normal, lightSide, {}, false});
        entry.valid = sms15th::ProjectStack(start, endpoint, lightNormal, cached.direction,
            side.normal, lightSide, cached.layers, entry.projection);
        return entry.valid ? &entry.projection : nullptr;
    };
    const bool allowStack = !native && stackBudget >= 5u && boxes.size() > 1u;
    // 15tl END
    for (const auto &box : boxes) {
        if (native && native->meshIndex != box.meshIndex)
            continue;
        const auto &glass = static_cast<const GlassMaterial &>(scene.GetObjects().GetSceneObject(box.meshIndex).GetMaterial());
        const float eta = glass.GetMLHeroInteriorIorAtWavelength(constantHit, hero) /
            ExtractExteriorIors(constantHit, glass.GetExteriorIOR());
        for (const auto &entry : box.planes) {
            const float a = entry.Distance(start);
            if (!(a > mnee15rb::MIN_DISTANCE))
                continue;
            for (const auto &exit : box.planes) {
                const float b = exit.Distance(endpoint);
                if (!(b > mnee15rb::MIN_DISTANCE) ||
                        (Vector(entry.normal) + Vector(exit.normal)).LengthSquared() > 1e-10f)
                    continue;
                const float thickness = -entry.Distance(exit.point);
                auto *cached = allowStack ? &lookupAxis(-Vector(entry.normal)) : nullptr;
                for (const auto &side : box.planes) {
                    if (std::abs(Dot(entry.normal, side.normal)) > 1e-5f)
                        continue;
                    // The single-pane solution remains valid where the ray misses the other panes.
                    const auto *projection = cached && cached->valid ? lookupProjection(*cached, side) : nullptr;
                    if (projection && sms15th::FoldStack(*projection, side, box, stackPath)) {
                        stackChain.resize(stackPath.hits.size());
                        if (TraceSMSGlassSide15th(device, scene, stackPath.hits, receiver, endpoint, lightNormal,
                                    time, hero, stackChain) &&
                                (stackChain[stackPath.reflection].ng - Vector(side.normal)).LengthSquared() <= 1e-10f) {
                            const Spectrum rgb = shadePath(stackChain, stackPath.reflection, stackPath.solidAnglePerArea);
                            if (!rgb.Black() && !rgb.IsNaN() && !rgb.IsInf()) {
                                result += rgb;
                                if (longestStack)
                                    *longestStack = std::max(*longestStack, static_cast<unsigned>(stackPath.hits.size()));
                            }
                        }
                    }
                    sms15th::Path path;
                    if (!sms15th::Solve(start, endpoint, lightNormal, entry, side, a, b, thickness, eta, path))
                        continue;
                    if (native) {
                        const float tolerance = mnee15rb::SegmentTolerance(start, endpoint, Distance(start, endpoint));
                        if (!std::equal(path.points.begin(), path.points.end(), native->points.begin(),
                                [tolerance](const Point &x, const Point &y) { return Distance(x, y) <= tolerance; }))
                            continue;
                    }
                    const std::array<sms15th::StackPath::Hit, 3> hits{{
                        {path.points[0], box.meshIndex, true}, {path.points[1], box.meshIndex, false},
                        {path.points[2], box.meshIndex, false}}};
                    std::array<mnee15rb::Vertex, 3> chain;
                    if (!TraceSMSGlassSide15th(device, scene, hits, receiver, endpoint, lightNormal,
                            time, hero, chain) ||
                            (chain[0].ng - Vector(entry.normal)).LengthSquared() > 1e-10f ||
                            (chain[1].ng - Vector(side.normal)).LengthSquared() > 1e-10f ||
                            (chain[2].ng - Vector(exit.normal)).LengthSquared() > 1e-10f)
                        continue;

                    const Spectrum rgb = shadePath(chain, 1u, path.solidAnglePerArea);
                    if (rgb.Black() || rgb.IsNaN() || rgb.IsInf())
                        continue;
                    // Each exact planar solution is sampled once per emitter point.
                    // Give SMS ownership only when it can reconstruct the identical native path.
                    if (native) {
                        matchesNative = true;
                        return result;
                    }
                    result += rgb;
                }
            }
        }
    }
    return result;
}

static Spectrum EvaluateSMSGlassSideTriangle15ti(IntersectionDevice *device, SceneConstRef scene,
        const std::vector<sms15th::Box> &boxes, const BSDF &receiver, const TriangleLight &light,
        const HitPoint &lightHit, const Normal &lightNormal, const float time, const float lightPickPdf,
        const Spectrum *throughput, const unsigned lanes, const SMSGlassSideNative15th *native,
        bool &matchesNative) {
    matchesNative = false;
    const auto &material = light.sceneObject->GetMaterial();
    if (!light.IsDirectLightSamplingEnabled() || !light.IsVisibleIndirectSpecular() ||
            material.GetEmissionFunc() || !MNEE15rbConstantTexture(material.GetEmitTexture()) ||
            !MNEE15rbMeshFilmOpaque(material, lightHit))
        return Spectrum();
    const auto emission = [&](const Vector &toGlass, float &areaPdf) {
        if (Dot(lightNormal, toGlass) <= material.GetEmittedCosThetaMax() + DEFAULT_COS_EPSILON_STATIC)
            return Spectrum();
        HitPoint emitter = lightHit;
        emitter.fixedDir = toGlass;
        return light.GetRadiance(emitter, &areaPdf);
    };
    return EvaluateSMSGlassSide15th(device, scene, boxes, receiver, lightHit.p, lightNormal, time,
        lightPickPdf, throughput, lanes, emission, native, matchesNative);
}

static Spectrum SMS15tiMappedEmission(const PointLight &light, const SampleableSphericalFunction *map,
        const Spectrum &emission, const Vector &direction) {
    if (!map)
        return emission;
    const float average = map->Average();
    if (!(average > 0.f) || !std::isfinite(average))
        return Spectrum();
    const Vector local = Normalize(Inverse(light.lightToWorld) * direction);
    return emission * (static_cast<const SphericalFunction &>(*map).Evaluate(local) / average);
}
// 15ti END

static bool SMSGlassSideOwnsNative15th(IntersectionDevice *device, SceneConstRef scene,
        const std::vector<sms15th::Box> &boxes, const SMSGlassSideNative15th &native,
        const BSDF &emitter, const float time) {
    const auto light = emitter.GetLightSource();
    if (!light || light->GetType() != slg::TYPE_TRIANGLE)
        return false;
    PathVolumeInfo volume;
    const BSDF receiver(false, false, scene, native.receiverRay, native.receiverHit, native.pass, &volume);
    const auto landingNormal = receiver.hitPoint.GetLandingShadeN();
    const float pickPdf = scene.GetLightSources().GetIlluminateLightStrategy().SampleLightPdf(
        *light, receiver.hitPoint.p, landingNormal, false);
    bool matches;
    EvaluateSMSGlassSideTriangle15ti(device, scene, boxes, receiver, static_cast<const TriangleLight &>(*light),
        emitter.hitPoint, emitter.hitPoint.geometryN, time, pickPdf, nullptr, native.lanes, &native, matches);
    return matches;
}
// 15th END deterministic SMS glass side reflection


// 15to BEGIN certify a stack before allowing the exact sphere TT proposal to own it.
static std::atomic<unsigned long long> smsExactTTAdded15to{0};

// 15tq BEGIN accept rotated boxes whose planes share the same orthogonal axes.
static unsigned SMSBoxAxis15tq(const Normal &n, const float tolerance) {
    unsigned axis = 0u;
    for (unsigned d = 1u; d < 3u; ++d)
        if (std::abs(n[d]) > std::abs(n[axis]))
            axis = d;
    return std::abs(n[axis]) > .5f && std::abs(n[(axis + 1u) % 3u]) <= tolerance &&
        std::abs(n[(axis + 2u) % 3u]) <= tolerance ? axis : 3u;
}

static constexpr float SMSAxisRoundoff15tq = 16.f * std::numeric_limits<float>::epsilon();
// 15tq END

static sms15to::Certification CertifySMSParallelMesh15to(const ExtMesh &mesh,
        const std::span<const sms15to::Slab> slabs, const int meshIndex, const sms15to::Stack &stack) {
    const float axisTolerance = stack.localFrame ? SMSAxisRoundoff15tq : 0.f;
    const auto matchesBoundary = [&](const float x, const float y) { return std::abs(x - y) <= stack.coordinateTolerance; };
    if (mesh.GetTotalTriangleCount() != 12u * slabs.size())
        return {"triangle_count", meshIndex, -1, mesh.GetTotalTriangleCount(), 12u * slabs.size()};
    // Each face must consist of two outward-facing corner triangles with a shared diagonal.
    std::vector<std::array<unsigned, 6>> faceMasks(slabs.size());
    Transform transform;
    mesh.GetLocal2World(0.f, transform);
    for (unsigned i = 0; i < mesh.GetTotalTriangleCount(); ++i) {
        const auto &triangle = mesh.GetTriangles()[i];
        const std::array<Point, 3> points{{stack.ToStack(mesh.GetVertex(transform, triangle.v[0])),
            stack.ToStack(mesh.GetVertex(transform, triangle.v[1])), stack.ToStack(mesh.GetVertex(transform, triangle.v[2]))}};
        const auto normal = stack.ToStack(mesh.GetGeometryNormal(transform, i));
        const unsigned axis = SMSBoxAxis15tq(normal, axisTolerance);
        if (axis == 3u)
            return {"triangle_normal_off_axis", meshIndex, static_cast<int>(i)};
        const auto slab = std::ranges::find_if(slabs, [&](const auto &candidate) {
            return std::ranges::all_of(points, [&](const auto &p) {
                for (unsigned d = 0; d < 3u; ++d)
                    if (!matchesBoundary(p[d], candidate.lo[d]) && !matchesBoundary(p[d], candidate.hi[d]))
                        return false;
                return true;
            });
        });
        if (slab == slabs.end())
            return {"vertex_not_box_corner", meshIndex, static_cast<int>(i)};
        const bool upper = normal[axis] > 0.f;
        const float plane = upper ? slab->hi[axis] : slab->lo[axis];
        unsigned corners = 0;
        for (unsigned j = 0; j < points.size(); ++j) {
            const auto &p = points[j];
            if (!matchesBoundary(p[axis], plane))
                return {"triangle_plane_or_winding", meshIndex, static_cast<int>(i)};
            if (mesh.HasNormals()) {
                const auto n = stack.ToStack(mesh.GetShadeNormal(transform, i, j));
                if (SMSBoxAxis15tq(n, axisTolerance) != axis || !(n[axis] * normal[axis] > 0.f))
                    return {"shading_normal_off_axis", meshIndex, static_cast<int>(i)};
            }
            const unsigned u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
            corners |= 1u << (static_cast<unsigned>(matchesBoundary(p[u], slab->hi[u])) +
                2u * static_cast<unsigned>(matchesBoundary(p[v], slab->hi[v])));
        }
        if (std::popcount(corners) != 3)
            return {"degenerate_face_triangle", meshIndex, static_cast<int>(i)};
        auto &face = faceMasks[slab - slabs.begin()][2 * axis + upper];
        if (face == 0u)
            face = corners;
        else {
            const unsigned diagonal = face & corners;
            if ((face | corners) != 15u || (diagonal != 6u && diagonal != 9u))
                return {"invalid_face_diagonal", meshIndex, static_cast<int>(i)};
            face = 15u;
        }
    }
    if (!std::ranges::all_of(faceMasks, [](const auto &faces) {
            return std::ranges::all_of(faces, [](const unsigned face) { return face == 15u; });
        }))
        return {"incomplete_faces", meshIndex};
    return {};
}

static sms15to::Stack PrepareSMSParallelStack15to(SceneConstRef scene, const std::vector<sms15th::Box> &boxes) {
    sms15to::Stack stack;
    const auto rejected = [](const sms15to::Certification check) {
        sms15to::Stack failed;
        failed.certification = check;
        return failed;
    };
    // 15tq BEGIN derive the common axes from the exported planes, also for baked rotation.
    if (!boxes.empty()) {
        const auto &planes = boxes.front().planes;
        stack.localFrame = std::ranges::any_of(planes, [](const auto &plane) {
            return SMSBoxAxis15tq(plane.normal, 0.f) == 3u;
        });
        if (stack.localFrame) {
            const auto &first = planes.front();
            const auto perpendicular = std::ranges::find_if(planes, [&](const auto &plane) {
                return std::abs(Dot(plane.normal, first.normal)) <= SMSAxisRoundoff15tq;
            });
            if (perpendicular == planes.end())
                return rejected({"no_orthogonal_stack_frame", static_cast<int>(boxes.front().meshIndex)});
            stack.frameOrigin = first.point;
            stack.frame = Frame(Normalize(Vector(first.normal)), Vector(), Normalize(perpendicular->normal));
            float worldMagnitude = 1.f;
            for (const auto &box : boxes)
                for (const auto &plane : box.planes)
                    for (unsigned d = 0; d < 3u; ++d)
                        worldMagnitude = Max(worldMagnitude, std::abs(plane.point[d]));
            stack.coordinateTolerance = worldMagnitude * SMSAxisRoundoff15tq;
        }
    }
    const float axisTolerance = stack.localFrame ? SMSAxisRoundoff15tq : 0.f;
    const float margin = 2.f * stack.coordinateTolerance;
    // 15tq END
    const Material *glass = nullptr;
    const auto &objects = scene.GetObjects();
    for (unsigned i = 0; i < objects.GetSize(); ++i) {
        const auto &object = objects.GetSceneObject(i);
        const auto &material = object.GetMaterial();
        if (!(material.GetEventTypes() & TRANSMIT))
            continue;
        if (material.GetType() != GLASS)
            return rejected({"other_transmissive_material", static_cast<int>(i)});
        if (glass && glass != &material)
            return rejected({"different_glass_material", static_cast<int>(i)});
        glass = &material;
        const size_t first = stack.slabs.size();
        for (const auto &box : boxes) {
            if (box.meshIndex != i)
                continue;
            sms15to::Slab slab{i, Point(), Point()};
            unsigned faces = 0;
            for (const auto &plane : box.planes) {
                const auto normal = stack.ToStack(plane.normal);
                const unsigned axis = SMSBoxAxis15tq(normal, axisTolerance);
                if (axis == 3u)
                    return rejected({"pane_plane_off_axis", static_cast<int>(i)});
                const bool upper = normal[axis] > 0.f;
                faces |= 1u << (2 * axis + upper);
                (upper ? slab.hi : slab.lo)[axis] = stack.ToStack(plane.point)[axis];
            }
            const Vector extent = slab.hi - slab.lo;
            if (faces != 63u || !(extent.x > margin && extent.y > margin && extent.z > margin))
                return rejected({"invalid_box_bounds", static_cast<int>(i)});
            stack.slabs.push_back(slab);
        }
        const auto slabs = std::span<const sms15to::Slab>(stack.slabs).subspan(first);
        if (slabs.empty())
            return rejected({"no_recognized_box_for_glass", static_cast<int>(i)});
        const auto check = CertifySMSParallelMesh15to(object.GetExtMesh(), slabs, static_cast<int>(i), stack);
        if (check.mesh >= 0)
            return rejected(check);
    }
    if (stack.slabs.empty())
        return rejected({"no_transmissive_objects"});

    const auto &first = stack.slabs.front();
    const Vector extent = first.hi - first.lo;
    const auto axis = Min(extent.x, extent.y) <= extent.z ? (extent.x <= extent.y ? 0u : 1u) : 2u;
    stack.axis = axis;
    stack.commonLo = first.lo;
    stack.commonHi = first.hi;
    for (const auto &slab : stack.slabs) {
        stack.thickness += static_cast<double>(slab.hi[axis]) - slab.lo[axis];
        for (unsigned d = 0; d < 3u; ++d) {
            stack.commonLo[d] = Max(stack.commonLo[d], slab.lo[d]);
            stack.commonHi[d] = Min(stack.commonHi[d], slab.hi[d]);
            if (d != axis && !(stack.commonHi[d] - stack.commonLo[d] > margin))
                return rejected({"no_common_footprint", static_cast<int>(slab.mesh)});
        }
    }
    std::ranges::sort(stack.slabs, [axis](const auto &a, const auto &b) { return a.lo[axis] < b.lo[axis]; });
    const auto overlap = std::adjacent_find(stack.slabs.begin(), stack.slabs.end(), [axis, margin](const auto &a, const auto &b) {
        return b.lo[axis] - a.hi[axis] <= margin;
    });
    if (overlap != stack.slabs.end())
        return rejected({"overlapping_depth_ranges", static_cast<int>(overlap->mesh)});
    return stack;
}

static bool EvaluateSMSParallelTT15to(IntersectionDevice *device, SceneConstRef scene,
        const sms15to::Stack &stack, const BSDF &receiver, const Point &endpoint, const Normal &normal,
        const float time, const SphereLight &light, const SampleableSphericalFunction *emissionMap,
        const Spectrum &emission, const double pdf, const Spectrum *throughput, const unsigned lanes,
        const unsigned vertexBudget, Spectrum &rgb) {
    const sms15tn::Scope timing(sms15tn::ExactTransmission);
    if (stack.slabs.size() > vertexBudget / 2u)
        return false;
    const auto &origin = receiver.hitPoint.p;
    const unsigned axis = stack.axis;
    // 15tq BEGIN solve in the common frame, then verify the resulting path in world space.
    const Point localOrigin = stack.ToStack(origin), localEndpoint = stack.ToStack(endpoint);
    const float tolerance = Max(mnee15rb::SegmentTolerance(origin, endpoint, Distance(origin, endpoint)),
        4.f * stack.coordinateTolerance);
    const bool ascending = localOrigin[axis] < stack.slabs.front().lo[axis] - tolerance &&
        localEndpoint[axis] > stack.slabs.back().hi[axis] + tolerance;
    const bool descending = localEndpoint[axis] < stack.slabs.front().lo[axis] - tolerance &&
        localOrigin[axis] > stack.slabs.back().hi[axis] + tolerance;
    if (!ascending && !descending)
        return false;
    // Refraction at a box face preserves the signs of the three direction components.
    // Between endpoints inside every footprint, any TT path must cross each slab's broad faces.
    for (unsigned d = 0; d < 3u; ++d) {
        if (d != axis && !(Min(localOrigin[d], localEndpoint[d]) > stack.commonLo[d] + tolerance &&
                Max(localOrigin[d], localEndpoint[d]) < stack.commonHi[d] - tolerance))
            return false;
    }
    if (!(pdf > 0.) || !std::isfinite(pdf) || emission.Black())
        return false;
    struct SpectralScope {
        SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
        ~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
    } spectralScope;
    const float hero = GetMLHeroWaveLengthAt(0u);
    const auto &glass = static_cast<const GlassMaterial &>(scene.GetObjects().GetSceneObject(stack.slabs.front().mesh).GetMaterial());
    const HitPoint hit{};
    const double eta = static_cast<double>(glass.GetMLHeroInteriorIorAtWavelength(hit, hero)) /
        ExtractExteriorIors(hit, glass.GetExteriorIOR());
    const float sign = ascending ? 1.f : -1.f;
    const double height = sign * (static_cast<double>(localEndpoint[axis]) - localOrigin[axis]);
    Vector direction;
    direction[axis] = sign;
    Vector lateral = localEndpoint - localOrigin;
    const Normal localNormal = stack.ToStack(normal);
    lateral[axis] = 0.f;
    sms15to::Angles angles;
    if (!sms15to::Solve(lateral, height, stack.thickness, eta, direction, localNormal, angles))
        return false;
    const float rho = lateral.Length();
    const Vector tangent = rho > 0.f ? lateral / rho : Vector();
    const Vector lastDirection = direction + static_cast<float>(angles.slopeAir) * tangent;
    const float lightCosine = Dot(localNormal, -Normalize(lastDirection));
    if (stack.localFrame && std::abs(lightCosine) <= 4.f * SMSAxisRoundoff15tq)
        return false;
    if (lightCosine <= DEFAULT_COS_EPSILON_STATIC) {
        // A back-facing sphere sample has zero radiance on the unique TT path.
        rgb = Spectrum();
        return true;
    }

    const unsigned vertexCount = 2 * static_cast<unsigned>(stack.slabs.size());
    mnee15rb::ChainScratch<sms15th::StackPath::Hit, 8u> hitStorage(vertexCount);
    std::span hits(hitStorage.data(), vertexCount);
    unsigned hitIndex = 0;
    double depth = 0., travel = 0.;
    const auto append = [&](const sms15to::Slab &slab) {
        const float enter = ascending ? slab.lo[axis] : slab.hi[axis];
        const float leave = ascending ? slab.hi[axis] : slab.lo[axis];
        const double a = sign * (static_cast<double>(enter) - localOrigin[axis]);
        const double b = sign * (static_cast<double>(leave) - localOrigin[axis]);
        const auto add = [&](const float plane, const bool entering) {
            Point p = localOrigin + static_cast<float>(travel) * tangent;
            p[axis] = plane;
            hits[hitIndex++] = {stack.ToWorld(p), slab.mesh, entering};
        };
        travel += (a - depth) * angles.slopeAir;
        add(enter, true);
        travel += (b - a) * angles.slopeGlass;
        add(leave, false);
        depth = b;
    };
    if (ascending)
        for (const auto &slab : stack.slabs) append(slab);
    else
        for (auto slab = stack.slabs.rbegin(); slab != stack.slabs.rend(); ++slab) append(*slab);

    // 15tq END
    SMS15rnChain storage(vertexCount);
    std::span chain(storage.data(), vertexCount);
    if (!TraceSMSGlassSide15th(device, scene, hits, receiver, endpoint, normal, time, hero, chain))
        return false;
    float transport = 1.f;
    for (unsigned i = 0; i < chain.size(); ++i) {
        Spectrum transmission;
        float delta;
        if (mnee15rb::AuditMaterialInterface(chain.size(), i, chain.data(), origin, endpoint, hero,
                &transmission, &delta, nullptr) != mnee15rb::MATERIAL_OK ||
                !(delta <= mnee15rb::SOLVER_THRESHOLD) || !MLHeroPathIsScalarSpectrum15ev(transmission, 0.f))
            return false;
        transport *= transmission.c[0];
    }
    const auto toGlass = Normalize(chain.back().p - endpoint);
    const Spectrum radiance = SMS15tiMappedEmission(light, emissionMap, emission, toGlass);
    const unsigned activeLanes = SMS15ruDispersive(chain) ? 1u : lanes;
    const Vector wi = Normalize(chain.front().p - origin);
    BSDFEvent event;
    float receiverPdf;
    const Spectrum response = receiver.Evaluate(wi, &event, &receiverPdf);
    std::array<float, 8> factors;
    if (!SMS15svReceiverFactors(receiver, wi, event, response, activeLanes, factors))
        return false;
    float values[8]{};
    const double scale = transport * angles.geometry / pdf;
    for (unsigned i = 0; i < activeLanes; ++i)
        values[i] = throughput[i].c[0] * factors[i] * scale *
            MLHeroPathRGBIllumSample15ev(radiance, GetMLHeroWaveLengthAt(i));
    rgb = MLHeroPathReconstructEndpoint15ev(activeLanes, values, true);
    return !rgb.IsNaN() && !rgb.IsInf();
}
// 15to END

static void AddSMS15rnFilmSample(IntersectionDevice *device, SceneConstRef scene,
		const BSDF &receiver, const PathVolumeInfo &volume, const float time,
		const float lightU, const float u0, const float u1, const float seedU,
		const float selectU, const Spectrum *cameraThroughput, const unsigned lanes,
		SampleResult &sample, SMSFilm15tf *isolated, const bool combined,
		const bool recordCombined = false, const unsigned receiverDepth = 0u,
		const bool afterDispersionSnapshot = false, const unsigned vertexBudget = 8u,
		const bool allowFixedEight = true, const bool allowShortSphere = false,
		const unsigned meshVertexBudget = 8u, const bool allowShortMesh = false,
		const bool sphereOnly = false, const bool cameraReflected = false,
		const bool mneeSunOnly = false, const bool guiding = false,
		const std::vector<sms15th::Box> *sideBoxes = nullptr, const unsigned startAttempts = 1u,
		const sms15to::Stack *parallelStack = nullptr, const bool glossyGlassEye = false,
		const bool sphereFaceFallback = false, const bool longRetryWarmup = false,
		const cpupathguiding::FloorAudit *capture = nullptr, const cpupathguiding::Key &captureKey = {}) {
	if (selectU >= SMS15rnSelectionProbability || !SMS15rsValidCameraLanes(cameraThroughput, lanes))
		return;
	const bool matteReceiver = MNEE15rbMeshFilmMatte(receiver);
	const bool directionalCaustics = combined || mneeSunOnly;
	const bool metal2Receiver = directionalCaustics && SMS15svMetal2Receiver(receiver);
	const bool glossy2Receiver = directionalCaustics && SMS15seGlossy2Receiver(receiver);
	if (!matteReceiver && !metal2Receiver && !glossy2Receiver)
		return;

	const Point origin = receiver.hitPoint.p;
	const Normal landingNormal = receiver.hitPoint.intoObject ? receiver.hitPoint.shadeN : -receiver.hitPoint.shadeN;
	float lightPickPdf;
	const auto source = scene.GetLightSources().GetIlluminateLightStrategy().SampleLights(
		scene, lightU, origin, landingNormal, false, &lightPickPdf);
	if (!source || !(lightPickPdf > 0.f))
		return;

	if (capture && (source->GetType() != slg::TYPE_TRIANGLE ||
			static_cast<const TriangleLight &>(*source).sceneObject->GetName() != capture->lightName))
		return;

	// 15rv BEGIN sample the analytic emitter in its own measure
	const auto type = source->GetType();
	const bool point = type == TYPE_POINT || type == TYPE_MAPPOINT;
	const bool sphere = type == TYPE_SPHERE || type == TYPE_MAPSPHERE;
	if (sphereOnly && !sphere)
		return;
	// 15sz BEGIN dispatch the closed-slab proposal for HDRI or the Sun disc
	const auto directionalType = DirectionalCausticType15sz(type);
	if (directionalType || mneeSunOnly) {
		if (meshVertexBudget >= 2u && ((combined && directionalType) ||
				(mneeSunOnly && directionalType == CAUSTIC_SUN_15SZ)))
			SMS15saAddEnvironment(device, scene, receiver, *source, lightPickPdf, time,
				u0, u1, cameraThroughput, lanes, sample, recordCombined, meshVertexBudget,
				receiverDepth, afterDispersionSnapshot, mneeSunOnly ? nullptr : isolated);
		return;
	}
	// 15sz END dispatch the closed-slab proposal for HDRI or the Sun disc
	const bool sphereGlossy2Receiver = sphere && combined && glossy2Receiver;
	if (!matteReceiver && !metal2Receiver && !sphereGlossy2Receiver)
		return;
	const auto *triangle = type == slg::TYPE_TRIANGLE ? static_cast<const TriangleLight *>(source.get()) : nullptr;
	// Legacy MNEE handles plain spheres only.
	const bool useSphereManifold = combined && sphere && (allowShortSphere || type == TYPE_MAPSPHERE);
	const bool variableLength = combined && (point || useSphereManifold || (triangle && allowShortMesh));
	const unsigned vertexCapacity = variableLength ? (triangle ? meshVertexBudget : vertexBudget) : 8u;
	if (vertexCapacity < 2u || (!variableLength && !allowFixedEight))
		return;
	Transform transform;
	Point endpoint;
	Normal normal;
	float b1 = 0.f, b2 = 0.f, endpointPdf = 0.f;
	Spectrum emission;
	const SampleableSphericalFunction *emissionMap = nullptr;
	unsigned endpointMesh = std::numeric_limits<unsigned>::max();
	if (triangle) {
		const auto &material = triangle->sceneObject->GetMaterial();
		if (!triangle->IsDirectLightSamplingEnabled() || !triangle->IsVisibleIndirectSpecular() ||
				material.GetEmissionFunc() || !MNEE15rbConstantTexture(material.GetEmitTexture()))
			return;
		const auto &mesh = triangle->sceneObject->GetExtMesh();
		mesh.GetLocal2World(time, transform);
		float b0;
		mesh.Sample(transform, triangle->triangleIndex, u0, u1, &endpoint, &b0, &b1, &b2);
		normal = mesh.GetGeometryNormal(transform, triangle->triangleIndex);
		endpointMesh = triangle->meshIndex;
    } else if (point || sphere) {
		// At the center of the cosine disk the emitted value is the sphere
		// radiance. Evaluate the emission map after solving the outgoing direction.
		Ray emitted;
		float emissionPdfW;
		if (sphere) {
			const auto &sphereLight = static_cast<const SphereLight &>(*source);
			if (!(sphereLight.radius > 0.f))
				return;
			emission = sphereLight.SphereLight::Emit(scene, time, u0, u1, .5f, .5f, .5f,
				emitted, emissionPdfW, &endpointPdf);
			if (type == TYPE_MAPSPHERE)
				static_cast<const MapSphereLight &>(*source).GetPreprocessedData(
					nullptr, nullptr, nullptr, &emissionMap);
			normal = Normal(emitted.d);
		} else {
			const auto &pointLight = static_cast<const PointLight &>(*source);
			emission = pointLight.PointLight::Emit(scene, time, u0, u1, .5f, .5f, .5f,
				emitted, emissionPdfW, &endpointPdf);
			if (type == TYPE_MAPPOINT)
				static_cast<const MapPointLight &>(*source).GetPreprocessedData(
					nullptr, nullptr, nullptr, &emissionMap);
		}
		endpoint = emitted.o;
	} else
		return;
	// 15rv END sample the analytic emitter in its own measure
    // 15ti BEGIN use the same fixed emitter point for TT and TRT.
    const auto planeReceiverEvent = static_cast<BSDFEvent>(
        (sphereGlossy2Receiver ? GLOSSY : DIFFUSE) | REFLECT);
    if (sideBoxes && ((matteReceiver && (triangle || sphere)) || sphereGlossy2Receiver) &&
            meshVertexBudget >= 3u && !receiver.IsHoldout()) {
        const sms15tn::Scope timing(sms15tn::SideReflection);
        bool unused;
        unsigned stackLength = 0u;
        Spectrum rgb;
        if (triangle) {
            HitPoint lightHit{};
            lightHit.localToWorld = transform;
            lightHit.Init(false, false, scene, endpointMesh, triangle->triangleIndex, endpoint, Vector(normal), b1, b2, .5f);
            rgb = EvaluateSMSGlassSideTriangle15ti(device, scene, *sideBoxes, receiver, *triangle,
                lightHit, normal, time, lightPickPdf, cameraThroughput, lanes, nullptr, unused);
        } else if (!emission.Black() && endpointPdf > 0.f) {
            const auto &sphereLight = static_cast<const SphereLight &>(*source);
            // On a convex sphere, an outward-facing endpoint is the first
            // sphere intersection on this last segment. The plane Jacobian
            // already includes the endpoint normal and the area conversion.
            const auto radiance = [&](const Vector &toGlass, float &areaPdf) {
                areaPdf = endpointPdf;
                return SMS15tiMappedEmission(sphereLight, emissionMap, emission, toGlass);
            };
            rgb = EvaluateSMSGlassSide15th(device, scene, *sideBoxes, receiver, endpoint, normal, time,
                lightPickPdf, cameraThroughput, lanes, radiance, nullptr, unused, meshVertexBudget, &stackLength);
        }
        if (!rgb.Black() && !rgb.IsNaN() && !rgb.IsInf()) {
            AddSMSDirect15tf(sample, isolated, source->GetID(), planeReceiverEvent, rgb);
            if (afterDispersionSnapshot)
                MLHeroPathContinuationRecord15ev(source->GetID(), rgb);
            if (recordCombined) {
                auto &added = sphere ? smsGlassSideSphereAdded15ti : smsGlassSide15th.added;
                added[receiverDepth != 0u].fetch_add(1u, std::memory_order_relaxed);
                if (sphere && sms15sg::current)
                    sms15sg::current->lightSideReflections[sms15sg::eyePathReflectedInGlass].Record(rgb.Y());
                SMS15sfRecordLength(receiverDepth, std::max(3u, stackLength), false);
                if (stackLength) {
                    smsGlassStackAdded15tj[receiverDepth != 0u].fetch_add(1u, std::memory_order_relaxed);
                    AtomicMaxMNEE15rb(smsGlassStackLongest15tj, stackLength);
                }
            }
            MLHeroRecord15fh(receiverDepth == 0u ? 0u : 1u, rgb, true, receiverDepth + 1u);
        }
    }
    // 15ti END
	// 15to BEGIN account for the exact sphere transmission once per sampled endpoint.
	if (parallelStack && useSphereManifold && (matteReceiver || sphereGlossy2Receiver) &&
			!receiver.IsHoldout()) {
		Spectrum rgb;
		const double pdf = static_cast<double>(endpointPdf) * lightPickPdf * SMS15rnSelectionProbability;
		if (EvaluateSMSParallelTT15to(device, scene, *parallelStack, receiver, endpoint, normal, time,
				static_cast<const SphereLight &>(*source), emissionMap, emission, pdf,
				cameraThroughput, lanes, vertexCapacity, rgb)) {
			if (!rgb.Black()) {
				AddSMSDirect15tf(sample, isolated, source->GetID(), planeReceiverEvent, rgb);
				if (afterDispersionSnapshot)
					MLHeroPathContinuationRecord15ev(source->GetID(), rgb);
				if (recordCombined) {
					smsExactTTAdded15to.fetch_add(1u, std::memory_order_relaxed);
					SMS15sfRecordLength(receiverDepth, 2 * parallelStack->slabs.size(), false);
				}
				MLHeroRecord15fh(receiverDepth == 0u ? 0u : 1u, rgb, true, receiverDepth + 1u);
			}
			return;
		}
	}
	// 15to END
	const Vector delta = endpoint - origin;
	const float distance = delta.Length();
	if (!(distance > mnee15rb::MIN_DISTANCE))
		return;
	const Vector direct = delta / distance;
	const Point rayOrigin = receiver.GetRayOrigin(direct);
	const Frame frame(direct);

	struct SpectralScope {
		SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
		~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
	} spectralScope;
	const float wavelength = GetMLHeroWaveLengthAt(0u);

	// Endpoints and the wavelength are fixed across the first seed and its retries.
	std::seed_seq seed{static_cast<unsigned>(seedU * 16777216.f), sample.pixelX, sample.pixelY};
	std::mt19937 seeds(seed);
	// 15te BEGIN freeze learned starts for the first proposal and all its retries
	auto *history = guiding && useSphereManifold && type == TYPE_SPHERE ?
		&sms15te::History({&scene, &receiver.GetSceneObject(), source.get(),
			static_cast<unsigned>(sample.pixelX) / sms15te::tileSize,
			static_cast<unsigned>(sample.pixelY) / sms15te::tileSize}) : nullptr;
	const sms15te::Snapshot guide(history, frame, rayOrigin);
	const auto drawStart = [&](std::mt19937 &rng, bool *guided = nullptr) {
		if (guide.size && std::generate_canonical<float, 24>(rng) < sms15te::guideProbability) {
			if (guided)
				*guided = true;
			return guide.Sample(rng, frame, rayOrigin, distance, time);
		}
		if (useSphereManifold && std::generate_canonical<float, 24>(rng) < SMS15suStraightStartProbability)
			return Ray(rayOrigin, direct, 0.f, distance, time);
		return sms15rk::DrawSeed(rng, frame, rayOrigin, 0.f, distance, time);
	};
    const Normal sampledNormal = normal;
    const Spectrum sampledEmission = emission;
    const float sampledEndpointPdf = endpointPdf;
    // 15tj BEGIN average independent starts, including failed starts, at the same endpoint.
    const auto oneStart = [&]() {
        Normal normal = sampledNormal;
        Spectrum emission = sampledEmission;
        float endpointPdf = sampledEndpointPdf;
        SMS15rnChain vertexStorage(vertexCapacity);
        std::span<mnee15rb::Vertex> vertices(vertexStorage.data(), vertexCapacity);
        Spectrum transmission;
        double nativeEventProduct = 0.;
		if (capture)
			capture->ThreadCounters().smsStarts.fetch_add(1, std::memory_order_relaxed);
		bool guidedStart = false;
		const Ray seedRay = drawStart(seeds, &guidedStart);
		if (history && recordCombined) {
			sms15te::counters.starts.fetch_add(1u, std::memory_order_relaxed);
			if (guidedStart)
				sms15te::counters.guided.fetch_add(1u, std::memory_order_relaxed);
		}
		// 15te END freeze learned starts for the first proposal and all its retries
		// 15st BEGIN compare an unperturbed start with an independent disk sample after Newton failure
		auto *sphereAudit = sphere && recordCombined ? sms15sg::current : nullptr;
		auto firstOutcome = sms15sg::SeedOutcome::NoGlass;
		sms15sg::SeedStages stages;
		const bool solved = [&]() {
			const sms15tn::Scope timing(sms15tn::InitialSearch);
			return FindSMS15rnPath(device, scene, receiver, volume, endpointMesh, endpoint, seedRay,
				wavelength, vertices, transmission, triangle && combined && !capture ? &nativeEventProduct : nullptr,
				variableLength, sphereAudit, useSphereManifold, sphereAudit ? &firstOutcome : nullptr, nullptr,
				useSphereManifold && sphereFaceFallback, sphereAudit ? &stages : nullptr, true);
		}();
		auto *mixedStats = sphereAudit && glossyGlassEye ? &smsCarportStages.targets[0] : nullptr;
		auto *sixStats = sphereAudit && stages.interfaces == 6u ? &smsCarportStages.targets[1] : nullptr;
		for (auto *stats : {mixedStats, sixStats}) {
			if (!stats)
				continue;
			stats->proposed.fetch_add(1, std::memory_order_relaxed);
			stats->converged.fetch_add(stages.converged, std::memory_order_relaxed);
			stats->validated.fetch_add(solved, std::memory_order_relaxed);
			stats->fallback.fetch_add(stages.usedFallback, std::memory_order_relaxed);
		}
		if (!solved) {
			if (sphereAudit && firstOutcome == sms15sg::SeedOutcome::Newton) {
				const auto hasValidPath = [&](const Ray &start) {
					std::span<mnee15rb::Vertex> candidate(vertexStorage.data(), vertexCapacity);
					Spectrum candidateTransmission;
					return FindSMS15rnPath(device, scene, receiver, volume, endpointMesh, endpoint,
							start, wavelength, candidate, candidateTransmission, nullptr, variableLength,
							nullptr, useSphereManifold, nullptr, nullptr, useSphereManifold && sphereFaceFallback) &&
						MLHeroPathIsScalarSpectrum15ev(candidateTransmission, 0.f) && !candidateTransmission.Black() &&
						Dot(normal, Normalize(candidate.back().p - endpoint)) > 0.f;
				};
				const bool straight = hasValidPath(Ray(rayOrigin, direct, 0.f, distance, time));
				const bool random = hasValidPath(sms15rk::DrawSeed(seeds, frame, rayOrigin, 0.f, distance, time));
				sphereAudit->RecordAlternateStart(straight, random);
			}
			return;
		}
		// Capture only complete paths after the production solver and segment checks.
		if (capture) {
			if (vertices.size() != 2u * capture->panes)
				return;
			cpupathguiding::FloorPath path;
			path.active = true;
			for (const auto &vertex : vertices)
				path.Transmission(capture->PaneAt(vertex.meshIndex, vertex.triangleIndex),
					vertex.materialHitPoint.intoObject);
			if (!path.active || path.insidePane || path.count != capture->panes)
				return;
			capture->ThreadCounters().smsFullSolved.fetch_add(1, std::memory_order_relaxed);
		}
		// 15st END compare an unperturbed start with an independent disk sample after Newton failure
		if (!MLHeroPathIsScalarSpectrum15ev(transmission, 0.f) || transmission.Black())
			return;

		const Vector toGlass = Normalize(vertices.back().p - endpoint);
		if (triangle) {
			const auto &material = triangle->sceneObject->GetMaterial();
			if (Dot(normal, toGlass) <= material.GetEmittedCosThetaMax() + DEFAULT_COS_EPSILON_STATIC)
				return;
			HitPoint lightHit{};
			lightHit.localToWorld = transform;
			lightHit.Init(false, false, scene, endpointMesh, triangle->triangleIndex, endpoint, toGlass, b1, b2, .5f);
			if (!MNEE15rbMeshFilmOpaque(material, lightHit))
				return;
			emission = triangle->GetRadiance(lightHit, &endpointPdf);
		} else if (point) {
			// Evaluate the transfer per unit area perpendicular to the final segment.
			// This is the Jacobian for the point intensity's directional delta.
			normal = Normal(toGlass);
		} else if (Dot(normal, toGlass) <= 0.f)
			return;
		if (emissionMap)
			emission = SMS15tiMappedEmission(static_cast<const PointLight &>(*source), emissionMap, emission, toGlass);
		if (emission.Black() || !(endpointPdf > 0.f) || !std::isfinite(endpointPdf))
			return;

		BSDFEvent event;
		float receiverPdfW;
		const auto evaluateReceiver = [&](const std::span<mnee15rb::Vertex> path, BSDFEvent &event, float &pdf,
				Spectrum &response, std::array<float, 8> &factors, float &geometry) {
			const auto direction = Normalize(path.front().p - origin);
			response = receiver.Evaluate(direction, &event, &pdf);
			const unsigned activeLanes = SMS15ruDispersive(path) ? 1u : lanes;
			if (!SMS15svReceiverFactors(receiver, direction, event, response, activeLanes, factors))
				return false;
			float dx1DxLight, dhDx;
			return mnee15rb::ComputeTransferDiagnostics(path.size(), path.data(), origin, endpoint, Vector(normal),
				true, &dx1DxLight, &dhDx, &geometry, useSphereManifold) == mnee15rb::TRANSFER_OK && geometry > 0.f;
		};
		Spectrum response;
		std::array<float, 8> receiverFactors;
		float geometry;
		if (!evaluateReceiver(vertices, event, receiverPdfW, response, receiverFactors, geometry))
			return;
		if (capture) {
			capture->RecordCapture(captureKey, Normalize(vertices.front().p - origin));
			capture->ThreadCounters().smsAccepted.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		const bool dispersive = SMS15ruDispersive(vertices);
		const unsigned activeLanes = dispersive ? 1u : lanes;

		SMS15rnChain replayStorage(vertexCapacity);
		const float positionTolerance = 1e-4f * distance;
		std::mt19937 roulette(seeds());
		const auto matchesPath = [&](std::mt19937 &rng, const bool faceFallback, const float tolerance,
				const bool matchContribution = true) {
			const sms15tn::Scope timing(sms15tn::WeightReplay);
			Spectrum unused;
			std::span<mnee15rb::Vertex> repeated(replayStorage.data(), vertexCapacity);
			// 15su BEGIN replay the start distribution used by the first proposal
			const Ray retry = drawStart(rng);
			// 15su END replay the start distribution used by the first proposal
			if (!FindSMS15rnPath(device, scene, receiver, volume, endpointMesh, endpoint, retry,
					wavelength, repeated, unused, nullptr, variableLength, nullptr, useSphereManifold,
					nullptr, nullptr, useSphereManifold && faceFallback) ||
					!SameSMS15rnPath(vertices, repeated, tolerance, useSphereManifold))
				return false;
			if (!sphere || !sphereFaceFallback || !matchContribution)
				return true;
			// A repeated root must pass the same endpoint and transfer gates as the initial root.
			const auto direction = Normalize(repeated.back().p - endpoint);
			if (!MLHeroPathIsScalarSpectrum15ev(unused, 0.f) || unused.Black() || Dot(normal, direction) <= 0.f ||
					(emissionMap && SMS15tiMappedEmission(static_cast<const PointLight &>(*source), emissionMap,
						sampledEmission, direction).Black()))
				return false;
			BSDFEvent repeatedEvent;
			float repeatedPdf, repeatedGeometry;
			Spectrum repeatedResponse;
			std::array<float, 8> repeatedFactors;
			return evaluateReceiver(repeated, repeatedEvent, repeatedPdf, repeatedResponse, repeatedFactors, repeatedGeometry);
		};
		const auto repeatPath = [&]() { return matchesPath(seeds, sphereFaceFallback, positionTolerance); };
		const double smsBasePdf = static_cast<double>(lightPickPdf) * endpointPdf * SMS15rnSelectionProbability;
		if (!(smsBasePdf > 0.) || !std::isfinite(smsBasePdf))
			return;
		const double nativePdfA = receiverPdfW * nativeEventProduct * geometry;
		double inversePdfA;
		sms15rm::RetryWeight sphereRetry;
		// 15rq BEGIN balance through the bounded race
		// Analytic lights are absent from native PATH surface hits, so SMS owns their paths.
		if (triangle && combined && nativePdfA > 0. && std::isfinite(nativePdfA)) {
			const auto race = sms15rq::SampleRace(nativePdfA, smsBasePdf,
				repeatPath, roulette);
			inversePdfA = race.trials / (nativePdfA + smsBasePdf);
			if (recordCombined && race.winner == sms15rq::EXHAUSTED)
				sms15rq::counters.smsExhausted.fetch_add(1u, std::memory_order_relaxed);
		} else {
			const bool longGlassChain = vertices.size() >= smsLongRetryInterfaces;
			const bool warmup = longRetryWarmup && longGlassChain;
			const auto retry = sms15rm::SampleRetryWeight(repeatPath, roulette,
				warmup ? smsLongRetryScale : 4., warmup ? smsLongRetrySurvivalMultiplier : 1u);
			if (recordCombined && longGlassChain) {
				smsLongRetryPaths.fetch_add(1, std::memory_order_relaxed);
				smsLongRetryBoosted.fetch_add(warmup, std::memory_order_relaxed);
				smsLongRetryTrialCount.fetch_add(retry.trials, std::memory_order_relaxed);
				smsLongRetryAbove8192.fetch_add(retry.weight >= 8192., std::memory_order_relaxed);
				AtomicMaxMNEE15rb(smsLongRetryMaxInterfaces, static_cast<unsigned>(vertices.size()));
			}
			inversePdfA = retry.weight / smsBasePdf;
			if (sphere)
				sphereRetry = retry;
			if (history && recordCombined)
				sms15te::counters.retries.fetch_add(retry.trials, std::memory_order_relaxed);
		}
		// 15rq END balance through the bounded race
		if (smsCheckCarportPdf && recordCombined && type == TYPE_SPHERE &&
				(glossyGlassEye || (sphereFaceFallback && stages.usedFallback && stages.interfaces == 6u))) {
			const unsigned family = glossyGlassEye ? 0u : 1u;
			const unsigned slot = smsPdfSlots[family].fetch_add(1, std::memory_order_relaxed);
			if (slot < smsPdfEndpoints) {
				auto &audit = smsPdfResults[family][slot];
				audit.basePdf = smsBasePdf;
				audit.geometry = geometry;
				// Separate RNGs keep this optional check out of the estimator.
				std::seed_seq auditSeed{sample.pixelX, sample.pixelY, slot, family, 0x7f18u};
				std::mt19937 rng(auditSeed), locked = rng, strict = rng;
				for (unsigned i = 0; i < smsPdfStarts; ++i) {
					audit.matches += matchesPath(rng, sphereFaceFallback, positionTolerance);
					audit.lockedMatches += matchesPath(locked, false, positionTolerance);
					audit.strictMatches += matchesPath(strict, sphereFaceFallback, positionTolerance * .25f);
				}
				std::mt19937 auditRoulette(rng());
				for (unsigned i = 0; i < smsPdfWeightSamples; ++i)
					audit.meanRetryWeight += sms15rm::SampleRetryWeight(
						[&]() { return matchesPath(rng, sphereFaceFallback, positionTolerance); }, auditRoulette).weight;
				audit.meanRetryWeight /= smsPdfWeightSamples;
				audit.ratio = audit.meanRetryWeight * audit.matches / smsPdfStarts;
				const auto &light = static_cast<const SphereLight &>(*source);
				SMSSphereReplaySample transfer;
				AuditSMSProfileGeometry(device, scene, receiver, volume, time, wavelength,
					endpoint - light.radius * Vector(normal), light.radius, endpoint, vertices, geometry, transfer);
				audit.finiteOverGeometry = transfer.finiteGeometryOverSMS;
			}
		}
		if (smsCheckRarePdf && recordCombined && type == TYPE_SPHERE && sphereFaceFallback &&
				stages.usedFallback && stages.interfaces == 6u) {
			// The old log has no endpoint coordinates. Verify any geometry candidate using its old
			// deterministic 512-start result and the exact old retry-weight fingerprint.
			const bool geometryMatch = std::abs(geometry - 0.00118835003) < 6e-11;
			const unsigned probe = (!smsRareClaims[0].load(std::memory_order_relaxed) || geometryMatch) ?
				smsRareProbes.fetch_add(1, std::memory_order_relaxed) : 0u;
			if (geometryMatch || (!smsRareClaims[0].load(std::memory_order_relaxed) && probe % 32u == 0u)) {
				unsigned oldHits = 0;
				double oldWeight = 0.;
				bool exact = false;
				if (geometryMatch && !smsRareClaims[1].load(std::memory_order_relaxed)) {
					std::seed_seq oldSeed{sample.pixelX, sample.pixelY, 1u, 1u, 0x7f18u};
					std::mt19937 oldRng(oldSeed);
					for (unsigned i = 0; i < 512; ++i)
						oldHits += matchesPath(oldRng, true, positionTolerance, false);
					if (oldHits == 22u) {
						std::mt19937 oldRoulette(oldRng());
						for (unsigned i = 0; i < 96; ++i)
							oldWeight += sms15rm::SampleRetryWeight(
								[&]() { return matchesPath(oldRng, true, positionTolerance, false); }, oldRoulette).weight;
						oldWeight /= 96.;
						exact = std::abs(oldWeight - 16.1002604) < 1e-6;
					}
				}
				unsigned discoveryHits = 0;
				if (!exact && !smsRareClaims[0].load(std::memory_order_relaxed)) {
					std::seed_seq discoverySeed{sample.pixelX, sample.pixelY, probe, 0x9f4bu};
					std::mt19937 discovery(discoverySeed);
					for (unsigned i = 0; i < 256; ++i)
						discoveryHits += matchesPath(discovery, true, positionTolerance);
				}
				if ((exact || (discoveryHits >= 8u && discoveryHits <= 14u)) &&
						!smsRareClaims[exact].exchange(true, std::memory_order_relaxed)) {
					auto &rare = smsRareResults[exact];
					rare.candidates = probe + 1;
					rare.pixelX = sample.pixelX;
					rare.pixelY = sample.pixelY;
					rare.receiver = origin;
					rare.endpoint = endpoint;
					rare.wavelength = wavelength;
					rare.geometry = geometry;
					rare.legacyHits = oldHits;
					rare.legacyWeight = oldWeight;
					std::mt19937 probabilityRng(rareProbabilitySeed), weightRng(rareWeightSeed),
						weightRoulette(rareRouletteSeed);
					for (unsigned i = 0; i < rareProbabilityTrials; ++i)
						rare.hits += matchesPath(probabilityRng, true, positionTolerance);
					double sumSquaredDeviation = 0.;
					for (unsigned i = 0; i < rareWeightTrials; ++i) {
						const double weight = sms15rm::SampleRetryWeight(
							[&]() { return matchesPath(weightRng, true, positionTolerance); }, weightRoulette).weight;
						const double delta = weight - rare.meanWeight;
						rare.meanWeight += delta / (i + 1);
						sumSquaredDeviation += delta * (weight - rare.meanWeight);
					}
					rare.weightSE = std::sqrt(sumSquaredDeviation / (rareWeightTrials - 1.) / rareWeightTrials);
				}
			}
		}
		// 15ru BEGIN dispersive geometry and film use the same HERO wavelength
		const double factor = transmission.c[0] * geometry * inversePdfA / startAttempts;
		float values[8]{};
		for (unsigned i = 0; i < activeLanes; ++i)
			values[i] = cameraThroughput[i].c[0] * receiverFactors[i] * factor *
				MLHeroPathRGBIllumSample15ev(emission, GetMLHeroWaveLengthAt(i));
		const auto rgb = MLHeroPathReconstructEndpoint15ev(activeLanes, values, true);
		// 15ru END dispersive geometry and film use the same HERO wavelength
		if (!rgb.IsNaN() && !rgb.IsInf()) {
			AddSMSDirect15tf(sample, isolated, source->GetID(), event, rgb);
			// 15te BEGIN train after completing the estimator using the frozen distribution
			if (history && !rgb.Black()) {
				history->Record(vertices.front().p);
				if (recordCombined) {
					sms15te::counters.contributed.fetch_add(1u, std::memory_order_relaxed);
					if (guidedStart)
						sms15te::counters.guidedContributed.fetch_add(1u, std::memory_order_relaxed);
				}
			}
			// 15te END train after completing the estimator using the frozen distribution
			if (!rgb.Black()) {
				for (auto *stats : {mixedStats, sixStats}) {
					if (!stats)
						continue;
					stats->filmed.fetch_add(1, std::memory_order_relaxed);
					stats->trials.fetch_add(sphereRetry.trials, std::memory_order_relaxed);
					stats->terminated.fetch_add(sphereRetry.terminated, std::memory_order_relaxed);
					AtomicAddMNEE15rb(stats->weight, sphereRetry.weight);
					AtomicAddMNEE15rb(stats->inversePdf, inversePdfA);
					AtomicAddMNEE15rb(stats->sumY, rgb.Y());
				}
			}
			// 15sg BEGIN sum actual sphere contributions before the display transform
			if (sphere && recordCombined && sms15sg::current) {
				sms15sg::current->smsAdded.fetch_add(1, std::memory_order_relaxed);
				AtomicAddMNEE15rb(sms15sg::current->smsY, rgb.Y());
				sms15sg::current->RecordChain(true, vertices.size(), rgb.Y());
				// 15sn BEGIN distinguish reflected camera paths in the sphere audit
				if (cameraReflected) {
					sms15sg::current->smsCameraReflected.fetch_add(1, std::memory_order_relaxed);
					AtomicAddMNEE15rb(sms15sg::current->smsCameraReflectedY, rgb.Y());
				} else if (receiverDepth) {
					sms15sg::current->smsCameraAdded.fetch_add(1, std::memory_order_relaxed);
					AtomicAddMNEE15rb(sms15sg::current->smsCameraY, rgb.Y());
				}
				// 15sn END distinguish reflected camera paths in the sphere audit
			}
			// 15sg END sum actual sphere contributions before the display transform
			// 15ru BEGIN preserve CIE radiance after a camera-side spectral collapse
			if (afterDispersionSnapshot)
				MLHeroPathContinuationRecord15ev(source->GetID(), rgb);
			if (recordCombined && dispersive && !MLHeroPathIsScalarSpectrum15ev(response, 0.f))
				sms15rq::spectralCounters[afterDispersionSnapshot].smsAdded.fetch_add(1u, std::memory_order_relaxed);
			// 15ru END preserve CIE radiance after a camera-side spectral collapse
			if (recordCombined) {
				// 15rv BEGIN analytic contributions to the PATH film
				if (point || sphere)
					sms15rq::analyticAdded[sphere].fetch_add(1u, std::memory_order_relaxed);
				if ((point || sphere) && vertices.size() / 2u <= sms15rq::pointAddedByLength.size()) {
					auto &byLength = point ? sms15rq::pointAddedByLength : sms15rq::sphereAddedByLength;
					byLength[vertices.size() / 2u - 1u].fetch_add(1u, std::memory_order_relaxed);
				}
				// 15rv END analytic contributions to the PATH film
				sms15rq::counters.smsAdded.fetch_add(1u, std::memory_order_relaxed);
				SMS15sfRecordLength(receiverDepth, vertices.size(), false);
				// 15ry BEGIN count area and mesh emission at the actual chain length
				if (triangle && vertices.size() / 2u <= sms15rq::meshByLength.size())
					sms15rq::meshByLength[vertices.size() / 2u - 1u].smsAdded.fetch_add(1u, std::memory_order_relaxed);
				// 15ry END count area and mesh emission at the actual chain length
				if (SMS15smHasSlabBin(receiverDepth, sms15rq::cameraCounters.size()))
					sms15rq::cameraCounters[receiverDepth / 2u - 1u].smsAdded.fetch_add(1u, std::memory_order_relaxed);
			}
			MLHeroRecord15fh(receiverDepth == 0u ? 0u : 1u, rgb, true, receiverDepth + 1u);
		}
    };
    if (recordCombined)
        smsStartAttempts15tj.fetch_add(startAttempts, std::memory_order_relaxed);
    for (unsigned attempt = 0; attempt < startAttempts; ++attempt)
        oneStart();
    // 15tj END
}
// 15rn END isolated SMS film contribution for four flat clear slabs

// 15rp BEGIN replay of a native four-slab meshlight hit
struct SMS15rpNativePrefix {
	Ray receiverRay;
	RayHit receiverHit;
	Point receiverPoint;
	float passThrough = 0.f, receiverPdfW = 0.f, receiverHeroThroughput = 0.f;
	bool combinedEligible = false;
	unsigned environmentLightTypes = 0u;
	unsigned receiverDepth = 0u, receiverLanes = 0u;
	unsigned vertexCount = 0u, vertexBudget = 0u, combinedVertexBudget = 0u;
	bool receiverAfterDispersion = false;
	std::vector<mnee15rb::Vertex> vertices;
	double glassMass = 1.;
};

struct SMS15rpNativeAudit {
	static constexpr unsigned capacity = 4u, trials = 2048u;
	struct Result {
		unsigned matches = 0u, receiverDepth = 0u;
		const char *status = "unsupported";
		double sampledNativePdfA = 0., reconstructedNativePdfA = 0., smsBasePdfA = 0.;
	};

	std::atomic<unsigned> hits{0u};
	std::array<Result, capacity> results{};

	void Reset() {
		hits.store(0u, std::memory_order_relaxed);
		results = {};
	}

	void Log(FILE *file) const {
		const unsigned total = hits.load(std::memory_order_relaxed);
		const unsigned count = std::min(total, capacity);
		unsigned paired = 0u;
		for (unsigned i = 0u; i < count; ++i) {
			const auto &r = results[i];
			const double p = static_cast<double>(r.matches) / trials;
			const double relativeError = r.sampledNativePdfA > 0. && r.reconstructedNativePdfA > 0. ?
				std::abs(r.reconstructedNativePdfA / r.sampledNativePdfA - 1.) : 0.;
			paired += r.matches != 0u && r.reconstructedNativePdfA > 0.;
			fprintf(file, "phase15rp SMS_NATIVE_REPLAY slot=%u status=%s cameraInterfaces=%u matches=%u estimatedP=%.9g "
				"sampledNativePdfA=%.9g reconstructedNativePdfA=%.9g nativeRelativeError=%.9g "
				"smsBasePdfA=%.9g estimatedSmsPdfA=%.9g\n",
				i, r.status, r.receiverDepth, r.matches, p, r.sampledNativePdfA, r.reconstructedNativePdfA,
				relativeError, r.smsBasePdfA, p * r.smsBasePdfA);
		}
		fprintf(file, "phase15rp SMS_NATIVE_SUMMARY hits=%u inspected=%u replayTrialsPerPath=%u "
			"paired=%u filmChanged=0\n", total, count, trials, paired);
	}
};

static SMS15rpNativeAudit sms15rpNativeAudit;

// 15rz BEGIN compare native and reconstructed transport for the same spectral path
struct SMS15rzSpectralPair {
	float wavelength = 0.f;
	double nativeTransport = 0., smsTransport = 0., nativePdfA = 0., smsNativePdfA = 0.;
};

static constexpr unsigned SMS15rzPairCapacity = 64u;
static std::atomic<unsigned> sms15rzPairCount{0u};
static std::array<SMS15rzSpectralPair, SMS15rzPairCapacity> sms15rzPairs;
// 15rz END compare native and reconstructed transport for the same spectral path

static bool KeepSMS15rqNativeHit(IntersectionDevice *device, SceneConstRef scene,
		const SMS15rpNativePrefix &native, const BSDF &emitter, const float time,
		const bool audit, const bool combined, const bool recordCombined, const float rouletteU,
		const SampleResult &sample) {
	const auto source = emitter.GetLightSource();
	if (!source || source->GetType() != slg::TYPE_TRIANGLE)
		return true;
	const auto &light = static_cast<const TriangleLight &>(*source);
	const auto &material = light.sceneObject->GetMaterial();
	if (!light.IsDirectLightSamplingEnabled() || !light.IsVisibleIndirectSpecular() ||
			material.GetEmissionFunc() || !MNEE15rbConstantTexture(material.GetEmitTexture()) ||
			!MNEE15rbMeshFilmOpaque(material, emitter.hitPoint) ||
			Dot(emitter.hitPoint.geometryN, emitter.hitPoint.fixedDir) <=
				material.GetEmittedCosThetaMax() + DEFAULT_COS_EPSILON_STATIC)
		return true;

	float areaPdf;
	if (emitter.GetEmittedRadiance(&areaPdf).Black() || !(areaPdf > 0.f))
		return true;
	const unsigned slot = audit ? sms15rpNativeAudit.hits.fetch_add(1u, std::memory_order_relaxed) :
		SMS15rpNativeAudit::capacity;
	const bool auditHit = slot < SMS15rpNativeAudit::capacity;
	if (!auditHit && !combined)
		return true;
	SMS15rpNativeAudit::Result local;
	auto &record = auditHit ? sms15rpNativeAudit.results[slot] : local;
	record.receiverDepth = native.receiverDepth;

	PathVolumeInfo volume;
	const BSDF receiver(false, false, scene, native.receiverRay, native.receiverHit, native.passThrough, &volume);
	if (Distance(receiver.hitPoint.p, native.receiverPoint) > MachineEpsilon::E(native.receiverPoint)) {
		record.status = "receiverMismatch";
		return true;
	}
	const Point &origin = receiver.hitPoint.p;
	const Point &endpoint = emitter.hitPoint.p;
	const Vector delta = endpoint - origin;
	const float distance = delta.Length();
	if (!(distance > mnee15rb::MIN_DISTANCE))
		return true;
	const Vector direct = delta / distance;
	const Frame frame(direct);
	const Point rayOrigin = receiver.GetRayOrigin(direct);
	const Normal normal = emitter.hitPoint.geometryN;
	const Normal landingNormal = receiver.hitPoint.intoObject ? receiver.hitPoint.shadeN : -receiver.hitPoint.shadeN;
	const float pickPdf = scene.GetLightSources().GetIlluminateLightStrategy().SampleLightPdf(
		light, origin, landingNormal, false);
	if (!(pickPdf > 0.f)) {
		record.status = "noLightProposal";
		return true;
	}
	record.smsBasePdfA = static_cast<double>(pickPdf) * areaPdf * SMS15rnSelectionProbability;

	struct SpectralScope {
		SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
		~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
	} spectralScope;
	const float wavelength = GetMLHeroWaveLengthAt(0u);
	auto sampledStorage = native.vertices;
	const std::span<mnee15rb::Vertex> sampledVertices(sampledStorage.data(), native.vertexCount);
	Spectrum transmission;
	const auto areaJacobian = [&](const std::span<mnee15rb::Vertex> vertices) {
		if (!mnee15rb::ComputeConstraintDerivatives(vertices.size(), vertices.data(), origin, endpoint))
			return 0.f;
		float dx1DxLight, dhDx, geometry;
		return mnee15rb::ComputeTransferDiagnostics(vertices.size(), vertices.data(), origin, endpoint,
			Vector(normal), true, &dx1DxLight, &dhDx, &geometry) == mnee15rb::TRANSFER_OK ? geometry : 0.f;
	};
	const float geometry = areaJacobian(sampledVertices);
	if (!(geometry > 0.f)) {
		record.status = "nativeJacobian";
		return true;
	}
	record.sampledNativePdfA = static_cast<double>(native.receiverPdfW) * native.glassMass * geometry;

	SMS15rnChain replay(native.vertexCount);
	const auto matchesPath = [&](std::mt19937 &rng, double *eventMass) {
		std::span<mnee15rb::Vertex> replayVertices(replay.data(), native.vertexCount);
		const Ray seed = sms15rk::DrawSeed(rng, frame, rayOrigin, 0.f, distance, time);
		return FindSMS15rnPath(device, scene, receiver, volume, light.meshIndex, endpoint, seed,
				wavelength, replayVertices, transmission, eventMass, true) &&
			SameSMS15rnPath(sampledVertices, replayVertices, 1e-4f * distance);
	};
	if (auditHit) {
		std::mt19937 rng(15140u + slot);
		for (unsigned i = 0u; i < SMS15rpNativeAudit::trials; ++i) {
			double eventMass;
			if (matchesPath(rng, &eventMass) && ++record.matches == 1u) {
				BSDFEvent event;
				float pdfW;
				receiver.Evaluate(Normalize(replay[0].p - origin), &event, &pdfW);
				if (event == (DIFFUSE | REFLECT) && pdfW > 0.f)
					record.reconstructedNativePdfA = static_cast<double>(pdfW) * eventMass * areaJacobian(std::span(replay.data(), native.vertexCount));
			}
		}
		record.status = record.matches == 0u ? "noReplayMatch" :
			(record.reconstructedNativePdfA > 0. ? "paired" : "replayPdf");
	}
	// 15rq BEGIN PATH owns native wins and exhausted races
	if (!combined || !(record.sampledNativePdfA > 0.) || !std::isfinite(record.sampledNativePdfA) ||
			!(record.smsBasePdfA > 0.) || !std::isfinite(record.smsBasePdfA))
		return true;
	BSDFEvent event;
	float nativePdfW;
	const Vector receiverDirection = Normalize(sampledVertices.front().p - origin);
	const auto response = receiver.Evaluate(receiverDirection, &event, &nativePdfW);
	const bool dispersive = SMS15ruDispersive(sampledVertices);
	std::array<float, 8> receiverFactors;
	if (!SMS15svReceiverFactors(receiver, receiverDirection, event, response,
			dispersive ? 1u : native.receiverLanes, receiverFactors))
		return true;
	std::seed_seq seed{static_cast<unsigned>(rouletteU * 16777216.f), sample.pixelX, sample.pixelY, 1517u};
	std::mt19937 seeds(seed), branch(seeds());
	// 15rz BEGIN capture the replay of the actual delegated HERO path
	const bool auditPair = recordCombined && dispersive && mlHeroContinuation15ev.active &&
		mlHeroContinuation15ev.valid && mlHeroContinuation15ev.collapsed &&
		sms15rzPairCount.load(std::memory_order_relaxed) < SMS15rzPairCapacity;
	double replayEventProduct = 0.;
	const auto race = sms15rq::SampleRace(record.sampledNativePdfA, record.smsBasePdfA,
		[&]() {
			const sms15tn::Scope timing(sms15tn::WeightReplay);
			return matchesPath(seeds, auditPair ? &replayEventProduct : nullptr);
		}, branch);
	const bool keep = race.winner != sms15rq::SMS;
	if (!keep && auditPair) {
		const unsigned i = sms15rzPairCount.fetch_add(1u, std::memory_order_relaxed);
		if (i < SMS15rzPairCapacity) {
			float replayPdfW, matte;
			BSDFEvent replayEvent;
			const Spectrum value = receiver.Evaluate(Normalize(replay[0].p - origin), &replayEvent, &replayPdfW);
			if (replayEvent == (DIFFUSE | REFLECT) &&
					MLHeroPathMatteLaneMultiplier15ev(receiver.Albedo(), value, wavelength, &matte)) {
				const double nativeTransport = static_cast<double>(mlHeroContinuation15ev.tp[0].c[0]) *
					native.receiverPdfW * native.glassMass;
				const double smsTransport = static_cast<double>(native.receiverHeroThroughput) * matte * transmission.c[0];
				const double smsNativePdfA = replayPdfW * replayEventProduct *
					areaJacobian(std::span(replay.data(), native.vertexCount));
				sms15rzPairs[i] = {wavelength, nativeTransport, smsTransport, record.sampledNativePdfA, smsNativePdfA};
			}
		}
	}
	// 15rz END capture the replay of the actual delegated HERO path
	if (recordCombined) {
		// 15ru BEGIN track native paths delegated to dispersive SMS on colored Matte
		if (!keep && dispersive && !MLHeroPathIsScalarSpectrum15ev(response, 0.f))
			sms15rq::spectralCounters[native.receiverAfterDispersion].nativeDelegated.fetch_add(1u, std::memory_order_relaxed);
		// 15ru END track native paths delegated to dispersive SMS on colored Matte
		(keep ? sms15rq::counters.nativeKept : sms15rq::counters.nativeDelegated)
			.fetch_add(1u, std::memory_order_relaxed);
		if (race.winner == sms15rq::EXHAUSTED)
			sms15rq::counters.nativeExhausted.fetch_add(1u, std::memory_order_relaxed);
		// 15ry BEGIN report competition against native PATH for the same chain
		SMS15sfRecordLength(native.receiverDepth, native.vertexCount, true);
		if (native.vertexCount / 2u <= sms15rq::meshByLength.size()) {
			auto &mesh = sms15rq::meshByLength[native.vertexCount / 2u - 1u];
			(keep ? mesh.nativeKept : mesh.nativeDelegated).fetch_add(1u, std::memory_order_relaxed);
		}
		// 15ry END report competition against native PATH for the same chain
		if (SMS15smHasSlabBin(native.receiverDepth, sms15rq::cameraCounters.size())) {
			auto &camera = sms15rq::cameraCounters[native.receiverDepth / 2u - 1u];
			(keep ? camera.nativeKept : camera.nativeDelegated).fetch_add(1u, std::memory_order_relaxed);
		}
	}
	return keep;
	// 15rq END PATH owns native wins and exhausted races
}
// 15rp END replay of a native four-slab meshlight hit

struct MNEE15rbNativeMeshAudit {
	static constexpr unsigned sampleBudget = 24;
	enum Outcome { INVALID_NATIVE_PDF, LIGHT_OUTSIDE_PROPOSAL, INVALID_MANIFOLD, COMPARED };
	enum ReplayOutcome { NOT_REPLAYED, RECEIVER_REJECTED, NO_GLASS_BLOCKER, SEED_FAILED,
		DIFFERENT_INTERFACES, SOLVER_FAILED, SOLUTION_REJECTED, DIFFERENT_CONNECTION, MATCHED };
	enum MisOutcome { MIS_UNVERIFIED_SUPPORT, MIS_NO_MESH_PROPOSAL, MIS_REQUIRES_RR,
		MIS_DISPERSIVE, MIS_INVALID_REPLAY_PDF, MIS_PAIRED };

	struct Sample {
		Outcome outcome = INVALID_NATIVE_PDF;
		ReplayOutcome replayOutcome = NOT_REPLAYED;
		MisOutcome misOutcome = MIS_UNVERIFIED_SUPPORT;
		mnee15rb::Result replay;
		unsigned pixelX = 0, pixelY = 0, meshIndex = 0, triangleIndex = 0;
		float wavelength = 0.f, contributionY = 0.f, receiverPdfW = 0.f, receiverRR = 0.f;
		std::array<float, 2> eventMass{}, glassRR{};
		float lightPickPdf = 0.f, trianglePdfA = 0.f, geometry = 0.f, residual = 0.f;
		float maxReplayVertexDelta = 0.f, replayReceiverDirectionDelta = 0.f;
		unsigned checkedGlassMasses = 0;
		float maxGlassMassDelta = 0.f;
		double nativePdfA = 0., meshProposalPdfA = 0.;
		double reconstructedNativePdfA = 0., nativePowerWeight = 0., meshPowerWeight = 0.;
	};

	std::atomic<unsigned long long> hits{0};
	std::atomic<float> maxContributionY{0.f};
	std::array<Sample, sampleBudget> samples{};
};

static MNEE15rbNativeMeshAudit mnee15rbNativeMeshHits;

static MNEE15rbNativeMeshAudit::ReplayOutcome ReplayMNEE15rbNativeMeshHit(
		IntersectionDevice *device, SceneConstRef scene, const MNEE15rbNativeMeshPrefix &prefix,
		const BSDF &emitter, const Vector &seedDirection, const float minEmissionCos,
		const std::array<mnee15rb::Vertex, 2> &nativeVertices,
		MNEE15rbNativeMeshAudit::Sample &sample) {
	using Audit = MNEE15rbNativeMeshAudit;
	struct SpectralScope {
		SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
		~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
	} spectralScope;

	PathVolumeInfo volume;
	const BSDF receiver(false, false, scene, prefix.receiverRay, prefix.receiverHit,
		prefix.receiverPassThrough, &volume);
	if ((receiver.hitPoint.p - prefix.receiver).LengthSquared() >
			Sqr(MachineEpsilon::E(prefix.receiver)))
		return Audit::RECEIVER_REJECTED;
	const Point &endpoint = emitter.hitPoint.p;
	const Normal &lightNormal = emitter.hitPoint.geometryN;
	const Point origin = receiver.GetRayOrigin(seedDirection);
	// Match TriangleLight::Illuminate's offset on the emitting side. Newton
	// still uses the original sampled surface position as its fixed endpoint.
	const Vector delta = endpoint + Vector(lightNormal * MachineEpsilon::E(endpoint)) - origin;
	const float distance = delta.Length();
	if (!std::isfinite(distance) || distance <= mnee15rb::MIN_DISTANCE)
		return Audit::RECEIVER_REJECTED;
	const Ray seedRay(origin, delta / distance, 0.f, distance, prefix.receiverRay.time);
	BSDFEvent event;
	float pdfW;
	const Spectrum seedEval = receiver.Evaluate(seedRay.d, &event, &pdfW);
	if (seedEval.Black() || seedEval.IsNaN() || seedEval.IsInf())
		return Audit::RECEIVER_REJECTED;

	// Use a fixed shadow pass-through sample for this diagnostic. The
	// ordinary glass fixture has no alpha or shadow transparency.
	PathVolumeInfo shadowVolume(volume);
	Ray shadowRay(seedRay);
	RayHit shadowHit;
	BSDF blocker;
	Spectrum connectionThroughput;
	if (!scene.Intersect(device, EYE_RAY | SHADOW_RAY, &shadowVolume, .5f,
			&shadowRay, &shadowHit, &blocker, &connectionThroughput, nullptr, nullptr, true) ||
			blocker.GetMaterialType() != GLASS)
		return Audit::NO_GLASS_BLOCKER;

	std::array<mnee15rb::Vertex, mnee15rb::MAX_VERTICES> solved;
	auto &result = sample.replay;
	if (!mnee15rb::BuildSeed(device, scene, volume, seedRay,
			sample.wavelength, solved.data(), &result))
		return Audit::SEED_FAILED;
	if (result.vertexCount != nativeVertices.size())
		return Audit::DIFFERENT_INTERFACES;
	if (!mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, seedRay.time,
			solved.data(), &result, sample.wavelength, nullptr, mnee15rb::SOLVER_THRESHOLD, false))
		return Audit::SOLVER_FAILED;

	bool withinTolerance = true;
	for (unsigned i = 0; i < nativeVertices.size(); ++i) {
		const auto &native = nativeVertices[i];
		const auto &candidate = solved[i];
		if (candidate.meshIndex != native.meshIndex || candidate.glassMaterial != native.glassMaterial ||
				Dot(candidate.ng, native.ng) < 1.f - 1e-5f)
			return Audit::DIFFERENT_INTERFACES;
		const Point &from = i ? nativeVertices[i - 1].p : prefix.receiver;
		const float tolerance = mnee15rb::SegmentTolerance(from, native.p, (native.p - from).Length());
		const float vertexDelta = (candidate.p - native.p).Length();
		sample.maxReplayVertexDelta = std::max(sample.maxReplayVertexDelta, vertexDelta);
		withinTolerance &= vertexDelta <= tolerance;
	}
	const Vector receiverDirection = Normalize(solved[0].p - prefix.receiver);
	sample.replayReceiverDirectionDelta =
		(receiverDirection - Normalize(nativeVertices[0].p - prefix.receiver)).Length();
	const float emissionCos = Dot(lightNormal, Normalize(solved[1].p - endpoint));
	const Spectrum receiverEval = receiver.Evaluate(receiverDirection, &event, &pdfW);
	Spectrum transmission;
	std::array<mnee15rb::GlassInterfaceAudit, mnee15rb::MAX_VERTICES> interfaces;
	if (!std::isfinite(emissionCos) || emissionCos < minEmissionCos ||
			receiverEval.Black() || receiverEval.IsNaN() || receiverEval.IsInf() ||
			!mnee15rb::AuditSolutionPath(device, result.vertexCount, solved.data(),
				prefix.receiver, endpoint, sample.wavelength, seedRay.time, &transmission, &interfaces, false))
		return Audit::SOLUTION_REJECTED;
	if (!withinTolerance)
		return Audit::DIFFERENT_CONNECTION;

	if (!prefix.rrInactive || sample.receiverRR != 1.f ||
			sample.glassRR[0] != 1.f || sample.glassRR[1] != 1.f) {
		sample.misOutcome = Audit::MIS_REQUIRES_RR;
		return Audit::MATCHED;
	}
	if (solved[0].glassMaterial->HasMLHeroDispersion(solved[0].materialHitPoint) ||
			solved[1].glassMaterial->HasMLHeroDispersion(solved[1].materialHitPoint)) {
		sample.misOutcome = Audit::MIS_DISPERSIVE;
		return Audit::MATCHED;
	}

	float dx1DxLight, dhDx, geometry;
	const auto transfer = mnee15rb::ComputeTransferDiagnostics(result.vertexCount, solved.data(),
		prefix.receiver, endpoint, Vector(lightNormal), true, &dx1DxLight, &dhDx, &geometry);
	const double reconstructedPdf = transfer == mnee15rb::TRANSFER_OK ?
		static_cast<double>(pdfW) * interfaces[0].nativeEventMass * interfaces[1].nativeEventMass * geometry : 0.;
	if (event != (DIFFUSE | REFLECT) || !(reconstructedPdf > 0. && std::isfinite(reconstructedPdf))) {
		sample.misOutcome = Audit::MIS_INVALID_REPLAY_PDF;
		return Audit::MATCHED;
	}
	// Compute one weight from the actual native path and the other from
	// the MNEE replay's independently reconstructed competing density.
	sample.reconstructedNativePdfA = reconstructedPdf;
	sample.nativePowerWeight = MNEE15rbPowerWeight(sample.nativePdfA, sample.meshProposalPdfA);
	sample.meshPowerWeight = MNEE15rbPowerWeight(sample.meshProposalPdfA, reconstructedPdf);
	sample.misOutcome = Audit::MIS_PAIRED;
	return Audit::MATCHED;
}

static void RecordMNEE15rbNativeMeshHit(IntersectionDevice *device,
		SceneConstRef scene, const MNEE15rbNativeMeshPrefix &prefix,
		const BSDF &emitter, const TriangleLight &light, const float directPdfA,
		const SampleResult &sampleResult, const Spectrum &contribution) {
	using Audit = MNEE15rbNativeMeshAudit;
	auto &audit = mnee15rbNativeMeshHits;
	const float contributionY = contribution.Y();
	if (std::isfinite(contributionY))
		AtomicMaxMNEE15rb(audit.maxContributionY, contributionY);
	const auto slot = audit.hits.fetch_add(1, std::memory_order_relaxed);
	if (slot >= Audit::sampleBudget)
		return;

	auto &sample = audit.samples[slot];
	sample.pixelX = sampleResult.pixelX;
	sample.pixelY = sampleResult.pixelY;
	sample.meshIndex = light.meshIndex;
	sample.triangleIndex = light.triangleIndex;
	sample.wavelength = GetMLHeroWaveLengthAt(0u);
	sample.contributionY = contributionY;
	sample.receiverPdfW = prefix.receiverPdfW;
	sample.receiverRR = prefix.receiverRR;
	for (unsigned i = 0; i < prefix.glass.size(); ++i) {
		sample.eventMass[i] = prefix.glass[i].eventMass;
		sample.glassRR[i] = prefix.glass[i].rr;
	}
	const double nativePdfW = static_cast<double>(sample.receiverPdfW) * sample.receiverRR *
		sample.eventMass[0] * sample.glassRR[0] * sample.eventMass[1] * sample.glassRR[1];
	if (!(nativePdfW > 0. && std::isfinite(nativePdfW)))
		return;

	sample.outcome = Audit::LIGHT_OUTSIDE_PROPOSAL;
	if (!light.IsDirectLightSamplingEnabled()) {
		sample.nativePowerWeight = 1.;
		sample.misOutcome = Audit::MIS_NO_MESH_PROPOSAL;
		return;
	}
	const auto &material = light.sceneObject->GetMaterial();
	const Point &endpoint = emitter.hitPoint.p;
	const Vector delta = endpoint - prefix.receiver;
	const float distance = delta.Length();
	if (material.GetEmissionFunc() ||
			!(distance > mnee15rb::MIN_DISTANCE) || !std::isfinite(distance) ||
			!std::isfinite(directPdfA) || directPdfA <= 0.f)
		return;
	const Vector seedDirection = delta / distance;
	const float minEmissionCos = material.GetEmittedCosThetaMax() + DEFAULT_COS_EPSILON_STATIC;
	if (Dot(emitter.hitPoint.geometryN, -seedDirection) < minEmissionCos ||
			Dot(emitter.hitPoint.geometryN, emitter.hitPoint.fixedDir) < minEmissionCos ||
			Dot(prefix.receiverSamplingNormal, seedDirection) <= 0.f)
		return;
	sample.lightPickPdf = scene.GetLightSources().GetIlluminateLightStrategy().SampleLightPdf(
		light, prefix.receiver, prefix.receiverSamplingNormal, false);
	sample.trianglePdfA = directPdfA;
	if (sample.lightPickPdf == 0.f) {
		sample.nativePowerWeight = 1.;
		sample.misOutcome = Audit::MIS_NO_MESH_PROPOSAL;
		return;
	}
	if (!(sample.lightPickPdf > 0.f && std::isfinite(sample.lightPickPdf)))
		return;

	sample.outcome = Audit::INVALID_MANIFOLD;
	std::array<mnee15rb::Vertex, 2> vertices;
	PathVolumeInfo volume;
	for (unsigned i = 0; i < vertices.size(); ++i) {
		const auto &bounce = prefix.glass[i];
		const BSDF glass(false, false, scene, bounce.ray, bounce.hit, bounce.passThrough, &volume);
		if (!mnee15rb::SetupVertex(glass, bounce.hit.meshIndex, sample.wavelength, &vertices[i]))
			return;
		volume.Update(static_cast<BSDFEvent>(SPECULAR | TRANSMIT), glass);
	}
	if (!mnee15rb::ComputeConstraintDerivatives(vertices.size(), vertices.data(), prefix.receiver, endpoint))
		return;
	sample.residual = mnee15rb::ConstraintResidual(vertices.size(), vertices.data());
	if (!std::isfinite(sample.residual) || sample.residual >= mnee15rb::SOLVER_THRESHOLD)
		return;
	float dx1DxLight, dhDx;
	const auto transfer = mnee15rb::ComputeTransferDiagnostics(vertices.size(), vertices.data(),
		prefix.receiver, endpoint, Vector(emitter.hitPoint.geometryN), true,
		&dx1DxLight, &dhDx, &sample.geometry);
	if (transfer != mnee15rb::TRANSFER_OK || sample.geometry <= 0.f)
		return;

	for (unsigned i = 0; i < vertices.size(); ++i) {
		mnee15rb::GlassInterfaceAudit glassInterface;
		float directionDelta;
		const auto outcome = mnee15rb::AuditMaterialInterface(vertices.size(), i, vertices.data(),
			prefix.receiver, endpoint, sample.wavelength, nullptr, &directionDelta, &glassInterface);
		if (outcome == mnee15rb::MATERIAL_OK && directionDelta <= mnee15rb::SOLVER_THRESHOLD) {
			++sample.checkedGlassMasses;
			sample.maxGlassMassDelta = std::max(sample.maxGlassMassDelta,
				fabsf(sample.eventMass[i] - glassInterface.nativeEventMass));
		}
	}

	// Compare densities per unit emitter area, conditional on the HERO sample.
	sample.nativePdfA = nativePdfW * sample.geometry;
	sample.meshProposalPdfA = static_cast<double>(sample.lightPickPdf) * directPdfA *
		mnee15rb::ACTIVE_SELECTION_PROBABILITY;
	sample.outcome = Audit::COMPARED;
	sample.replayOutcome = ReplayMNEE15rbNativeMeshHit(device, scene, prefix, emitter,
		seedDirection, minEmissionCos, vertices, sample);
}

// Independent reference for a homogeneous, plane-parallel slab. In the
// exterior medium the tangential sine is conserved across both interfaces.
static void MeasureMNEE15rbTriangleJacobian(const Point &receiver, const Point &endpoint,
		const Normal &normal, const mnee15rb::Vertex *vertices, const unsigned vertexCount,
		const double edgeDistance, MNEE15rbTriangleEndpointAudit::Connection &connection) {
	if (vertexCount != 2u || vertices[0].meshIndex != vertices[1].meshIndex ||
			vertices[0].glassMaterial != vertices[1].glassMaterial ||
			vertices[0].eta != vertices[1].eta ||
			(vertices[0].ng + vertices[1].ng).LengthSquared() > 1.e-10f)
		return;
	for (unsigned i = 0; i < vertexCount; ++i) {
		const auto &surface = vertices[i];
		if ((surface.n - surface.ng).LengthSquared() > 1.e-10f ||
				surface.dndu.LengthSquared() > 1.e-10f || surface.dndv.LengthSquared() > 1.e-10f)
			return;
	}

	const auto length = [](const Vector &v) { return std::hypot(v.x, v.y, static_cast<double>(v.z)); };
	const double axisLength = length(vertices[0].ng);
	const std::array<double, 3> axis{{-vertices[0].ng.x / axisLength,
		-vertices[0].ng.y / axisLength, -vertices[0].ng.z / axisLength}};
	const auto project = [&](const Vector &v) {
		return v.x * axis[0] + v.y * axis[1] + v.z * axis[2];
	};
	const double before = project(vertices[0].p - receiver);
	const double thickness = project(vertices[1].p - vertices[0].p);
	const double after = project(endpoint - vertices[1].p);
	const double step = std::min(.02, edgeDistance * .125);
	const double eta = vertices[0].eta;
	if (!(before > 0. && thickness > 0. && after > 0. && step >= 1.e-5))
		return;

	Vector u, v;
	CoordinateSystem(Vector(normal), &u, &v);
	const std::array<double, 3> delta{{static_cast<double>(endpoint.x) - receiver.x,
		static_cast<double>(endpoint.y) - receiver.y, static_cast<double>(endpoint.z) - receiver.z}};
	const auto direction = [&](const Vector &tangent, const double offset) {
		const std::array<double, 3> shifted{{delta[0] + offset * tangent.x,
			delta[1] + offset * tangent.y, delta[2] + offset * tangent.z}};
		const double height = shifted[0] * axis[0] + shifted[1] * axis[1] + shifted[2] * axis[2];
		std::array<double, 3> lateral;
		for (unsigned i = 0; i < 3; ++i)
			lateral[i] = shifted[i] - height * axis[i];
		const double radius = std::hypot(lateral[0], lateral[1], lateral[2]);
		// Invert lateral displacement from Snell's law by bisection. The
		// two normal distances outside the glass share the same angle.
		double lo = 0., hi = std::min(1., eta);
		for (unsigned i = 0; i < 52; ++i) {
			const double sine = .5 * (lo + hi);
			const double glassSine = sine / eta;
			const double displacement = (height - thickness) * sine / std::sqrt(1. - sine * sine) +
				thickness * glassSine / std::sqrt(1. - glassSine * glassSine);
			if (displacement < radius)
				lo = sine;
			else
				hi = sine;
		}
		const double sine = .5 * (lo + hi);
		const double cosine = std::sqrt(1. - sine * sine);
		const double lateralScale = radius > 0. ? sine / radius : 0.;
		for (unsigned i = 0; i < 3; ++i)
			lateral[i] = cosine * axis[i] + lateralScale * lateral[i];
		return lateral;
	};

	const auto center = direction(u, 0.);
	const auto measure = [&](const double h) {
		const auto uPlus = direction(u, h), uMinus = direction(u, -h);
		const auto vPlus = direction(v, h), vMinus = direction(v, -h);
		std::array<double, 3> du, dv;
		for (unsigned i = 0; i < 3; ++i) {
			du[i] = (uPlus[i] - uMinus[i]) / (2. * h);
			dv[i] = (vPlus[i] - vMinus[i]) / (2. * h);
		}
		// Project the differential area of the direction map onto the
		// tangent plane of the unit sphere: d(steradian) / d(emitter area).
		return std::abs(center[0] * (du[1] * dv[2] - du[2] * dv[1]) +
			center[1] * (du[2] * dv[0] - du[0] * dv[2]) +
			center[2] * (du[0] * dv[1] - du[1] * dv[0]));
	};
	connection.differenceStep = step;
	connection.numericalGeometry = measure(step);
	connection.halfStepGeometry = measure(.5 * step);
}

// 15rc BEGIN dispersion probe
static void ProbeMNEE15rbTriangleDispersion(IntersectionDevice *device, SceneConstRef scene,
		const PathVolumeInfo &volume, const BSDF &receiver, const Ray &seed, const Point &endpoint,
		const Normal &lightNormal, const double edgeDistance,
		std::array<MNEE15rbTriangleEndpointAudit::DispersionProbe, 2> &probes) {
	struct SpectralScope {
		SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
		~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
	} spectralScope;
	constexpr std::array<float, 2> wavelengths{{450.f, 650.f}};
	for (unsigned i = 0; i < probes.size(); ++i) {
		auto &probe = probes[i];
		probe.wavelength = wavelengths[i];
		std::array<mnee15rb::Vertex, mnee15rb::MAX_VERTICES> vertices;
		mnee15rb::Result result;
		probe.status = "seedFailed";
		if (!mnee15rb::BuildSeed(device, scene, volume, seed, probe.wavelength, vertices.data(), &result))
			continue;
		probe.status = "unsupportedSlab";
		if (result.vertexCount != 2u || vertices[0].meshIndex != vertices[1].meshIndex ||
				vertices[0].glassMaterial != vertices[1].glassMaterial ||
				(vertices[0].ng + vertices[1].ng).LengthSquared() > 1e-10f ||
				!vertices[0].glassMaterial->HasMLHeroDispersion(vertices[0].materialHitPoint))
			continue;

		probe.eta = vertices[0].eta;
		probe.status = "newtonFailed";
		const bool solved = mnee15rb::NewtonSolve(device, scene, volume, receiver, endpoint, seed.time,
			vertices.data(), &result, probe.wavelength, nullptr,
			MNEE15rbTriangleEndpointAudit::strictThreshold, false);
		probe.residual = result.finalResidual;
		if (!solved)
			continue;

		probe.entry = vertices[0].p;
		probe.exit = vertices[1].p;
		float dx1DxLight, dhDx;
		probe.status = "transferFailed";
		if (mnee15rb::ComputeTransferDiagnostics(2u, vertices.data(), receiver.hitPoint.p, endpoint,
				Vector(lightNormal), true, &dx1DxLight, &dhDx, &probe.geometry) != mnee15rb::TRANSFER_OK)
			continue;
		Spectrum transmission;
		probe.status = "transportFailed";
		if (!mnee15rb::AuditSolutionPath(device, 2u, vertices.data(), receiver.hitPoint.p, endpoint,
				probe.wavelength, seed.time, &transmission, nullptr, false))
			continue;

		MNEE15rbTriangleEndpointAudit::Connection reference;
		MeasureMNEE15rbTriangleJacobian(receiver.hitPoint.p, endpoint, lightNormal,
			vertices.data(), 2u, edgeDistance, reference);
		probe.snellGeometry = reference.halfStepGeometry;
		probe.transmission = transmission.Y();
		probe.status = "solved";
	}
}

// 15rc END dispersion probe
static MNEE15rbTriangleEndpointAudit::PdfOutcome CompareMNEE15rbTrianglePdfs(
		const BSDF &receiver, const mnee15rb::Vertex *vertices, const unsigned vertexCount,
		const std::array<mnee15rb::GlassInterfaceAudit, mnee15rb::MAX_VERTICES> &interfaceAudit,
		const MNEE15rbTriangleEndpointAudit::PdfOutcome prefixExclusion,
		const bool nativeRRInactive, const double meshPdfA,
		MNEE15rbTriangleEndpointAudit::Connection &connection) {
	using Audit = MNEE15rbTriangleEndpointAudit;
	if (prefixExclusion != Audit::PDF_NOT_TESTED)
		return prefixExclusion;
	if (vertexCount != 2u)
		return Audit::PDF_GLASS_COUNT;
	if (vertices[0].meshIndex != vertices[1].meshIndex)
		return Audit::PDF_GLASS_MESH;
	if (!nativeRRInactive)
		return Audit::PDF_REQUIRES_RR;

	const auto direction = Normalize(vertices[0].p - receiver.hitPoint.p);
	BSDFEvent event;
	const Spectrum receiverEval = receiver.Evaluate(direction, &event, &connection.receiverPdfW);
	if (receiverEval.Black() || receiverEval.IsNaN() || receiverEval.IsInf() ||
			event != (DIFFUSE | REFLECT) ||
			!std::isfinite(connection.receiverPdfW) || connection.receiverPdfW <= 0.f)
		return Audit::PDF_INVALID;
	for (unsigned i = 0; i < vertexCount; ++i)
		connection.nativeGlassMass[i] = interfaceAudit[i].nativeEventMass;
	// Both alternatives are measured per unit emitter area, conditional
	// on the HERO sample. No RR is active on these three vertices.
	const double nativePdfA = static_cast<double>(connection.receiverPdfW) *
		connection.nativeGlassMass[0] * connection.nativeGlassMass[1] * connection.geometry;
	if (!(nativePdfA > 0. && std::isfinite(nativePdfA) && meshPdfA > 0. && std::isfinite(meshPdfA)))
		return Audit::PDF_INVALID;
	connection.nativePdfA = nativePdfA;
	connection.meshPdfA = meshPdfA;
	connection.nativePowerWeight = MNEE15rbPowerWeight(nativePdfA, meshPdfA);
	connection.meshPowerWeight = MNEE15rbPowerWeight(meshPdfA, nativePdfA);
	return Audit::PDF_COMPARED;
}

static MNEE15rbTriangleEndpointAudit::RefractionCones CompareMNEE15rbRefractionCones(
		const mnee15rb::Vertex &entry, const mnee15rb::Vertex &exit) {
	using Audit = MNEE15rbTriangleEndpointAudit;
	Audit::RefractionCones cones;
	const double axisCos = -Dot(entry.ng, exit.ng);
	if (axisCos >= 1. - 1e-5)
		return cones;

	cones.outcome = Audit::CONE_UNSUPPORTED_OPTICS;
	if (entry.meshIndex != exit.meshIndex || entry.glassMaterial != exit.glassMaterial ||
			!entry.materialHitPoint.intoObject || exit.materialHitPoint.intoObject)
		return cones;
	const auto constantTexture = [](const TextureConstPtr &texture) {
		return !texture || texture->GetType() == CONST_FLOAT || texture->GetType() == CONST_FLOAT3;
	};
	const auto &glass = *entry.glassMaterial;
	if (!constantTexture(glass.GetExteriorIOR()) || !constantTexture(glass.GetInteriorIOR()) ||
			!constantTexture(glass.GetCauchyB()))
		return cones;
	for (const auto *surface : {&entry, &exit}) {
		if (surface->materialHitPoint.interiorVolume || surface->materialHitPoint.exteriorVolume ||
				(surface->n - surface->ng).LengthSquared() > 1e-10f ||
				surface->dndu.LengthSquared() > 1e-10f || surface->dndv.LengthSquared() > 1e-10f)
			return cones;
	}

	// A straight segment inside homogeneous glass must lie in both cones.
	// At entry Snell bounds its angle to the inward normal. At exit the
	// outward normal and the critical angle give the second bound.
	cones.entryEta = entry.eta;
	cones.exitEta = exit.eta;
	cones.axisAngle = std::acos(std::clamp(axisCos, -1., 1.));
	cones.entryLimit = std::asin(std::min(1., 1. / cones.entryEta));
	cones.exitLimit = std::asin(std::min(1., 1. / cones.exitEta));
	cones.gap = cones.axisAngle - cones.entryLimit - cones.exitLimit;
	cones.outcome = cones.gap > 1e-5 ? Audit::CONE_DISJOINT : Audit::CONE_NOT_EXCLUDED;
	return cones;
}

static MNEE15rbTriangleEndpointAudit::SolveOutcome SolveMNEE15rbTriangleConnection(
		IntersectionDevice *device, SceneConstRef scene, const PathVolumeInfo &pathVolume,
		const BSDF &receiver, const Ray &seedRay, const Point &endpoint, const Normal &normal,
		const float emittedCosThetaMax, const double edgeDistance,
		const MNEE15rbTriangleEndpointAudit::PdfOutcome prefixExclusion,
		const bool nativeRRInactive, const double meshPdfA,
		MNEE15rbTriangleEndpointAudit::Connection &connection) {
	using Audit = MNEE15rbTriangleEndpointAudit;
	if (receiver.IsVolume() || receiver.IsShadowCatcher() ||
			pathVolume.HasCurrentVolume() || pathVolume.GetListSize() != 0u)
		return Audit::UNSUPPORTED_RECEIVER;

	struct SpectralScope {
		SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
		~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
	} spectralScope;
	connection.wavelength = GetMLHeroWaveLengthAt(0u);
	auto &result = connection.solver;
	std::array<mnee15rb::Vertex, mnee15rb::MAX_VERTICES> vertices;
	if (!mnee15rb::BuildSeed(device, scene, pathVolume, seedRay,
			connection.wavelength, vertices.data(), &result))
		return Audit::SEED_FAILED;
	if (result.vertexCount == connection.seedInterfaces.size()) {
		for (unsigned i = 0; i < connection.seedInterfaces.size(); ++i) {
			const auto &vertex = vertices[i];
			connection.seedInterfaces[i] = {vertex.meshIndex, vertex.triangleIndex, vertex.p, vertex.ng};
		}
		connection.refractionCones = CompareMNEE15rbRefractionCones(vertices[0], vertices[1]);
	}

	// Both runs start from the same glass hits and use the same wavelength.
	std::array<mnee15rb::Vertex, mnee15rb::MAX_VERTICES> strictVertices;
	std::copy_n(vertices.data(), result.vertexCount, strictVertices.data());
	auto &strict = connection.strictSolver;
	strict.vertexCount = result.vertexCount;
	if (mnee15rb::NewtonSolve(device, scene, pathVolume, receiver, endpoint, seedRay.time,
			strictVertices.data(), &strict, connection.wavelength, nullptr, Audit::strictThreshold, false)) {
		float dx1DxLight, dhDx, geometry;
		const auto transfer = mnee15rb::ComputeTransferDiagnostics(strict.vertexCount,
			strictVertices.data(), receiver.hitPoint.p, endpoint, Vector(normal), true,
			&dx1DxLight, &dhDx, &geometry);
		if (transfer == mnee15rb::TRANSFER_OK && geometry > 0.f)
			connection.strictGeometry = geometry;
	}
	if (!mnee15rb::NewtonSolve(device, scene, pathVolume, receiver, endpoint, seedRay.time,
			vertices.data(), &result, connection.wavelength, nullptr, mnee15rb::SOLVER_THRESHOLD,
			false, &connection.terminalProjection))
		return Audit::NEWTON_FAILED;

	const Vector emissionDirection = vertices[result.vertexCount - 1u].p - endpoint;
	const float emissionDistance = emissionDirection.Length();
	if (!std::isfinite(emissionDistance) || emissionDistance < mnee15rb::MIN_DISTANCE)
		return Audit::EMISSION_REJECTED;
	connection.solvedCos = Dot(normal, emissionDirection / emissionDistance);
	if (!std::isfinite(connection.solvedCos) ||
			connection.solvedCos < emittedCosThetaMax + DEFAULT_COS_EPSILON_STATIC)
		return Audit::EMISSION_REJECTED;

	const auto transfer = mnee15rb::ComputeTransferDiagnostics(result.vertexCount,
		vertices.data(), receiver.hitPoint.p, endpoint, Vector(normal), true,
		&connection.dx1DxLight, &connection.dhDx, &connection.geometry);
	if (transfer != mnee15rb::TRANSFER_OK || connection.geometry <= 0.f)
		return Audit::TRANSFER_FAILED;
	std::array<mnee15rb::GlassInterfaceAudit, mnee15rb::MAX_VERTICES> interfaceAudit;
	if (!mnee15rb::AuditSolutionPath(device, result.vertexCount, vertices.data(),
			receiver.hitPoint.p, endpoint, connection.wavelength, seedRay.time,
			&connection.transmission, &interfaceAudit, false))
		return Audit::TRANSPORT_FAILED;
	MeasureMNEE15rbTriangleJacobian(receiver.hitPoint.p, endpoint, normal, vertices.data(),
		result.vertexCount, edgeDistance, connection);
	connection.pdfOutcome = CompareMNEE15rbTrianglePdfs(receiver, vertices.data(), result.vertexCount,
		interfaceAudit, prefixExclusion, nativeRRInactive, meshPdfA, connection);
	return Audit::SOLVED;
}

static void RecordMNEE15rbTriangleEndpoint(IntersectionDevice *device, SceneConstRef scene,
		const PathVolumeInfo &pathVolume, const BSDF &receiver, const TriangleLight &light,
		const float u0, const float u1, const Ray &shadowRay, const float directPdfW,
		const float lightPickPdf, const MNEE15rbTriangleEndpointAudit::PdfOutcome prefixExclusion,
		// 15rc BEGIN dispersion probe parameter
		const bool probeDispersion,
		// 15rc END dispersion probe parameter
		const bool nativeRRInactive) {
	using Audit = MNEE15rbTriangleEndpointAudit;
	auto &audit = mnee15rbTriangleEndpoints;
	// Reserve half of the work for camera hits on a matte surface so
	// indirect receivers cannot consume the entire diagnostic budget.
	const unsigned pool = (prefixExclusion == Audit::PDF_INDIRECT ||
		prefixExclusion == Audit::PDF_NON_MATTE) ? 1u : 0u;
	auto &inspected = audit.inspected[pool];
	unsigned slot = inspected.load(std::memory_order_relaxed);
	do {
		if (slot >= Audit::poolBudget)
			return;
	} while (!inspected.compare_exchange_weak(slot, slot + 1,
		std::memory_order_relaxed, std::memory_order_relaxed));

	const auto &material = light.sceneObject->GetMaterial();
	if (material.GetEmissionFunc()) {
		audit.unsupportedEmission.fetch_add(1, std::memory_order_relaxed);
		return;
	}

	// Repeat Illuminate's sampling before its ray origin and endpoint offsets.
	const auto &mesh = light.sceneObject->GetExtMesh();
	Transform localToWorld;
	mesh.GetLocal2World(shadowRay.time, localToWorld);
	Point endpoint;
	float b0, b1, b2;
	mesh.Sample(localToWorld, light.triangleIndex, u0, u1, &endpoint, &b0, &b1, &b2);
	const Normal normal = mesh.GetGeometryNormal(localToWorld, light.triangleIndex);
	const Vector delta = endpoint - receiver.hitPoint.p;
	const double distanceSquared = delta.LengthSquared();
	const double projectedDistance = Dot(normal, -delta);
	const double area = mesh.GetTriangleArea(localToWorld, light.triangleIndex);
	if (!(distanceSquared > 0. && std::isfinite(distanceSquared) &&
			projectedDistance > 0. && std::isfinite(projectedDistance) &&
			area > 0. && std::isfinite(area) &&
			directPdfW > 0.f && std::isfinite(directPdfW) &&
			lightPickPdf > 0.f && std::isfinite(lightPickPdf))) {
		audit.invalid.fetch_add(1, std::memory_order_relaxed);
		return;
	}

	const double cosAtLight = projectedDistance / sqrt(distanceSquared);
	const double pdfA = directPdfW * cosAtLight / distanceSquared;
	const double expectedPdfA = 1. / area;
	const double pdfRelativeError = fabs(pdfA - expectedPdfA) / expectedPdfA;
	AtomicMaxMNEE15rb(audit.maxPdfRelativeError, pdfRelativeError);
	if (pdfRelativeError > 1.e-5)
		audit.pdfMismatches.fetch_add(1, std::memory_order_relaxed);
	AtomicMaxMNEE15rb(audit.maxShadowEndpointOffset,
		static_cast<double>((shadowRay(shadowRay.maxt) - endpoint).Length()));

	auto &connection = audit.connections[pool * Audit::poolBudget + slot];
	connection.meshIndex = light.meshIndex;
	connection.triangleIndex = light.triangleIndex;
	connection.receiver = receiver.hitPoint.p;
	connection.receiverNormal = receiver.hitPoint.geometryN;
	connection.endpoint = endpoint;
	connection.seedCos = static_cast<float>(cosAtLight);
	// Each barycentric coordinate times its altitude is the distance to
	// the opposite edge. Keep both central differences on this emitter.
	const Triangle &triangle = mesh.GetTriangles()[light.triangleIndex];
	const Point p0 = mesh.GetVertex(localToWorld, triangle.v[0]);
	const Point p1 = mesh.GetVertex(localToWorld, triangle.v[1]);
	const Point p2 = mesh.GetVertex(localToWorld, triangle.v[2]);
	const double edgeDistance = 2. * area * std::min({b0 / (p1 - p2).Length(),
		b1 / (p2 - p0).Length(), b2 / (p0 - p1).Length()});
	connection.outcome = SolveMNEE15rbTriangleConnection(device, scene, pathVolume,
		receiver, shadowRay, endpoint, normal, material.GetEmittedCosThetaMax(), edgeDistance,
		prefixExclusion, nativeRRInactive,
		pdfA * lightPickPdf * mnee15rb::ACTIVE_SELECTION_PROBABILITY, connection);
	// 15rc BEGIN dispersion probe selection
	// Use the full bounded primary pool to find slab seeds. A run can
	// encounter several adjacent side-face seeds before the first slab seed.
	if (probeDispersion && pool == 0u && connection.solver.vertexCount == 2u &&
			connection.seedInterfaces[0].meshIndex == connection.seedInterfaces[1].meshIndex &&
			(connection.seedInterfaces[0].normal + connection.seedInterfaces[1].normal).LengthSquared() <= 1e-10f)
		ProbeMNEE15rbTriangleDispersion(device, scene, pathVolume, receiver, shadowRay,
			endpoint, normal, edgeDistance, connection.dispersion);
	// 15rc END dispersion probe selection

	// Only the owner of each pool's first slot writes its example.
	if (slot == 0) {
		auto &sample = audit.firstSamples[pool];
		sample.meshIndex = light.meshIndex;
		sample.triangleIndex = light.triangleIndex;
		sample.endpoint = endpoint;
		sample.normal = normal;
		sample.pdfW = directPdfW;
		sample.lightPickPdf = lightPickPdf;
		sample.pdfA = pdfA;
		sample.expectedPdfA = expectedPdfA;
		sample.valid = true;
	}
}

static void RecordMNEE15rbOutlierAudit(MNEE15rbEstimatorAudit &entry,
		const mnee15rb::ActiveResult &result, const MNEE15rbSphereReference &sphere) {
	// Check the recorded float estimator in double precision. The selection
	// compensation is 1 in reference mode and belongs in this identity.
	const double expectedNumerator = static_cast<double>(result.geometryFactor) *
		mnee15rb::ACTIVE_SELECTION_COMPENSATION;
	const double restoredNumerator = static_cast<double>(result.estimatorFactor) *
		result.lightPdfA;
	const double error = std::abs(restoredNumerator / expectedNumerator - 1.);
	entry.estimatorChecked.fetch_add(1ull, std::memory_order_relaxed);
	if (!std::isfinite(error) || error > MNEE15RB_ESTIMATOR_REL_TOLERANCE)
		entry.estimatorMismatches.fetch_add(1ull, std::memory_order_relaxed);
	if (std::isfinite(error))
		AtomicMaxMNEE15rb(entry.estimatorMaxRelativeError, error);

	const float y = result.incomingRadianceY;
	if (!std::isfinite(y) || y < entry.outlierCutoffY.load(std::memory_order_relaxed))
		return;
	std::lock_guard<std::mutex> lock(entry.outlierMutex);
	auto &outliers = entry.outliers;
	if (y <= outliers.back().radianceY)
		return;
	auto pos = outliers.size() - 1;
	while (pos > 0 && y > outliers[pos - 1].radianceY) {
		outliers[pos] = outliers[pos - 1];
		--pos;
	}
	outliers[pos] = {y, result.geometryFactor, result.lightPdfA,
		result.estimatorFactor, result.dx1DxLight, result.dhDx,
		result.receiverEvalY, result.glassTransmissionY, result.lightRadianceY, error,
		result.directPdfW, result.directPdfA, result.lightPickPdf, result.lightCos,
		result.lightDistance, sphere};
	if (outliers.back().radianceY >= MNEE15RB_OUTLIER_MIN_Y)
		entry.outlierCutoffY.store(outliers.back().radianceY, std::memory_order_relaxed);
}

static void RecordMNEE15rbEstimatorAudit(const mnee15rb::ActiveResult &result,
		const MNEE15rbSphereReference &sphere) {
	if (result.vertexCount < 1u || result.vertexCount > mnee15rb::MAX_VERTICES)
		return;
	auto &entry = mnee15rbEstimatorAudit[result.vertexCount - 1u];
	entry.contributed.fetch_add(1ull, std::memory_order_relaxed);
	RecordMNEE15rbOutlierAudit(entry, result, sphere);
	if (std::isfinite(result.receiverPdfW) && result.receiverPdfW > 0.f)
		entry.receiverCompetitorPositive.fetch_add(1ull, std::memory_order_relaxed);
	const float values[MNEE15RB_EST_QUANTITY_COUNT] = {
		result.directPdfW, result.directPdfA, result.lightPickPdf,
		result.lightPdfA, result.receiverPdfW, result.geometryFactor,
		result.estimatorFactor, result.mneeEquivalentPdfW,
		result.mneeOverReceiverPdfRatio, result.provisionalPowerMISWeight,
		result.receiverEvalY, result.glassTransmissionY,
		result.lightRadianceY, result.incomingRadianceY
	};
	for (unsigned q = 0u; q < MNEE15RB_EST_QUANTITY_COUNT; ++q) {
		if (std::isfinite(values[q]) && values[q] >= 0.f)
			entry.values[q][mnee15rb::ClassifyValue(values[q])].fetch_add(
				1ull, std::memory_order_relaxed);
		else
			entry.nonFinite[q].fetch_add(1ull, std::memory_order_relaxed);
	}
	if (std::isfinite(result.incomingRadianceY) && result.incomingRadianceY >= 0.f &&
			std::isfinite(result.mneeOverReceiverPdfRatio) &&
			result.mneeOverReceiverPdfRatio >= 0.f &&
			std::isfinite(result.provisionalPowerMISWeight) &&
			result.provisionalPowerMISWeight >= 0.f &&
			std::isfinite(result.glassTransmissionY) &&
			result.glassTransmissionY >= 0.f) {
		const unsigned radianceClass =
			ClassifyMNEE15rbRadiance(result.incomingRadianceY);
		const unsigned ratioClass =
			ClassifyMNEE15rbRatio(result.mneeOverReceiverPdfRatio);
		entry.radianceRatioCorrelation[
			radianceClass * MNEE15RB_RATIO_CLASS_COUNT + ratioClass].fetch_add(
				1ull, std::memory_order_relaxed);
		entry.fineMISWeights[ClassifyMNEE15rbMISWeight(
			result.provisionalPowerMISWeight)].fetch_add(1ull, std::memory_order_relaxed);
		entry.fineGlassTransmission[ClassifyMNEE15rbGlass(
			result.glassTransmissionY)].fetch_add(1ull, std::memory_order_relaxed);
		AtomicAddMNEE15rb(entry.radianceEnergySum[radianceClass],
			static_cast<double>(result.incomingRadianceY));
		AtomicMaxMNEE15rb(entry.radianceMaximum[radianceClass],
			result.incomingRadianceY);
	}
}

}

// 15th BEGIN build the planar candidates before the render threads run.
void PathTracer::PrepareSMSGlassSide15th(SceneConstRef scene) {
    smsGlassSideBoxes15th.clear();
    const auto &lights = scene.GetLightSources();
    const bool prepareBoxes = mlHeroSMSCombined15rq && !mlHeroMNEEEye15rb && !hybridBackForwardEnable &&
        !scene.HasDefaultWorldVolume() &&
        (lights.GetLightTypeCount(slg::TYPE_TRIANGLE) || lights.GetLightTypeCount(TYPE_SPHERE) ||
            lights.GetLightTypeCount(TYPE_MAPSPHERE));
    auto *paneComponents = cpuPathGuidingFloorAudit ? &cpuPathGuidingFloorAudit->paneComponents : nullptr;
    if (paneComponents)
        paneComponents->assign(scene.GetObjects().GetSize(), {});
    if (prepareBoxes || paneComponents)
        CollectSMSGlassSideBoxes15th(scene, prepareBoxes ? &smsGlassSideBoxes15th : nullptr, paneComponents);
    // 15to: only scenes with a certified stack use the specialized sphere proposal.
    smsParallelStack15to = mlHeroSMSParallelTT15to ?
        PrepareSMSParallelStack15to(scene, smsGlassSideBoxes15th) : sms15to::Stack{};
}
// 15th END

static const SphereLight *PathMISSphere(LightSourceConstRef light) {
    if (light.GetType() != TYPE_SPHERE && light.GetType() != TYPE_MAPSPHERE)
        return nullptr;
    const auto &sphere = static_cast<const SphereLight &>(light);
    return sphere.HasPathMIS() ? &sphere : nullptr;
}

static bool SupportsSphereMIS(const BSDF &bsdf, const bool heroEnabled, const bool manifoldActive) {
    // SMS has additional glossy proposals. Both manifold techniques also own
    // indirect chains that end in glass. Keep their support disjoint for now.
    if (manifoldActive)
        return heroEnabled && bsdf.GetMaterialType() == MATTE;
    // The legacy RGB Schlick sampler can report D(h) for a different generated
    // half-vector density. Use the existing HERO corrections where validated.
    switch (bsdf.GetMaterialType()) {
        case MATTE:
        case MATTETRANSLUCENT:
            return true;
        case GLOSSY2:
        case METAL2:
        case ROUGHGLASS:
            return heroEnabled;
        default:
            return false;
    }
}

void PathTracer::PrepareAnalyticSphereLights(SceneConstRef scene) {
    if (cpuDirectionBackend)
        cpuDirectionBackend->SetBounds(scene.GetDataSet().GetBBox());
    if (cpuGlossyDirectionBackend)
        cpuGlossyDirectionBackend->SetBounds(scene.GetDataSet().GetBBox());
    analyticSphereLights.clear();
    const auto &lights = scene.GetLightSources();
    if (lights.GetLightTypeCount(TYPE_SPHERE) + lights.GetLightTypeCount(TYPE_MAPSPHERE) == 0u)
        return;
    for (size_t i = 0; i < lights.GetSize(); ++i) {
        if (const auto *sphere = PathMISSphere(lights.GetLightSource(i)))
            analyticSphereLights.push_back(sphere);
    }
    if (analyticSphereLights.empty())
        return;

    const char *inactiveReason = nullptr;
    const bool manifoldActive = mlHeroMNEEEye15rb || mlHeroSMSCombined15rq || mlHeroSMSReflection15td;
    if (hybridBackForwardEnable || photonGICache || (cpuPathGuiding && !cpuDirectionBackend) || mlHeroSMSFilm15rn ||
            (manifoldActive && !mlHeroEnabled))
        inactiveReason = "integrator options";
    else if (lights.GetIlluminateLightStrategy().GetType() == TYPE_DLS_CACHE)
        inactiveReason = "direct light cache";
    else if (scene.HasDefaultWorldVolume())
        inactiveReason = "world volume";
    else {
        for (u_int i = 0; i < scene.GetMaterials().GetSize(); ++i) {
            const auto &material = scene.GetMaterials().GetMaterial(i);
            const auto type = material.GetType();
            if (type == CLEAR_VOL || type == HOMOGENEOUS_VOL || type == HETEROGENEOUS_VOL ||
                    material.GetInteriorVolume() || material.GetExteriorVolume() ||
                    !material.GetPassThroughShadowTransparency().Black() || material.IsShadowCatcher() || material.IsHoldout()) {
                inactiveReason = "surface volumes, shadow transparency, shadow catcher or holdout";
                break;
            }
            if (material.GetFrontTransparencyTexture() != material.GetBackTransparencyTexture()) {
                inactiveReason = "asymmetric surface transparency";
                break;
            }
        }
    }

    if (inactiveReason) {
        SLG_LOG("CPU PATH sphere MIS disabled (" << inactiveReason << ")");
        analyticSphereLights.clear();
    } else {
        SLG_LOG("CPU PATH sphere MIS active, lights=" << analyticSphereLights.size() <<
            (manifoldActive ? " support=direct Matte and camera specular chains" :
                (mlHeroEnabled ? " supported continuous BSDFs=Matte, MatteTranslucent, Glossy2, Metal2, RoughGlass" :
                    " supported continuous BSDFs=Matte, MatteTranslucent")));
        for (const auto *sphere : analyticSphereLights)
            SLG_LOG("CPU PATH sphere MIS light=" << sphere->GetName());
        if (cpuDirectionBackend && cpuDirectionBackend->mode == cpupathguiding::OnlineDirectionBackend::OpenPGL &&
                mlHeroGlassFresnelImportanceActive && !manifoldActive &&
                analyticSphereLights.size() == 1u && lights.GetSize() == 1u &&
                analyticSphereLights.front()->GetType() == TYPE_SPHERE) {
            const auto &objects = scene.GetObjects();
            for (u_int i = 0; i < objects.GetSize(); ++i) {
                if (objects.GetSceneObject(i).GetMaterial().GetType() == GLASS) {
                    cpuDirectionBackend->EnableLocalMNEE();
                    break;
                }
            }
        }
        if (cpuDirectionBackend && cpuDirectionBackend->mode == cpupathguiding::OnlineDirectionBackend::OpenPGL)
            SLG_LOG("CPU_PATH_GUIDING_LOCAL_MNEE enabled=" << cpuDirectionBackend->HasLocalMNEE() <<
                (cpuDirectionBackend->HasLocalMNEE() ?
                    " training=mixed_bsdf_guide_and_mnee receiver=primary_matte bsdfFraction=.75 guideFraction=.25" : ""));
    }
}

bool PathTracer::CpuGlossy2GuideActive() const {
	return cpuPathGuiding && cpuPathGuidingGlossy2 && cpuPathGuidingGlossy2Probability > 0.f &&
		(!cpuPathGuidingFloorAudit || !cpuPathGuidingFloorAudit->floorOnly);
}

void PathTracer::ResetCpuPathGuiding() {
	const bool independentPathSampling = !hybridBackForwardEnable && !photonGICache &&
		!mlHeroMNEEEye15rb && !mlHeroSMSCombined15rq && !mlHeroSMSFilm15rn && !mlHeroSMSReflection15td;
	cpuPathGuiding = cpuPathGuidingRequested && independentPathSampling ? std::make_unique<cpupathguiding::Field>(
		cpuPathGuidingFloorAudit && cpuPathGuidingFloorAudit->floorOnly,
		std::min(cpuPathGuidingGlossy2Probability, cpupathguiding::maxGlossyGuideFraction)) : nullptr;
    cpuDirectionBackend.reset();
    cpuGlossyDirectionBackend.reset();
    const bool diagnosticFloor = cpuPathGuidingFloorAudit && cpuPathGuidingFloorAudit->floorOnly;
    using Online = cpupathguiding::OnlineDirectionBackend;
    if (cpuPathGuiding && !diagnosticFloor && mlHeroEnabled) {
        if (cpuPathGuidingMethod == "HERO_SPATIAL")
            cpuDirectionBackend = std::make_unique<Online>(Online::Spatial);
#ifdef HERO_TEST_OPENPGL
        if (cpuPathGuidingMethod == "OPENPGL") {
            cpuDirectionBackend = std::make_unique<Online>(Online::OpenPGL);
            if (CpuGlossy2GuideActive())
                cpuGlossyDirectionBackend = std::make_unique<Online>(Online::OpenPGL,
                    std::min(cpuPathGuidingGlossy2Probability, cpupathguiding::maxGlossyGuideFraction));
        }
#endif
    }
	const bool capture = cpuPathGuidingFloorAudit && !cpuPathGuidingFloorAudit->capturePath.empty();
	const bool diagnosticFresnel = cpuPathGuidingFloorAudit &&
		!cpuPathGuidingFloorAudit->contributionsPath.empty() && PathGlassFresnelTestRequested();
	mlHeroGlassFresnelImportanceActive = mlHeroEnabled && mlHeroRRCPUPath15fz &&
		independentPathSampling && !capture && (mlHeroGlassFresnelImportanceRequested || diagnosticFresnel);
	SLG_LOG("CPU_PATH_IDEAL_GLASS_FRESNEL requested=" << mlHeroGlassFresnelImportanceRequested <<
		" diagnosticOverride=" << diagnosticFresnel << " active=" << mlHeroGlassFresnelImportanceActive <<
		" status=" << (mlHeroGlassFresnelImportanceActive ? "active" :
			!(mlHeroGlassFresnelImportanceRequested || diagnosticFresnel) ? "off" :
			!mlHeroRRCPUPath15fz || !mlHeroEnabled ? "requires_hero_cpu_path" :
			!independentPathSampling ? "incompatible_integrator_options" : "sms_pretraining"));
	if (cpuPathGuidingFloorAudit) {
		auto &audit = *cpuPathGuidingFloorAudit;
		if (!audit.capturePath.empty())
			audit.OpenCapture();
		audit.SetupReplay();
		if (!audit.contributionsPath.empty()) {
			audit.OpenContributions();
			audit.transformedContributions.store(0, std::memory_order_relaxed);
		}
		if (!audit.frozenPath.empty()) {
			if (!cpuPathGuiding)
				throw std::runtime_error("Frozen SMS floor guide requires supported CPU path guiding");
			audit.preloaded = cpuPathGuiding->LoadFrozen(audit);
		}
		for (auto &shard : audit.counters) {
			shard.floor = shard.partial = shard.full = shard.valid = shard.trainable =
				shard.fullGuided = shard.guideReady = shard.competingMIS = 0;
			shard.pass1 = shard.pass8 = shard.pass16 = shard.pass24 = 0;
			shard.smsStarts = shard.smsFullSolved = shard.smsAccepted = 0;
		}
	}
	const auto *audit = cpuPathGuidingFloorAudit.get();
	const bool floorOnly = audit && audit->floorOnly;
	const bool glossyActive = CpuGlossy2GuideActive();
	const float matteProbability = cpuDirectionBackend ?
        (cpuDirectionBackend->mode == Online::OpenPGL ? cpuDirectionBackend->guideFraction : 0.f) : cpuPathGuiding ?
		(floorOnly ? cpupathguiding::floorGuideFraction : cpupathguiding::defaultGuideFraction) : 0.f;
	const float glossyProbability = glossyActive ?
		std::min(cpuPathGuidingGlossy2Probability, cpupathguiding::maxGlossyGuideFraction) : 0.f;
	SLG_LOG("CPU_PATH_GUIDING_CONFIG enabled=" << bool(cpuPathGuiding) <<
		" requested=" << cpuPathGuidingConfigured <<
		" status=" << (cpuPathGuiding ? "active" : !cpuPathGuidingConfigured ? "off" :
			!cpuPathGuidingRequested ? "unsupported_sampler_or_engine" : "incompatible_integrator_options") <<
		" floorOnly=" << (cpuPathGuiding && floorOnly) <<
		" glossy2=" << glossyActive <<
		" glossyRequestedGuide=" << cpuPathGuidingGlossy2Probability <<
		" glossyBSDF=" << (1.f - glossyProbability) << " glossyGuide=" << glossyProbability <<
		" matteBSDF=" << (1.f - matteProbability) << " matteGuide=" << matteProbability <<
		" fallbackBSDF=1 fallbackGuide=0");
    SLG_LOG("CPU_PATH_GUIDING_BACKEND requested=" << cpuPathGuidingMethod <<
        " backend=" << (!cpuPathGuiding ? "off" : !cpuDirectionBackend ? "fixed" :
            cpuDirectionBackend->mode == Online::OpenPGL ? "openpgl" : "spatial") <<
        " glossy2_backend=" << (!glossyActive ? "off" : cpuGlossyDirectionBackend ? "openpgl" : "fixed") <<
        " openpglSamplesPerUpdate=" <<
        (cpuDirectionBackend && cpuDirectionBackend->mode == Online::OpenPGL ? 4096u : 0u));
	SLG_LOG("CPU_PATH_GUIDING_TRAINING mode=" <<
		(audit && !audit->capturePath.empty() ? "sms_capture" : !cpuPathGuiding ? "off" :
			audit && !audit->frozenPath.empty() ? "frozen" : cpuDirectionBackend ? "online_native_bsdf" : "online_bsdf_and_guide") <<
		" minObservationsPerCell=" << (!cpuPathGuiding ? 0u : floorOnly ?
			cpupathguiding::floorMinimumHits : cpupathguiding::generalMinimumHits) <<
		" observationsPerCell=" << cpupathguiding::directionsPerCell <<
		" preloaded=" << (audit ? audit->preloaded : 0ull));
	if (audit)
		SLG_LOG("CPU_PATH_GUIDING_TARGET floor=" << audit->floorName << " emitter=" << audit->lightName <<
			" bounds=" << audit->minX << "," << audit->maxX << "," << audit->minY << "," << audit->maxY <<
			" panes=" << audit->panes << " floorCellsPerAxis=" << cpupathguiding::floorCellsPerAxis <<
			" capture=" << !audit->capturePath.empty() << " frozen=" << !audit->frozenPath.empty() <<
			" contributionLog=" << !audit->contributionsPath.empty() <<
			" tracePixel=" << audit->traceX << "," << audit->traceY <<
			" replayThreshold=" << audit->replayThreshold << " replay=" << bool(audit->replayInput));
}

void PathTracer::LogCpuPathGuiding() const {
    const auto logBackend = [](const char *material, const auto &backend) {
        if (backend)
            SLG_LOG("CPU_PATH_GUIDING_ONLINE material=" << material << " hits=" << backend->hits.load() <<
                " misses=" << backend->misses.load() << " updates=" << backend->updates.load() <<
                " fitNs=" << backend->fitNs.load() << " mneeAttempts=" << backend->mneeAttempts.load() <<
                " mneeAccepted=" << backend->mneeAccepted.load() << " localConePlans=" << backend->mneeConePlans.load());
    };
    logBackend("Matte", cpuDirectionBackend);
    logBackend("Glossy2", cpuGlossyDirectionBackend);
	if (cpuPathGuiding) {
		using Counters = cpupathguiding::Field::Counters;
		SLG_LOG("CPU_PATH_GUIDING eligible=" << cpuPathGuiding->Total(&Counters::eligible) <<
			" guided=" << cpuPathGuiding->Total(&Counters::guided) << " trained=" <<
			cpuPathGuiding->Total(&Counters::trained) << " cacheRefreshes=" <<
			cpuPathGuiding->Total(&Counters::refreshes) <<
			" nativeFallbacks=" << cpuPathGuiding->Total(&Counters::nativeFallbacks));
		if (cpuPathGuidingGlossy2 && (!cpuPathGuidingFloorAudit || !cpuPathGuidingFloorAudit->floorOnly))
			SLG_LOG("CPU_PATH_GUIDING_GLOSSY2 eligible=" << cpuPathGuiding->Total(&Counters::glossyEligible) <<
				" guided=" << cpuPathGuiding->Total(&Counters::glossyGuided) <<
				" guidedValid=" << cpuPathGuiding->Total(&Counters::glossyGuidedValid) <<
				" nativeFallbacks=" << cpuPathGuiding->Total(&Counters::glossyNativeFallbacks) <<
				" trained=" << cpuPathGuiding->Total(&Counters::glossyTrained) <<
				" nativeChecks=" << cpuPathGuiding->Total(&Counters::glossyNativeChecks) <<
				" nativeMismatches=" << cpuPathGuiding->Total(&Counters::glossyNativeMismatches));
	} else if (cpuPathGuidingRequested) {
		SLG_LOG("CPU_PATH_GUIDING inactive in the current integrator configuration");
	}
	if (cpuPathGuidingFloorAudit) {
		const auto &audit = *cpuPathGuidingFloorAudit;
		SLG_LOG("CPU_PATH_IDEAL_GLASS_FRESNEL_TEST enabled=" << mlHeroGlassFresnelImportanceActive);
		using Counters = cpupathguiding::FloorAudit::Counters;
		SLG_LOG("CPU_PATH_GUIDING_FLOOR floorOnly=" << audit.floorOnly << " panes=" << audit.panes <<
			" floor=" << audit.Total(&Counters::floor) << " partial=" << audit.Total(&Counters::partial) <<
			" full=" << audit.Total(&Counters::full) << " valid=" << audit.Total(&Counters::valid) <<
			" trainable=" << audit.Total(&Counters::trainable) << " fullGuided=" <<
			audit.Total(&Counters::fullGuided) << " guideReady=" << audit.Total(&Counters::guideReady) <<
			" competingMIS=" << audit.Total(&Counters::competingMIS) <<
			" pass1=" << audit.Total(&Counters::pass1) << " pass8=" << audit.Total(&Counters::pass8) <<
			" pass16=" << audit.Total(&Counters::pass16) << " pass24=" << audit.Total(&Counters::pass24));
		if (!audit.capturePath.empty())
			audit.CloseCapture();
		if (!audit.contributionsPath.empty()) {
			audit.CloseContributions();
			SLG_LOG("CPU_PATH_GUIDING_STACK_CONTRIBUTIONS transformed=" <<
				audit.transformedContributions.load(std::memory_order_relaxed));
		}
		if (!audit.capturePath.empty() || !audit.frozenPath.empty())
			SLG_LOG("CPU_PATH_GUIDING_SMS_PRETRAIN starts=" << audit.Total(&Counters::smsStarts) <<
				" fullSolved=" << audit.Total(&Counters::smsFullSolved) << " accepted=" <<
				audit.Total(&Counters::smsAccepted) << " preloaded=" << audit.preloaded);
	}
}

void PathTracer::ResetMNEEDiagnostic15rb(FilmConstRef film, SceneConstRef scene) const {
	if (!mlHeroMNEEDiagnostic15rb)
		return;
	sms15si::Reset(mlHeroSMSCombined15rq ? scene.GetObjects().GetSize() : 0u);
	for (auto *counter : {&smsLongRetryPaths, &smsLongRetryBoosted, &smsLongRetryTrialCount, &smsLongRetryAbove8192})
		counter->store(0, std::memory_order_relaxed);
	smsLongRetryMaxInterfaces.store(0, std::memory_order_relaxed);
	mnee15rb::Reset();
	ResetMNEE15rbEstimatorAudit();
	sms15te::Reset();
	smsMetalSeeds15ta.store(0u, std::memory_order_relaxed);
	smsMetalSolved15ta.store(0u, std::memory_order_relaxed);
	smsMetalAdded15ta.store(0u, std::memory_order_relaxed);
	smsMetalNative15ta.store(0u, std::memory_order_relaxed);
	smsMetalSphereSeeds15tc.store(0u, std::memory_order_relaxed);
	smsMetalSphereSolved15tc.store(0u, std::memory_order_relaxed);
	smsMetalSphereAdded15tc.store(0u, std::memory_order_relaxed);
	smsMetalSphereNative15tc.store(0u, std::memory_order_relaxed);
    for (unsigned side = 0u; side < 2u; ++side) {
        smsGlassSide15th.added[side].store(0u, std::memory_order_relaxed);
        smsGlassSideSphereAdded15ti[side].store(0u, std::memory_order_relaxed);
        smsGlassStackAdded15tj[side].store(0u, std::memory_order_relaxed);
        smsGlassSide15th.nativeTaken[side].store(0u, std::memory_order_relaxed);
    }
    smsGlassStackLongest15tj.store(0u, std::memory_order_relaxed);
    smsStartAttempts15tj.store(0u, std::memory_order_relaxed);
    smsExactTTAdded15to.store(0u, std::memory_order_relaxed);
	smsGlassReflectPoint15td.store(0u, std::memory_order_relaxed);
	smsGlassReflectSphere15td.store(0u, std::memory_order_relaxed);
	// 15sz BEGIN reset Sun counters for either mode
	sunCausticsAdded15sz.store(0u, std::memory_order_relaxed);
	sunNativeWeighted15sz.store(0u, std::memory_order_relaxed);
	sunLongestCamera15sz.store(0u, std::memory_order_relaxed);
	sunLongestLight15sz.store(0u, std::memory_order_relaxed);
	// 15sz END reset Sun counters for either mode
	mnee15rbTriangleEndpoints.Reset();
	// 15sg BEGIN reset sphere diagnostics
	for (auto &region : sms15sg::regions)
		region.Reset();
	// 15sg END reset sphere diagnostics
	smsSphereReplayCount.store(0, std::memory_order_relaxed);
	smsCarportStages.Reset();
	const char *carportPdfSetting = std::getenv("MLHERO_SMS_PDF_CHECK");
	smsCheckCarportPdf = carportPdfSetting && std::string_view(carportPdfSetting) == "1";
	const char *referenceFaceSolver = std::getenv("MLHERO_SMS_REFERENCE_FACE_SOLVER");
	smsReferenceFaceSolver = referenceFaceSolver && std::string_view(referenceFaceSolver) == "1";
	for (auto &slots : smsPdfSlots)
		slots.store(0, std::memory_order_relaxed);
	smsPdfResults = {};
	smsCheckRarePdf = carportPdfSetting && std::string_view(carportPdfSetting) == "rare";
	smsRareProbes.store(0, std::memory_order_relaxed);
	for (auto &claim : smsRareClaims)
		claim.store(false, std::memory_order_relaxed);
	smsRareResults = {};
	const char *profileReplay = std::getenv("MLHERO_SMS_PROFILE_REPLAY");
	smsProfileReflectedReplay = profileReplay && std::string_view(profileReplay) == "reflection";
	smsProfileSeedReplay = smsProfileReflectedReplay || (profileReplay && std::string_view(profileReplay) == "1");
	for (auto &counter : sms15so::counters)
		counter.Reset();
	// 15ri BEGIN exact-length SMS probe reset
	sms15ri::probe.Reset(film.GetWidth(), film.GetHeight());
	// 15ro BEGIN reset SMS/PATH balance audit
	smsIsolatedContributions15tf.store(0u, std::memory_order_relaxed);
	// 15rp BEGIN reset native SMS replay
	sms15rpNativeAudit.Reset();
	for (auto *counter : {&sms15sfLongestCamera, &sms15sfLongestLight, &mnee15sfLongestLight})
		counter->store(0u, std::memory_order_relaxed);
	for (auto *counter : {&sms15sfLongAdded, &sms15sfLongNative, &mnee15sfLongAdded, &sms15sfHdrLongAdded, &sms15sfHdrLongNative})
		counter->store(0u, std::memory_order_relaxed);
	if (mlHeroSMSCombined15rq) {
		sms15rq::counters.Reset();
		// 15rz BEGIN reset paired spectral diagnostics
		sms15rzPairCount.store(0u, std::memory_order_relaxed);
		sms15rzPairs = {};
		// 15rz END reset paired spectral diagnostics
		// 15sa BEGIN reset HDRI diagnostics
		for (auto &entry : sms15sbEnvironmentCounters) {
			entry.added.store(0u, std::memory_order_relaxed);
			entry.nativeWeighted.store(0u, std::memory_order_relaxed);
		}
		// 15sa END reset HDRI diagnostics
		// 15sc BEGIN reset HDRI camera-path diagnostics
		for (auto &row : sms15scCameraCounters) {
			for (auto &entry : row) {
				entry.added.store(0u, std::memory_order_relaxed);
				entry.nativeWeighted.store(0u, std::memory_order_relaxed);
			}
		}
		// 15sc END reset HDRI camera-path diagnostics
		// 15sd BEGIN reset dispersive HDRI diagnostics
		for (auto &entry : sms15sdSpectralCounters) {
			entry.added.store(0u, std::memory_order_relaxed);
			entry.nativeWeighted.store(0u, std::memory_order_relaxed);
		}
		sms15sdRemaining.store(SMS15sdPairBudget, std::memory_order_relaxed);
		sms15sdCompared.store(0u, std::memory_order_relaxed);
		sms15sdTransportError.store(0., std::memory_order_relaxed);
		sms15sdEventMassError.store(0., std::memory_order_relaxed);
		// 15sd END reset dispersive HDRI diagnostics
		// 15se BEGIN reset Glossy2 diagnostics
		for (auto &entry : sms15seGlossy2Counters) {
			entry.added.store(0u, std::memory_order_relaxed);
			entry.nativeWeighted.store(0u, std::memory_order_relaxed);
		}
		sms15seReceiverPdfError.store(0., std::memory_order_relaxed);
		// 15se END reset Glossy2 diagnostics
		// 15rv BEGIN reset analytic light diagnostics
		for (auto &added : sms15rq::analyticAdded)
			added.store(0u, std::memory_order_relaxed);
		// 15rv END reset analytic light diagnostics
		for (auto &added : sms15rq::pointAddedByLength)
			added.store(0u, std::memory_order_relaxed);
		// 15rx BEGIN reset sphere chain diagnostics
		for (auto &added : sms15rq::sphereAddedByLength)
			added.store(0u, std::memory_order_relaxed);
		// 15rx END reset sphere chain diagnostics
		// 15ry BEGIN reset area and mesh chain diagnostics
		for (auto &entry : sms15rq::meshByLength)
			entry.Reset();
		// 15ry END reset area and mesh chain diagnostics
		for (auto &spectral : sms15rq::spectralCounters)
			spectral.Reset();
		for (auto &camera : sms15rq::cameraCounters)
			camera.Reset();
	}
	// 15rp END reset native SMS replay
	// 15ro END reset SMS/PATH balance audit
	// 15ri END exact-length SMS probe reset
	for (auto &meshFilm : mnee15rbMeshFilmCounters) {
		meshFilm.selected.store(0, std::memory_order_relaxed);
		meshFilm.added.store(0, std::memory_order_relaxed);
		meshFilm.nativeEligible.store(0, std::memory_order_relaxed);
		meshFilm.nativeWeighted.store(0, std::memory_order_relaxed);
		meshFilm.chromaticAdded.store(0, std::memory_order_relaxed);
	}
	auto &pdfAudit = mnee15rbThroughGlassPdfAudit;
	pdfAudit.compared.store(0, std::memory_order_relaxed);
	pdfAudit.invalid.store(0, std::memory_order_relaxed);
	pdfAudit.nonUnitRR.store(0, std::memory_order_relaxed);
	pdfAudit.maxNativeRelativeError.store(0., std::memory_order_relaxed);
	pdfAudit.maxMeshRelativeError.store(0., std::memory_order_relaxed);
	pdfAudit.maxNativeWeightError.store(0., std::memory_order_relaxed);
	// 15rd BEGIN dispersive Mesh MIS reset
	mnee15rdDispersiveAdded.store(0, std::memory_order_relaxed);
	mnee15rdDispersiveEligible.store(0, std::memory_order_relaxed);
	mnee15rdDispersiveWeighted.store(0, std::memory_order_relaxed);
	auto &dispersiveAudit = mnee15rdDispersivePdfAudit;
	dispersiveAudit.compared.store(0, std::memory_order_relaxed);
	dispersiveAudit.invalid.store(0, std::memory_order_relaxed);
	dispersiveAudit.nonUnitRR.store(0, std::memory_order_relaxed);
	dispersiveAudit.maxNativeRelativeError.store(0., std::memory_order_relaxed);
	dispersiveAudit.maxMeshRelativeError.store(0., std::memory_order_relaxed);
	dispersiveAudit.maxNativeWeightError.store(0., std::memory_order_relaxed);
	// 15rd END dispersive Mesh MIS reset
	auto &matteAudit = mnee15rbThroughGlassMatteAudit;
	matteAudit.comparedPaths.store(0, std::memory_order_relaxed);
	matteAudit.comparedLanes.store(0, std::memory_order_relaxed);
	matteAudit.skippedPaths.store(0, std::memory_order_relaxed);
	matteAudit.maxAbsoluteError.store(0., std::memory_order_relaxed);
	matteAudit.maxRelativeError.store(0., std::memory_order_relaxed);
	// 15rg BEGIN dispersive Matte audit reset
	for (auto &audit : mnee15rgDispersiveMatteAudits) {
		audit.added.store(0, std::memory_order_relaxed);
		audit.replay.comparedPaths.store(0, std::memory_order_relaxed);
		audit.replay.comparedLanes.store(0, std::memory_order_relaxed);
		audit.replay.skippedPaths.store(0, std::memory_order_relaxed);
		audit.replay.maxAbsoluteError.store(0., std::memory_order_relaxed);
		audit.replay.maxRelativeError.store(0., std::memory_order_relaxed);
	}
	// 15rg END dispersive Matte audit reset
	auto &cameraAudit = mnee15rbCameraTransmissionAudit;
	cameraAudit.remaining.store(MNEE15rbCameraTransmissionAudit::pathBudget, std::memory_order_relaxed);
	cameraAudit.comparedPaths.store(0, std::memory_order_relaxed);
	cameraAudit.comparedLanes.store(0, std::memory_order_relaxed);
	cameraAudit.skippedPaths.store(0, std::memory_order_relaxed);
	cameraAudit.maxRelativeError.store(0., std::memory_order_relaxed);
	// 15rf BEGIN dispersive camera reset
	auto &cameraDispersion = mnee15rfCameraTransmissionAudit;
	cameraDispersion.remaining.store(MNEE15rbCameraTransmissionAudit::pathBudget, std::memory_order_relaxed);
	cameraDispersion.comparedPaths.store(0, std::memory_order_relaxed);
	cameraDispersion.comparedLanes.store(0, std::memory_order_relaxed);
	cameraDispersion.skippedPaths.store(0, std::memory_order_relaxed);
	cameraDispersion.maxRelativeError.store(0., std::memory_order_relaxed);
	auto &cameraPdf = mnee15rfCameraPdfAudit;
	cameraPdf.compared.store(0, std::memory_order_relaxed);
	cameraPdf.invalid.store(0, std::memory_order_relaxed);
	cameraPdf.nonUnitRR.store(0, std::memory_order_relaxed);
	cameraPdf.maxNativeRelativeError.store(0., std::memory_order_relaxed);
	cameraPdf.maxMeshRelativeError.store(0., std::memory_order_relaxed);
	cameraPdf.maxNativeWeightError.store(0., std::memory_order_relaxed);
	mnee15rfCameraAdded.store(0, std::memory_order_relaxed);
	mnee15rfCameraCieAfterSnapshot.store(0, std::memory_order_relaxed);
	// 15rf END dispersive camera reset
	mnee15rbSlabTransmissionCompared.store(0, std::memory_order_relaxed);
	mnee15rbSlabTransmissionSkipped.store(0, std::memory_order_relaxed);
	mnee15rbSlabTransmissionMaxRelativeError.store(0., std::memory_order_relaxed);
	mnee15rbNativeMeshFallbacks.count.store(0, std::memory_order_relaxed);
	// 15re BEGIN dispersive fallback reset
	mnee15reNativeMeshFallbacks.count.store(0, std::memory_order_relaxed);
	// 15re END dispersive fallback reset
	mnee15rbNativeMeshHits.hits.store(0, std::memory_order_relaxed);
	mnee15rbNativeMeshHits.maxContributionY.store(0.f, std::memory_order_relaxed);
	mnee15rbNativeMeshHits.samples.fill(MNEE15rbNativeMeshAudit::Sample());
	for (auto &band : mnee15rbSpectralBands)
		band.count.store(0u, std::memory_order_relaxed);
	for (auto &band : mnee15rbGlassColorBands)
		band.count.store(0u, std::memory_order_relaxed);
	for (auto &region : mnee15rbFilmRegions) {
		region.cameraSamples.store(0, std::memory_order_relaxed);
		region.solverAttempts.store(0, std::memory_order_relaxed);
		region.converged.store(0, std::memory_order_relaxed);
		region.noProgress.store(0, std::memory_order_relaxed);
		region.contributed.store(0, std::memory_order_relaxed);
		region.mneeY.store(0., std::memory_order_relaxed);
		for (auto &band : region.pairedBands) {
			band.samples.store(0, std::memory_order_relaxed);
			band.rgbY.store(0., std::memory_order_relaxed);
			band.spectralY.store(0., std::memory_order_relaxed);
		}
		for (auto &count : region.spectralOutcomes)
			count.store(0, std::memory_order_relaxed);
		region.indirectReflectionBeforeSnapshot.store(0, std::memory_order_relaxed);
		region.indirectReflectionAfterSnapshot.store(0, std::memory_order_relaxed);
		region.indirectDeepCollapsedReflect.store(0, std::memory_order_relaxed);
		region.indirectDeepCollapsedTransmit.store(0, std::memory_order_relaxed);
		region.indirectDeepPacketReflect.store(0, std::memory_order_relaxed);
		region.tintedGlassApplied.store(0, std::memory_order_relaxed);
		for (auto &pool : region.splitProbePools)
			pool.tickets.store(0u, std::memory_order_relaxed);
		for (auto &depth : region.indirectPrefixes) {
			for (auto &entry : depth) {
				for (auto *count : {&entry.samples, &entry.lastReflect, &entry.lastTransmit, &entry.lastSpecular,
						&entry.lastGlossy, &entry.lastDiffuse, &entry.nearlySpecularPrefix, &entry.transmittedPrefix,
						&entry.scalarLane0, &entry.matteWithNeutralGlass, &entry.bothSupported})
					count->store(0, std::memory_order_relaxed);
				entry.lane0Sum.store(0., std::memory_order_relaxed);
				entry.legacyYSum.store(0., std::memory_order_relaxed);
			}
		}
		region.noProgressAudit.tickets.store(0u, std::memory_order_relaxed);
	}
	for (auto &counts : mnee15rbCoverage) {
		for (auto &count : counts.ltSupport)
			count.store(0ull, std::memory_order_relaxed);
		counts.eyePrimary.store(0ull, std::memory_order_relaxed);
		counts.eyeNearlySpecularPrefix.store(0ull, std::memory_order_relaxed);
		counts.eyeOtherPrefix.store(0ull, std::memory_order_relaxed);
		counts.lightReceiverAttempts.store(0ull, std::memory_order_relaxed);
		counts.hybridEyeCandidates.store(0ull, std::memory_order_relaxed);
		counts.lightCameraConnections.store(0ull, std::memory_order_relaxed);
	}
	for (auto &replay : mnee15rb::ltReplayCounters) {
		replay.started.store(0u, std::memory_order_relaxed);
		for (auto &count : replay.outcomes)
			count.store(0u, std::memory_order_relaxed);
		std::lock_guard<std::mutex> lock(replay.pdfMutex);
		replay.pdfValid = replay.pdfZeroEmitPick = replay.pdfInvalid = 0;
		replay.pdfFactors = {};
		replay.interfaceMass = {};
		replay.jacobianStarted.store(0u, std::memory_order_relaxed);
		replay.jacobianOutcomes = {};
		replay.jacobianProbeFailures = {};
		replay.edgeRetryOutcomes = {};
		replay.edgeRetryFailures = {};
		replay.edgeRetryStepError = {};
		replay.slabReferenceTickets.store(0u, std::memory_order_relaxed);
		replay.threeSlabReferenceTickets.store(0u, std::memory_order_relaxed);
		for (auto &mode : replay.failureDetailTickets)
			for (auto &tickets : mode)
				tickets.store(0u, std::memory_order_relaxed);
		replay.jacobianAreaPerW = {};
		replay.jacobianStepError = {};
		replay.ltEndpointPdfAA = {};
		replay.ltEndpointPdfSamples = 0;
	}
	auto &sphereEndpoints = mnee15rbSphereEndpointCounters;
	sphereEndpoints.corrected.store(0ull, std::memory_order_relaxed);
	sphereEndpoints.rejected.store(0ull, std::memory_order_relaxed);
	sphereEndpoints.pdfRaised1000x.store(0ull, std::memory_order_relaxed);
	// With the diagnostics master enabled, MNEE can provide the run log
	// even when Current and Heavy diagnostics are both disabled.
	if (slg::mlhero15gb::ActivePath().empty() &&
			slg::mlhero15gb::Begin("PATH", mlHeroEnabled, ML_HERO_BUILD)) {
		FILE *f = fopen(slg::mlhero15gb::FilePath(), "w");
		if (f) {
			fprintf(f, "ML HERO %s | Test phase: 15rb r14 | Feature: MNEE robust sphere endpoint and light PDF\n",
				ML_HERO_BUILD);
			fclose(f);
		}
	}
}

void PathTracer::LogMNEEDiagnostic15rb(FilmConstRef film, SceneConstRef scene) const {
	if (!mlHeroMNEEDiagnostic15rb)
		return;
	std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
	FILE *f = fopen(slg::mlhero15gb::FilePath(), "a");
	if (!f)
		return;
	// 15ri BEGIN exact-length SMS probe log
	// 15sf BEGIN log configured and effective chain lengths
	fprintf(f, "phase15sf CHAIN_LIMITS smsConfigured=PATH_DEPTH smsAvailableAtPrimary=%u "
		"mneeConfigured=%u mneeAvailableAtPrimary=%u totalDepth=%u specularDepth=%u\n",
		SMS15sfAvailableInterfaces(SMS15tjUsePathDepth, maxPathDepth.depth, maxPathDepth.specularDepth),
		mlHeroMNEEMaxChain15sf, SMS15sfAvailableInterfaces(mlHeroMNEEMaxChain15sf, maxPathDepth.depth, maxPathDepth.specularDepth),
		maxPathDepth.depth, maxPathDepth.specularDepth);
	fprintf(f, "phase15sf CHAIN_COVERAGE smsLongestCamera=%u smsLongestLight=%u smsLongAdded=%llu "
		"smsLongNative=%llu mneeLongestLight=%u mneeLongAdded=%llu\n",
		sms15sfLongestCamera.load(), sms15sfLongestLight.load(), sms15sfLongAdded.load(),
		sms15sfLongNative.load(), mnee15sfLongestLight.load(), mnee15sfLongAdded.load());
	// 15sf END log configured and effective chain lengths
	// 15sg BEGIN log sphere diagnostics
	if (mlHeroSMSCombined15rq || mlHeroMNEEEye15rb) {
		for (const auto &region : sms15sg::regions)
			region.Log(f);
	}
	// 15sg END log sphere diagnostics
	if (mlHeroSMSCombined15rq) {
		fprintf(f, "SMS_CARPORT_OPTIONS glossyGlassEye=%u sphereFaceFallback=%u referenceFaceSolver=%u\n",
			static_cast<unsigned>(smsGlossyGlassEye), static_cast<unsigned>(smsSphereFaceFallback),
			static_cast<unsigned>(smsReferenceFaceSolver));
		fprintf(f, "SMS_LONG_RETRY_WARMUP active=%u minInterfaces=%u warmupTrials=%u paths=%llu boosted=%llu "
			"trials=%llu above8192=%llu maxInterfaces=%u\n", static_cast<unsigned>(smsLongRetryWarmup),
			smsLongRetryInterfaces, smsLongRetryWarmupTrials, static_cast<unsigned long long>(smsLongRetryPaths.load()),
			static_cast<unsigned long long>(smsLongRetryBoosted.load()), static_cast<unsigned long long>(smsLongRetryTrialCount.load()),
			static_cast<unsigned long long>(smsLongRetryAbove8192.load()), smsLongRetryMaxInterfaces.load());
		smsCarportStages.Log(f);
		if (smsCheckRarePdf) {
			fprintf(f, "SMS_RARE_PDF_SEARCH probes=%u exact=%u comparable=%u\n",
				smsRareProbes.load(), static_cast<unsigned>(smsRareClaims[1].load()),
				static_cast<unsigned>(smsRareClaims[0].load()));
			for (unsigned i = 0; i < smsRareResults.size(); ++i) {
				const auto &r = smsRareResults[i];
				if (!r.candidates)
					continue;
				fprintf(f, "SMS_RARE_PDF exact=%u pixel=(%u,%u) origin=(%.9g,%.9g,%.9g) light=(%.9g,%.9g,%.9g) "
					"wavelength=%.9g geometry=%.9g legacyHits=%u legacyWeight=%.9g "
					"probabilitySeed=%u probabilityTrials=%u matches=%u weightSeed=%u rouletteSeed=%u "
					"weightTrials=%u meanWeight=%.9g weightSE=%.9g\n",
					i, r.pixelX, r.pixelY, r.receiver.x, r.receiver.y, r.receiver.z,
					r.endpoint.x, r.endpoint.y, r.endpoint.z, r.wavelength, r.geometry, r.legacyHits,
					r.legacyWeight, rareProbabilitySeed, rareProbabilityTrials, r.hits,
					rareWeightSeed, rareRouletteSeed, rareWeightTrials, r.meanWeight, r.weightSE);
			}
		}
		for (unsigned family = 0; family < smsPdfSlots.size(); ++family) {
			const unsigned count = std::min(smsPdfEndpoints, smsPdfSlots[family].load());
			for (unsigned slot = 0; slot < count; ++slot) {
				const auto &audit = smsPdfResults[family][slot];
				fprintf(f, "SMS_CARPORT_PDF family=%u slot=%u trials=%u matches=%u lockedMatches=%u "
					"strictMatches=%u weightSamples=%u meanWeight=%.9g probabilityTimesWeight=%.9g "
					"basePdf=%.9g geometry=%.9g finiteOverGeometry=(%.9g,%.9g,%.9g)\n",
					family, slot, smsPdfStarts, audit.matches, audit.lockedMatches, audit.strictMatches,
					smsPdfWeightSamples, audit.meanRetryWeight, audit.ratio, audit.basePdf, audit.geometry,
					audit.finiteOverGeometry[0], audit.finiteOverGeometry[1], audit.finiteOverGeometry[2]);
			}
		}
	}
	if (mlHeroMNEEEye15rb)
		fprintf(f, "phase15ud MNEE_SPHERE_TRANSFER geometric=%llu legacy=%llu\n",
			mnee15rb::geometricTransferCount.load(), mnee15rb::legacyTransferCount.load());
	const unsigned replayCount = std::min(smsSphereReplayCount.load(), static_cast<unsigned>(smsSphereReplaySamples.size()));
	for (unsigned i = 0; i < replayCount; ++i) {
		const auto &replay = smsSphereReplaySamples[i];
		fprintf(f, "phase15ty SMS_MNEE_SAME_SEED sample=%u smsOutcome=%u interfaces=%u "
			"newtonFailure=%u projectionOutcome=%u projectionInterface=%u transmissionOutcome=%u "
			"transmissionInterface=%u initialResidual=%.9g finalResidual=%.9g\n",
			i, static_cast<unsigned>(replay.outcome), replay.solve.vertexCount,
			static_cast<unsigned>(replay.solve.failure), static_cast<unsigned>(replay.projection.outcome),
			replay.projection.interfaceIndex, static_cast<unsigned>(replay.transmission.outcome),
			(replay.transmission.outcome ? replay.transmission.interfaceIndex + 1u : 0u), replay.solve.initialResidual, replay.solve.finalResidual);
		const auto &face = replay.transmission;
		if (smsProfileSeedReplay && face.expectedMesh != ~0u && face.hitMesh != ~0u) {
			const auto &expected = scene.GetObjects().GetSceneObject(face.expectedMesh);
			const auto &hit = scene.GetObjects().GetSceneObject(face.hitMesh);
			fprintf(f, "CARPORT_REJECTED_FACE sample=%u interface=%u laterProjection=%u "
				"expectedObject=%s expectedID=%u expectedTriangle=%u expectedNormal=(%.7g,%.7g,%.7g) "
				"hitObject=%s hitID=%u hitTriangle=%u hitNormal=(%.7g,%.7g,%.7g) replay=%u retryDirectionDelta=%.9g\n",
				i, face.interfaceIndex + 1u, static_cast<unsigned>(face.laterProjection),
				expected.GetName().c_str(), expected.GetID(), face.expectedTriangle, face.expectedNormal.x,
				face.expectedNormal.y, face.expectedNormal.z, hit.GetName().c_str(),
				hit.GetID(), face.hitTriangle, face.hitNormal.x, face.hitNormal.y, face.hitNormal.z,
				static_cast<unsigned>(replay.faceReplay), replay.retryDirectionDelta);
		}
		if (smsProfileReflectedReplay)
			fprintf(f, "phase15uf SMS_REFLECTED_EYE_REPLAY sample=%u mneeInterfaces=%u mixedEye=%u receiverMaterial=%u eyeEvents=%s\n",
				i, replay.mneeInterfaces, static_cast<unsigned>(replay.mixedEye), replay.receiverMaterial,
				replay.eyeEvents.data());
		if (smsProfileSeedReplay && replay.outcome == sms15sg::SeedOutcome::Solved)
			fprintf(f, "phase15ub SMS_MNEE_PROFILE_PAIR sample=%u transferValid=%u "
				"receiverDirectionDelta=%.9g geometryRatio=%.9g transmissionRatio=%.9g\n",
				i, static_cast<unsigned>(replay.transferValid), replay.receiverDirectionDelta,
				replay.geometryRatio, replay.transmissionRatio);
		if (smsProfileSeedReplay && replay.transferValid)
			fprintf(f, "phase15uc SMS_MNEE_PROFILE_FINITE sample=%u firstCosineRatio=%.9g "
				"transferDeterminantRatio=%.9g finiteOverSMS=(%.9g,%.9g,%.9g)\n",
				i, replay.firstCosineRatio, replay.transferDeterminantRatio,
				replay.finiteGeometryOverSMS[0], replay.finiteGeometryOverSMS[1], replay.finiteGeometryOverSMS[2]);
		if (replay.stalledAudit)
			fprintf(f, "phase15tz SMS_STALLED_PATH sample=%u transmissionSides=%u "
				"firstBlockedSegment=%u firstInvalidRefraction=%u maxDirectionDelta=%.9g\n",
				i, static_cast<unsigned>(replay.transmissionSides), replay.firstBlockedSegment,
				replay.firstInvalidRefraction, replay.maxDirectionDelta);
	}
	if (mlHeroSMSCombined15rq) {
		sms15si::Log(f, scene);
		for (unsigned i = 0; i < sms15so::counters.size(); ++i)
			sms15so::counters[i].Log(f, sms15sg::regions[i]);
	}
	sms15ri::probe.Log(f, mlHeroSMSChainLength15ri, maxPathDepth.depth, maxPathDepth.specularDepth);
	// 15rp BEGIN log native SMS replay
	if (mlHeroSMSChainLength15ri == 8u)
		sms15rpNativeAudit.Log(f);
	if (mlHeroSMSCombined15rq && !hybridBackForwardEnable && !photonGICache) {
		const auto &c = sms15rq::counters;
		// 15sp BEGIN log SMS selection probability
		fprintf(f, "phase15sp SMS_SELECTION selectionProbability=%.9g\n",
			SMS15rnSelectionProbability);
		// 15sp END log SMS selection probability
		fprintf(f, "phase15rq SMS_COMBINED trials=%u smsAdded=%llu smsExhausted=%llu "
			"nativeKept=%llu nativeDelegated=%llu nativeExhausted=%llu\n",
			sms15rq::budget, c.smsAdded.load(), c.smsExhausted.load(),
			c.nativeKept.load(), c.nativeDelegated.load(), c.nativeExhausted.load());
		// 15rv BEGIN report analytic contributions to the PATH film
		fprintf(f, "phase15rv SMS_ANALYTIC_LIGHTS pointAdded=%llu sphereAdded=%llu\n",
			sms15rq::analyticAdded[0].load(), sms15rq::analyticAdded[1].load());
		// 15rv END report analytic contributions to the PATH film
		// 15rw BEGIN report the point contribution at its actual chain length
		for (unsigned i = 0u; i < sms15rq::pointAddedByLength.size(); ++i) {
			const auto added = sms15rq::pointAddedByLength[i].load();
			if (added)
				fprintf(f, "phase15rw SMS_POINT_CHAIN lightInterfaces=%u smsAdded=%llu\n", 2u * (i + 1u), added);
		}
		// 15rw END report the point contribution at its actual chain length
		// 15rx BEGIN report sphere ownership and actual light chain length
		fprintf(f, "phase15rx SMS_SPHERE_MODE shortChainsEnabled=%u\n", mlHeroMNEEEye15rb ? 0u : 1u);
		// 15su BEGIN log the sphere start mixture
		fprintf(f, "phase15su SMS_SPHERE_START_MIX straightProbability=%.9g sameDistributionForReplay=1\n",
			mlHeroMNEEEye15rb ? 0.f : SMS15suStraightStartProbability);
		// 15su END log the sphere start mixture
		if (mlHeroSMSGuiding15te)
			fprintf(f, "phase15te SMS_START_GUIDING starts=%llu guided=%llu added=%llu guidedAdded=%llu replayTrials=%llu frozenReplay=1\n",
				sms15te::counters.starts.load(), sms15te::counters.guided.load(),
				sms15te::counters.contributed.load(), sms15te::counters.guidedContributed.load(),
				sms15te::counters.retries.load());
		for (unsigned i = 0u; i < sms15rq::sphereAddedByLength.size(); ++i) {
			const auto added = sms15rq::sphereAddedByLength[i].load();
			if (added)
				fprintf(f, "phase15rx SMS_SPHERE_CHAIN lightInterfaces=%u smsAdded=%llu\n", 2u * (i + 1u), added);
		}
		// 15rx END report sphere ownership and actual light chain length
		// 15ry BEGIN report area and mesh chains paired with PATH
		for (unsigned i = 0u; i < sms15rq::meshByLength.size(); ++i) {
			const auto &entry = sms15rq::meshByLength[i];
			const auto added = entry.smsAdded.load(), kept = entry.nativeKept.load(),
				delegated = entry.nativeDelegated.load();
			if (added || kept || delegated)
				fprintf(f, "phase15ry SMS_MESH_CHAIN lightInterfaces=%u smsAdded=%llu "
					"nativeKept=%llu nativeDelegated=%llu\n", 2u * (i + 1u), added, kept, delegated);
		}
		// 15ry END report area and mesh chains paired with PATH
		// 15rz BEGIN report spectral transport and PDF for the same path
		for (unsigned i = 0u; i < std::min(sms15rzPairCount.load(), SMS15rzPairCapacity); ++i) {
			const auto &p = sms15rzPairs[i];
			if (p.wavelength > 0.f)
				fprintf(f, "phase15rz SMS_SPECTRAL_PAIR nm=%.9g nativeTransport=%.12g smsTransport=%.12g "
					"nativePdfA=%.12g smsNativePdfA=%.12g\n", p.wavelength, p.nativeTransport,
					p.smsTransport, p.nativePdfA, p.smsNativePdfA);
		}
		// 15rz END report spectral transport and PDF for the same path
		// 15sa BEGIN report HDRI film contributions and native MIS
		unsigned long long hdrAdded = sms15sfHdrLongAdded.load(), hdrWeighted = sms15sfHdrLongNative.load();
		for (unsigned i = 0u; i < sms15sbEnvironmentCounters.size(); ++i) {
			const auto &entry = sms15sbEnvironmentCounters[i];
			const auto added = entry.added.load(), weighted = entry.nativeWeighted.load();
			hdrAdded += added;
			hdrWeighted += weighted;
			if (added || weighted)
				fprintf(f, "phase15sb SMS_HDRI_CHAIN lightInterfaces=%u measure=SOLID_ANGLE smsAdded=%llu nativeWeighted=%llu\n",
					2u * (i + 1u), added, weighted);
		}
		fprintf(f, "phase15sa SMS_HDRI measure=SOLID_ANGLE smsAdded=%llu nativeWeighted=%llu\n", hdrAdded, hdrWeighted);
		// 15sa END report HDRI film contributions and native MIS
		// 15sc BEGIN report both sides of the HDRI path
		for (unsigned i = 0u; i < sms15scCameraCounters.size(); ++i) {
			const auto &row = sms15scCameraCounters[i];
			for (unsigned j = 0u; j < row.size(); ++j) {
				const auto added = row[j].added.load(), weighted = row[j].nativeWeighted.load();
				if (added || weighted)
					fprintf(f, "phase15sc SMS_HDRI_CAMERA_CHAIN cameraInterfaces=%u lightInterfaces=%u "
						"smsAdded=%llu nativeWeighted=%llu\n", 2u * (i + 1u), 2u * (j + 1u), added, weighted);
			}
		}
		// 15sc END report both sides of the HDRI path
		// 15sd BEGIN report dispersive HDRI with chromatic Matte
		for (unsigned i = 0; i < sms15sdSpectralCounters.size(); ++i)
			fprintf(f, "phase15sd SMS_HDRI_DISPERSIVE_MATTE cameraCollapsed=%u smsAdded=%llu nativeWeighted=%llu\n",
				i, sms15sdSpectralCounters[i].added.load(), sms15sdSpectralCounters[i].nativeWeighted.load());
		fprintf(f, "phase15sd SMS_HDRI_SPECTRAL_PAIRS compared=%llu maxTransportRelativeError=%.9g "
			"maxGlassMassRelativeError=%.9g\n", sms15sdCompared.load(), sms15sdTransportError.load(),
			sms15sdEventMassError.load());
		// 15sd END report dispersive HDRI with chromatic Matte
		// 15se BEGIN report Glossy2 transport and native MIS
		for (unsigned i = 0u; i < sms15seGlossy2Counters.size(); ++i)
			fprintf(f, "phase15se SMS_HDRI_GLOSSY2 cameraCollapsed=%u smsAdded=%llu nativeWeighted=%llu "
				"maxReceiverPdfRelativeError=%.9g\n", i, sms15seGlossy2Counters[i].added.load(),
				sms15seGlossy2Counters[i].nativeWeighted.load(), sms15seReceiverPdfError.load());
		// 15se END report Glossy2 transport and native MIS
		// 15ru BEGIN report combined dispersive paths on colored Matte
		for (unsigned i = 0u; i < sms15rq::spectralCounters.size(); ++i) {
			const auto &spectral = sms15rq::spectralCounters[i];
			fprintf(f, "phase15ru SMS_DISPERSIVE_MATTE cameraCollapsed=%u smsAdded=%llu nativeDelegated=%llu\n",
				i, spectral.smsAdded.load(), spectral.nativeDelegated.load());
		}
		// 15ru END report combined dispersive paths on colored Matte
		// 15rs BEGIN report the sampled camera-side chain lengths
		for (unsigned i = 0; i < sms15rq::cameraCounters.size(); ++i) {
			const auto &camera = sms15rq::cameraCounters[i];
			const auto added = camera.smsAdded.load(), kept = camera.nativeKept.load(),
				delegated = camera.nativeDelegated.load();
			if (added || kept || delegated)
				fprintf(f, "phase15rs SMS_CAMERA_COMBINED cameraInterfaces=%u "
					"smsAdded=%llu nativeKept=%llu nativeDelegated=%llu\n",
					2u * (i + 1u), added, kept, delegated);
		}
		// 15rs END report the sampled camera-side chain lengths
	}
	// 15rp END log native SMS replay
	if (mlHeroSMSFilm15rn && !hybridBackForwardEnable && !photonGICache)
		fprintf(f, "phase15tf SMS_FILM_MODE mode=ISOLATED weights=PRODUCTION contributions=%llu\n",
			smsIsolatedContributions15tf.load());
	// 15ri END exact-length SMS probe log
	const unsigned long long solverRuns = mnee15rb::Count(mnee15rb::CNT_SOLVER_RUN);
	const unsigned long long totalIterations = mnee15rb::Count(mnee15rb::CNT_TOTAL_ITERATIONS);
	const double averageIterations = solverRuns ?
		static_cast<double>(totalIterations) / solverRuns : 0.;
	const double averageFinalResidual = solverRuns ?
		static_cast<double>(mnee15rb::finalResidualNanoSum.load(std::memory_order_relaxed)) /
		(1.e9 * solverRuns) : 0.;
	const auto &sphereEndpoints = mnee15rbSphereEndpointCounters;
	const auto &triangleEndpoints = mnee15rbTriangleEndpoints;
	using MeshAudit = MNEE15rbTriangleEndpointAudit;
	const std::array<unsigned, MeshAudit::poolCount> meshPoolProbes{{
		triangleEndpoints.inspected[0].load(std::memory_order_relaxed),
		triangleEndpoints.inspected[1].load(std::memory_order_relaxed)}};
	const unsigned meshProbes = meshPoolProbes[0] + meshPoolProbes[1];
	fprintf(f, "phase15rb MNEE_MESH_ENDPOINT_SUMMARY inspected=%u budget=%u primaryMatteInspected=%u otherInspected=%u budgetPerPool=%u unsupportedEmission=%u invalid=%u pdfMismatches=%u maxPdfRelativeError=%.9g maxShadowEndpointOffset=%.9g\n",
		meshProbes, MeshAudit::sampleBudget, meshPoolProbes[0], meshPoolProbes[1], MeshAudit::poolBudget,
		triangleEndpoints.unsupportedEmission.load(std::memory_order_relaxed),
		triangleEndpoints.invalid.load(std::memory_order_relaxed),
		triangleEndpoints.pdfMismatches.load(std::memory_order_relaxed),
		triangleEndpoints.maxPdfRelativeError.load(std::memory_order_relaxed),
		triangleEndpoints.maxShadowEndpointOffset.load(std::memory_order_relaxed));
	for (unsigned pool = 0; pool < MeshAudit::poolCount; ++pool) {
		const auto &triangleSample = triangleEndpoints.firstSamples[pool];
		if (!triangleSample.valid)
			continue;
		fprintf(f, "phase15rb MNEE_MESH_ENDPOINT_SAMPLE pool=%s mesh=%u triangle=%u endpoint=(%.9g,%.9g,%.9g) normal=(%.9g,%.9g,%.9g) lightPickPdf=%.9g directPdfW=%.9g conditionalPdfA=%.9g expectedPdfA=%.9g\n",
			pool == 0 ? "PRIMARY_MATTE" : "OTHER", triangleSample.meshIndex, triangleSample.triangleIndex,
			triangleSample.endpoint.x, triangleSample.endpoint.y, triangleSample.endpoint.z,
			triangleSample.normal.x, triangleSample.normal.y, triangleSample.normal.z,
			triangleSample.lightPickPdf, triangleSample.pdfW, triangleSample.pdfA, triangleSample.expectedPdfA);
	}
	std::array<unsigned, MeshAudit::SOLVE_OUTCOME_COUNT> meshOutcomes{};
	std::array<unsigned, MeshAudit::PDF_COMPARED + 1> meshPdfOutcomes{};
	const MeshAudit::Connection *meshExample = nullptr;
	const MeshAudit::Connection *meshJacobianWorst = nullptr;
	const MeshAudit::Connection *meshPdfExample = nullptr;
	double minMeshPdfRatio = std::numeric_limits<double>::infinity(), maxMeshPdfRatio = 0.;
	double maxMeshPowerWeightSumError = 0.;
	unsigned meshJacobianMeasured = 0, meshJacobianInvalid = 0;
	unsigned strictAttempts = 0, strictConverged = 0, strictCompared = 0, strictImproved = 0;
	unsigned primaryParallelSeeds = 0, primaryOtherSeeds = 0;
	unsigned primaryParallelNewtonFailures = 0, primaryOtherNewtonFailures = 0;
	std::array<unsigned, MeshAudit::CONE_NOT_EXCLUDED + 1> primaryConeOutcomes{};
	const MeshAudit::Connection *coneExample = nullptr;
	double minConeGap = std::numeric_limits<double>::infinity();
	double maxPairedBaselineError = 0., maxPairedStrictError = 0.;
	double maxMeshJacobianError = 0., maxMeshStepDifference = 0.;
	float maxMeshResidual = 0.f;
	float maxMeshCosDelta = 0.f;
	for (unsigned i = 0; i < MeshAudit::sampleBudget; ++i) {
		if (i % MeshAudit::poolBudget >= meshPoolProbes[i / MeshAudit::poolBudget])
			continue;
		const auto &connection = triangleEndpoints.connections[i];
		++meshOutcomes[connection.outcome];
		++meshPdfOutcomes[connection.pdfOutcome];
		if (i < MeshAudit::poolBudget && connection.solver.iterations &&
				connection.solver.vertexCount == connection.seedInterfaces.size()) {
			const auto &first = connection.seedInterfaces[0];
			const auto &second = connection.seedInterfaces[1];
			const float firstCos = Dot(first.normal, connection.receiverNormal);
			const float secondCos = Dot(second.normal, connection.receiverNormal);
			const float normalDot = Dot(first.normal, second.normal);
			const bool parallel = fabsf(firstCos) >= 1.f - 1e-5f &&
				fabsf(secondCos) >= 1.f - 1e-5f && normalDot <= -1.f + 1e-5f;
			++(parallel ? primaryParallelSeeds : primaryOtherSeeds);
			const auto &cones = connection.refractionCones;
			++primaryConeOutcomes[cones.outcome];
			if (cones.outcome >= MeshAudit::CONE_DISJOINT && cones.gap < minConeGap) {
				minConeGap = cones.gap;
				coneExample = &connection;
			}
			if (connection.outcome == MeshAudit::NEWTON_FAILED) {
				++(parallel ? primaryParallelNewtonFailures : primaryOtherNewtonFailures);
				const auto &p = connection.receiver;
				const auto &q = connection.endpoint;
				fprintf(f, "phase15rb MNEE_MESH_SEED_FAILURE slot=%u receiver=(%.9g,%.9g,%.9g) lightPoint=(%.9g,%.9g,%.9g) parallelOppositeToReceiver=%u seedNormalDot=%.9g initialResidual=%.9g\n",
					i, p.x, p.y, p.z, q.x, q.y, q.z, parallel ? 1u : 0u,
					normalDot, connection.solver.initialResidual);
				for (unsigned j = 0; j < connection.seedInterfaces.size(); ++j) {
					const auto &seed = connection.seedInterfaces[j];
					fprintf(f, "phase15rb MNEE_MESH_SEED_INTERFACE slot=%u interface=%u mesh=%u triangle=%u point=(%.9g,%.9g,%.9g) normal=(%.9g,%.9g,%.9g) cosToReceiverNormal=%.9g\n",
						i, j + 1u, seed.meshIndex, seed.triangleIndex,
						seed.point.x, seed.point.y, seed.point.z, seed.normal.x, seed.normal.y, seed.normal.z,
						Dot(seed.normal, connection.receiverNormal));
				}
				const auto &projection = connection.terminalProjection;
				if (projection.interfaceIndex) {
					static constexpr std::array<const char *, mnee15rb::PROJECTION_OUTCOME_COUNT> outcomes{{
						"OK", "INVALID_DISTANCE", "RAY_MISS", "MISS_AFTER_OTHER_MESH",
						"VERTEX_SETUP", "SEGMENT_EXHAUSTED", "HIT_LIMIT"}};
					static constexpr std::array<const char *, mnee15rb::PROJECTION_PLANE_POSITION_COUNT> planes{{
						"NOT_EVALUATED", "NON_FINITE", "PARALLEL", "BEFORE_MINT", "WITHIN_SEGMENT", "BEYOND_MAXT"}};
					fprintf(f, "phase15rb MNEE_MESH_PROJECTION_FAILURE slot=%u interface=%u mesh=%u triangle=%u outcome=%s plane=%s beta=%.9g origin=(%.9g,%.9g,%.9g) tentative=(%.9g,%.9g,%.9g) source=(%.9g,%.9g,%.9g) sourceNormal=(%.9g,%.9g,%.9g)\n",
						i, projection.interfaceIndex, projection.meshIndex, projection.triangleIndex,
						outcomes[projection.outcome], planes[projection.planePosition], projection.beta,
						projection.origin.x, projection.origin.y, projection.origin.z,
						projection.tentative.x, projection.tentative.y, projection.tentative.z,
						projection.source.x, projection.source.y, projection.source.z,
						projection.sourceNormal.x, projection.sourceNormal.y, projection.sourceNormal.z);
				}
			}
		}
		if (connection.pdfOutcome == MeshAudit::PDF_COMPARED) {
			const double ratio = connection.meshPdfA / connection.nativePdfA;
			if (ratio < minMeshPdfRatio) {
				minMeshPdfRatio = ratio;
				meshPdfExample = &connection;
			}
			maxMeshPdfRatio = std::max(maxMeshPdfRatio, ratio);
			maxMeshPowerWeightSumError = std::max(maxMeshPowerWeightSumError,
				std::abs(connection.nativePowerWeight + connection.meshPowerWeight - 1.));
		}
		const auto &strict = connection.strictSolver;
		if (strict.iterations) {
			++strictAttempts;
			strictConverged += strict.converged;
			if (!connection.solver.converged || !strict.converged) {
				static constexpr std::array<const char *, mnee15rb::FAIL_COUNT> failureNames{{
					"NONE", "NO_GLASS", "NON_GLASS_BLOCKER", "VERTEX_OVERFLOW", "VERTEX_SETUP",
					"CONSTRAINT", "MATRIX", "PROJECTION", "NO_PROGRESS", "TRANSMISSION",
					"STEP_SIZE", "ITERATION_LIMIT"}};
				fprintf(f, "phase15rb MNEE_MESH_NEWTON_FAILURE slot=%u mesh=%u triangle=%u glassVertices=%u wavelengthNm=%.9g baselineFailure=%s baselineIterations=%u baselineResidual=%.9g strictFailure=%s strictIterations=%u strictResidual=%.9g\n",
					i, connection.meshIndex, connection.triangleIndex, strict.vertexCount, connection.wavelength,
					failureNames[connection.solver.failure], connection.solver.iterations,
					connection.solver.finalResidual, failureNames[strict.failure], strict.iterations,
					strict.finalResidual);
			}
		}
		if (!meshExample || connection.outcome > meshExample->outcome)
			meshExample = &connection;
		if (connection.outcome == MeshAudit::SOLVED) {
			maxMeshResidual = std::max(maxMeshResidual, connection.solver.finalResidual);
			maxMeshCosDelta = std::max(maxMeshCosDelta, fabsf(connection.solvedCos - connection.seedCos));
		}
		// 15rc BEGIN dispersion log output
		for (const auto &probe : connection.dispersion) {
			if (!probe.status)
				continue;
			fprintf(f, "phase15rc MNEE_MESH_DISPERSION_SAMPLE slot=%u status=%s wavelengthNm=%.9g eta=%.9g "
				"receiver=(%.9g,%.9g,%.9g) light=(%.9g,%.9g,%.9g) "
				"entry=(%.9g,%.9g,%.9g) exit=(%.9g,%.9g,%.9g) residual=%.9g "
				"geometry=%.9g snellGeometry=%.9g transmissionY=%.9g filmChanged=0\n",
				i, probe.status, probe.wavelength, probe.eta,
				connection.receiver.x, connection.receiver.y, connection.receiver.z,
				connection.endpoint.x, connection.endpoint.y, connection.endpoint.z,
				probe.entry.x, probe.entry.y, probe.entry.z, probe.exit.x, probe.exit.y, probe.exit.z,
				probe.residual, probe.geometry, probe.snellGeometry, probe.transmission);
		}
		// 15rc END dispersion log output
		if (connection.differenceStep <= 0.)
			continue;
		const double reference = connection.halfStepGeometry;
		if (!(reference > 0. && std::isfinite(reference) &&
				connection.numericalGeometry > 0. && std::isfinite(connection.numericalGeometry))) {
			++meshJacobianInvalid;
			continue;
		}
		++meshJacobianMeasured;
		const double relativeError = std::abs(connection.geometry - reference) / reference;
		if (connection.strictGeometry > 0.f) {
			const double strictError = std::abs(connection.strictGeometry - reference) / reference;
			++strictCompared;
			strictImproved += strictError < relativeError;
			maxPairedBaselineError = std::max(maxPairedBaselineError, relativeError);
			maxPairedStrictError = std::max(maxPairedStrictError, strictError);
		}
		const double stepDifference = std::abs(connection.numericalGeometry - reference) / reference;
		maxMeshStepDifference = std::max(maxMeshStepDifference, stepDifference);
		if (!meshJacobianWorst || relativeError > maxMeshJacobianError) {
			meshJacobianWorst = &connection;
			maxMeshJacobianError = relativeError;
		}
	}
	fprintf(f, "phase15rb MNEE_MESH_SOLVE_SUMMARY inspected=%u notRun=%u unsupportedReceiver=%u seedFailed=%u newtonFailed=%u emissionRejected=%u transferFailed=%u transportFailed=%u solved=%u maxSolvedResidual=%.9g maxSolvedCosDelta=%.9g\n",
		meshProbes, meshOutcomes[MeshAudit::NOT_RUN], meshOutcomes[MeshAudit::UNSUPPORTED_RECEIVER],
		meshOutcomes[MeshAudit::SEED_FAILED], meshOutcomes[MeshAudit::NEWTON_FAILED],
		meshOutcomes[MeshAudit::EMISSION_REJECTED], meshOutcomes[MeshAudit::TRANSFER_FAILED],
		meshOutcomes[MeshAudit::TRANSPORT_FAILED], meshOutcomes[MeshAudit::SOLVED],
		maxMeshResidual, maxMeshCosDelta);
	fprintf(f, "phase15rb MNEE_MESH_SEED_SUMMARY primaryMatte=%u parallelOpposite=%u otherNormals=%u parallelNewtonFailed=%u otherNewtonFailed=%u\n",
		meshPoolProbes[0], primaryParallelSeeds, primaryOtherSeeds,
		primaryParallelNewtonFailures, primaryOtherNewtonFailures);
	fprintf(f, "phase15rb MNEE_MESH_REFRACTION_CONE_SUMMARY notTested=%u unsupportedOptics=%u disjoint=%u notExcluded=%u\n",
		primaryConeOutcomes[MeshAudit::CONE_NOT_TESTED], primaryConeOutcomes[MeshAudit::CONE_UNSUPPORTED_OPTICS],
		primaryConeOutcomes[MeshAudit::CONE_DISJOINT], primaryConeOutcomes[MeshAudit::CONE_NOT_EXCLUDED]);
	if (coneExample) {
		const auto &cones = coneExample->refractionCones;
		const double radiansToDegrees = 180. / std::acos(-1.);
		fprintf(f, "phase15rb MNEE_MESH_REFRACTION_CONE_SAMPLE wavelengthNm=%.9g eta=(%.9g,%.9g) axisAngleDeg=%.9g entryLimitDeg=%.9g exitLimitDeg=%.9g gapDeg=%.9g\n",
			coneExample->wavelength, cones.entryEta, cones.exitEta, cones.axisAngle * radiansToDegrees,
			cones.entryLimit * radiansToDegrees, cones.exitLimit * radiansToDegrees,
			cones.gap * radiansToDegrees);
	}
	if (meshExample && meshExample->outcome >= MeshAudit::SEED_FAILED)
		fprintf(f, "phase15rb MNEE_MESH_SOLVE_SAMPLE solved=%u glassVertices=%u iterations=%u solverFailure=%u wavelengthNm=%.9g seedCos=%.9g solvedCos=%.9g residual=%.9g dx1DxLight=%.9g dhDx=%.9g geometry=%.9g glassTransmission=(%.9g,%.9g,%.9g)\n",
			meshExample->outcome == MeshAudit::SOLVED ? 1u : 0u,
			meshExample->solver.vertexCount, meshExample->solver.iterations,
			static_cast<unsigned>(meshExample->solver.failure),
			meshExample->wavelength, meshExample->seedCos, meshExample->solvedCos,
			meshExample->solver.finalResidual, meshExample->dx1DxLight, meshExample->dhDx, meshExample->geometry,
			meshExample->transmission.c[0], meshExample->transmission.c[1], meshExample->transmission.c[2]);
	fprintf(f, "phase15rb MNEE_MESH_JACOBIAN_SUMMARY reference=DOUBLE_PARALLEL_SLAB_SNELL measured=%u skipped=%u invalid=%u maxRelativeError=%.9g maxRelativeStepDifference=%.9g\n",
		meshJacobianMeasured, meshOutcomes[MeshAudit::SOLVED] - meshJacobianMeasured - meshJacobianInvalid,
		meshJacobianInvalid, maxMeshJacobianError, maxMeshStepDifference);
	if (meshJacobianWorst)
		fprintf(f, "phase15rb MNEE_MESH_JACOBIAN_SAMPLE wavelengthNm=%.9g solverResidual=%.9g step=%.9g solverSolidAnglePerArea=%.9g numericSolidAnglePerArea=%.9g halfStepSolidAnglePerArea=%.9g relativeError=%.9g\n",
			meshJacobianWorst->wavelength, meshJacobianWorst->solver.finalResidual,
			meshJacobianWorst->differenceStep, meshJacobianWorst->geometry, meshJacobianWorst->numericalGeometry,
			meshJacobianWorst->halfStepGeometry, maxMeshJacobianError);
	fprintf(f, "phase15rb MNEE_MESH_NEWTON_COMPARISON baselineTolerance=%.9g strictTolerance=%.9g attempts=%u strictConverged=%u jacobianPairs=%u strictImproved=%u maxPairedBaselineRelativeError=%.9g maxPairedStrictRelativeError=%.9g\n",
		mnee15rb::SOLVER_THRESHOLD, MeshAudit::strictThreshold, strictAttempts, strictConverged,
		strictCompared, strictImproved, maxPairedBaselineError, maxPairedStrictError);
	fprintf(f, "phase15rb MNEE_MESH_SOLVED_PDF_SUMMARY notTested=%u indirect=%u nonMatte=%u transparentPrefix=%u depthLimit=%u glassCount=%u glassMesh=%u requiresRR=%u invalidPdf=%u compared=%u minMeshOverNative=%.9g maxMeshOverNative=%.9g maxPowerWeightSumError=%.9g measure=EMITTER_AREA_CONDITIONAL_ON_HERO weightsApplied=0\n",
		meshPdfOutcomes[MeshAudit::PDF_NOT_TESTED], meshPdfOutcomes[MeshAudit::PDF_INDIRECT],
		meshPdfOutcomes[MeshAudit::PDF_NON_MATTE], meshPdfOutcomes[MeshAudit::PDF_TRANSPARENT_PREFIX],
		meshPdfOutcomes[MeshAudit::PDF_DEPTH_LIMIT], meshPdfOutcomes[MeshAudit::PDF_GLASS_COUNT],
		meshPdfOutcomes[MeshAudit::PDF_GLASS_MESH],
		meshPdfOutcomes[MeshAudit::PDF_REQUIRES_RR], meshPdfOutcomes[MeshAudit::PDF_INVALID],
		meshPdfOutcomes[MeshAudit::PDF_COMPARED], meshPdfExample ? minMeshPdfRatio : 0.,
		maxMeshPdfRatio, maxMeshPowerWeightSumError);
	if (meshPdfExample)
		fprintf(f, "phase15rb MNEE_MESH_SOLVED_PDF_SAMPLE mesh=%u triangle=%u wavelengthNm=%.9g receiver=(%.9g,%.9g,%.9g) receiverPdfW=%.9g glassMass=(%.9g,%.9g) rr=(1,1,1) geometry=%.9g nativePdfA=%.9g meshPdfA=%.9g nativePowerWeight=%.9g meshPowerWeight=%.9g\n",
			meshPdfExample->meshIndex, meshPdfExample->triangleIndex, meshPdfExample->wavelength,
			meshPdfExample->receiver.x, meshPdfExample->receiver.y, meshPdfExample->receiver.z,
			meshPdfExample->receiverPdfW, meshPdfExample->nativeGlassMass[0], meshPdfExample->nativeGlassMass[1],
			meshPdfExample->geometry, meshPdfExample->nativePdfA, meshPdfExample->meshPdfA,
			meshPdfExample->nativePowerWeight, meshPdfExample->meshPowerWeight);
	const auto &nativeMesh = mnee15rbNativeMeshHits;
	const auto nativeHits = nativeMesh.hits.load(std::memory_order_relaxed);
	const auto probedHits = std::min<unsigned long long>(nativeHits, nativeMesh.sampleBudget);
	using NativeMesh = MNEE15rbNativeMeshAudit;
	std::array<unsigned, NativeMesh::COMPARED + 1> nativeOutcomes{};
	std::array<unsigned, NativeMesh::MATCHED + 1> replayOutcomes{};
	std::array<unsigned, NativeMesh::MIS_PAIRED + 1> nativeMisOutcomes{};
	const NativeMesh::Sample *misExample = nullptr;
	double maxNativePdfError = 0., maxPairedWeightSumError = 0., maxNoProposalWeightError = 0.;
	float maxMatchedVertexDelta = 0.f, maxMatchedDirectionDelta = 0.f;
	unsigned nativeGlassMassChecks = 0;
	float maxNativeGlassMassDelta = 0.f;
	for (unsigned i = 0; i < probedHits; ++i) {
		const auto &s = nativeMesh.samples[i];
		++nativeOutcomes[s.outcome];
		++replayOutcomes[s.replayOutcome];
		++nativeMisOutcomes[s.misOutcome];
		if (s.misOutcome == NativeMesh::MIS_PAIRED) {
			const double pdfError = std::abs(s.reconstructedNativePdfA - s.nativePdfA) / s.nativePdfA;
			if (!misExample || pdfError > maxNativePdfError) {
				misExample = &s;
				maxNativePdfError = pdfError;
			}
			maxPairedWeightSumError = std::max(maxPairedWeightSumError,
				std::abs(s.nativePowerWeight + s.meshPowerWeight - 1.));
		}
		if (s.misOutcome == NativeMesh::MIS_NO_MESH_PROPOSAL)
			maxNoProposalWeightError = std::max(maxNoProposalWeightError, std::abs(s.nativePowerWeight - 1.));
		nativeGlassMassChecks += s.checkedGlassMasses;
		maxNativeGlassMassDelta = std::max(maxNativeGlassMassDelta, s.maxGlassMassDelta);
		fprintf(f, "phase15rb MNEE_MESH_NATIVE_HIT_SAMPLE slot=%u outcome=%u pixel=(%u,%u) mesh=%u triangle=%u wavelengthNm=%.9g contributionY=%.9g receiverPdfW=%.9g receiverRR=%.9g glassMass=(%.9g,%.9g) glassRR=(%.9g,%.9g) lightPickPdf=%.9g trianglePdfA=%.9g geometry=%.9g residual=%.9g nativePdfA=%.9g meshProposalPdfA=%.9g\n",
			i, static_cast<unsigned>(s.outcome), s.pixelX, s.pixelY, s.meshIndex, s.triangleIndex,
			s.wavelength, s.contributionY, s.receiverPdfW, s.receiverRR, s.eventMass[0], s.eventMass[1],
			s.glassRR[0], s.glassRR[1], s.lightPickPdf, s.trianglePdfA, s.geometry, s.residual,
			s.nativePdfA, s.meshProposalPdfA);
		if (s.replayOutcome != NativeMesh::NOT_REPLAYED)
			fprintf(f, "phase15rb MNEE_MESH_NATIVE_REPLAY_SAMPLE slot=%u outcome=%u glassVertices=%u iterations=%u solverFailure=%u solverResidual=%.9g maxVertexDelta=%.9g receiverDirectionDelta=%.9g\n",
				i, static_cast<unsigned>(s.replayOutcome), s.replay.vertexCount,
				s.replay.iterations, static_cast<unsigned>(s.replay.failure), s.replay.finalResidual,
				s.maxReplayVertexDelta, s.replayReceiverDirectionDelta);
		if (s.replayOutcome == NativeMesh::MATCHED) {
			maxMatchedVertexDelta = std::max(maxMatchedVertexDelta, s.maxReplayVertexDelta);
			maxMatchedDirectionDelta = std::max(maxMatchedDirectionDelta, s.replayReceiverDirectionDelta);
		}
	}
	fprintf(f, "phase15rb MNEE_MESH_NATIVE_HIT_SUMMARY hits=%llu probed=%llu invalidNativePdf=%u lightOutsideProposal=%u invalidManifold=%u compared=%u maxContributionY=%.9g measure=EMITTER_AREA_CONDITIONAL_ON_HERO\n",
		nativeHits, probedHits, nativeOutcomes[NativeMesh::INVALID_NATIVE_PDF],
		nativeOutcomes[NativeMesh::LIGHT_OUTSIDE_PROPOSAL], nativeOutcomes[NativeMesh::INVALID_MANIFOLD],
		nativeOutcomes[NativeMesh::COMPARED], nativeMesh.maxContributionY.load(std::memory_order_relaxed));
	fprintf(f, "phase15rb MNEE_MESH_NATIVE_MASS_CHECK comparedInterfaces=%u maxAbsoluteMassDelta=%.9g\n",
		nativeGlassMassChecks, maxNativeGlassMassDelta);
	fprintf(f, "phase15rb MNEE_MESH_NATIVE_REPLAY_SUMMARY probed=%llu notReplayed=%u receiverRejected=%u noGlassBlocker=%u seedFailed=%u differentInterfaces=%u solverFailed=%u solutionRejected=%u differentConnection=%u matched=%u maxMatchedVertexDelta=%.9g maxMatchedReceiverDirectionDelta=%.9g shadowPassThrough=0.5\n",
		probedHits, replayOutcomes[NativeMesh::NOT_REPLAYED], replayOutcomes[NativeMesh::RECEIVER_REJECTED],
		replayOutcomes[NativeMesh::NO_GLASS_BLOCKER], replayOutcomes[NativeMesh::SEED_FAILED],
		replayOutcomes[NativeMesh::DIFFERENT_INTERFACES], replayOutcomes[NativeMesh::SOLVER_FAILED],
		replayOutcomes[NativeMesh::SOLUTION_REJECTED], replayOutcomes[NativeMesh::DIFFERENT_CONNECTION],
		replayOutcomes[NativeMesh::MATCHED], maxMatchedVertexDelta, maxMatchedDirectionDelta);
	fprintf(f, "phase15rb MNEE_MESH_MIS_PAIR_SUMMARY paired=%u noMeshProposal=%u unverifiedSupport=%u requiresRR=%u dispersive=%u invalidReplayPdf=%u maxNativePdfRelativeError=%.9g maxPairedWeightSumError=%.9g maxNoProposalWeightError=%.9g weightsApplied=0\n",
		nativeMisOutcomes[NativeMesh::MIS_PAIRED], nativeMisOutcomes[NativeMesh::MIS_NO_MESH_PROPOSAL],
		nativeMisOutcomes[NativeMesh::MIS_UNVERIFIED_SUPPORT], nativeMisOutcomes[NativeMesh::MIS_REQUIRES_RR],
		nativeMisOutcomes[NativeMesh::MIS_DISPERSIVE], nativeMisOutcomes[NativeMesh::MIS_INVALID_REPLAY_PDF],
		maxNativePdfError, maxPairedWeightSumError, maxNoProposalWeightError);
	if (misExample)
		fprintf(f, "phase15rb MNEE_MESH_MIS_PAIR_SAMPLE pixel=(%u,%u) wavelengthNm=%.9g nativePdfA=%.9g reconstructedNativePdfA=%.9g meshPdfA=%.9g nativePowerWeight=%.12g meshPowerWeight=%.12g weightSum=%.12g\n",
			misExample->pixelX, misExample->pixelY, misExample->wavelength,
			misExample->nativePdfA, misExample->reconstructedNativePdfA, misExample->meshProposalPdfA,
			misExample->nativePowerWeight, misExample->meshPowerWeight,
			misExample->nativePowerWeight + misExample->meshPowerWeight);
	const auto &meshFilm = mnee15rbMeshFilmCounters[0];
	fprintf(f, "phase15rb MNEE_MESH_FILM_SUMMARY enabled=%u selectionProbability=%.9g selected=%llu added=%llu nativeEligible=%llu nativeWeighted=%llu\n",
		mlHeroMNEEMeshFilm15rb ? 1u : 0u, MNEE_MESH_FILM_SELECTION15rb,
		meshFilm.selected.load(std::memory_order_relaxed), meshFilm.added.load(std::memory_order_relaxed),
		meshFilm.nativeEligible.load(std::memory_order_relaxed), meshFilm.nativeWeighted.load(std::memory_order_relaxed));
	const auto &throughGlass = mnee15rbMeshFilmCounters[1];
	fprintf(f, "phase15rb MNEE_MESH_FILM_THROUGH_GLASS enabled=%u cameraTransmissions=2 selected=%llu added=%llu nativeEligible=%llu nativeWeighted=%llu\n",
		mlHeroMNEEMeshFilm15rb ? 1u : 0u,
		throughGlass.selected.load(std::memory_order_relaxed), throughGlass.added.load(std::memory_order_relaxed),
		throughGlass.nativeEligible.load(std::memory_order_relaxed),
		throughGlass.nativeWeighted.load(std::memory_order_relaxed));
	fprintf(f, "phase15rb MNEE_MESH_FILM_CHROMATIC_RECEIVER primaryAdded=%llu throughGlassAdded=%llu\n",
		meshFilm.chromaticAdded.load(std::memory_order_relaxed),
		throughGlass.chromaticAdded.load(std::memory_order_relaxed));
	const auto &pdfAudit = mnee15rbThroughGlassPdfAudit;
	fprintf(f, "phase15rb MNEE_MESH_FILM_THROUGH_GLASS_PDF_SUMMARY compared=%llu invalid=%llu nonUnitRR=%llu "
		"maxNativePdfRelativeError=%.9g maxMeshPdfRelativeError=%.9g maxNativeWeightAbsoluteError=%.9g\n",
		pdfAudit.compared.load(std::memory_order_relaxed), pdfAudit.invalid.load(std::memory_order_relaxed),
		pdfAudit.nonUnitRR.load(std::memory_order_relaxed), pdfAudit.maxNativeRelativeError.load(std::memory_order_relaxed),
		pdfAudit.maxMeshRelativeError.load(std::memory_order_relaxed),
		pdfAudit.maxNativeWeightError.load(std::memory_order_relaxed));
	// 15rd BEGIN dispersive Mesh MIS summary
	const auto &dispersiveAudit = mnee15rdDispersivePdfAudit;
	fprintf(f, "phase15rd MNEE_MESH_DISPERSION_MIS_SUMMARY primaryAdded=%llu nativeEligible=%llu nativeWeighted=%llu "
		"compared=%llu invalid=%llu nonUnitRR=%llu maxNativePdfRelativeError=%.9g maxMeshPdfRelativeError=%.9g "
		"maxNativeWeightAbsoluteError=%.9g reconstruction=HERO_ONLY\n",
		mnee15rdDispersiveAdded.load(std::memory_order_relaxed),
		mnee15rdDispersiveEligible.load(std::memory_order_relaxed),
		mnee15rdDispersiveWeighted.load(std::memory_order_relaxed),
		dispersiveAudit.compared.load(std::memory_order_relaxed), dispersiveAudit.invalid.load(std::memory_order_relaxed),
		dispersiveAudit.nonUnitRR.load(std::memory_order_relaxed),
		dispersiveAudit.maxNativeRelativeError.load(std::memory_order_relaxed),
		dispersiveAudit.maxMeshRelativeError.load(std::memory_order_relaxed),
		dispersiveAudit.maxNativeWeightError.load(std::memory_order_relaxed));
	// 15rd END dispersive Mesh MIS summary
	fprintf(f, "phase15rb MNEE_MESH_FILM_THROUGH_GLASS_TRANSMISSION_SUMMARY path=RECEIVER_TO_EMITTER "
		"reference=DOUBLE_DIELECTRIC_FRESNEL compared=%llu skipped=%llu maxRelativeError=%.9g\n",
		mnee15rbSlabTransmissionCompared.load(std::memory_order_relaxed),
		mnee15rbSlabTransmissionSkipped.load(std::memory_order_relaxed),
		mnee15rbSlabTransmissionMaxRelativeError.load(std::memory_order_relaxed));
	const auto &matteAudit = mnee15rbThroughGlassMatteAudit;
	fprintf(f, "phase15rb MNEE_MESH_FILM_THROUGH_GLASS_MATTE_SUMMARY comparedPaths=%llu comparedLanes=%llu "
		"skippedPaths=%llu maxAbsoluteError=%.9g maxRelativeError=%.9g\n",
		matteAudit.comparedPaths.load(std::memory_order_relaxed),
		matteAudit.comparedLanes.load(std::memory_order_relaxed),
		matteAudit.skippedPaths.load(std::memory_order_relaxed),
		matteAudit.maxAbsoluteError.load(std::memory_order_relaxed),
		matteAudit.maxRelativeError.load(std::memory_order_relaxed));
	const auto &cameraAudit = mnee15rbCameraTransmissionAudit;
	fprintf(f, "phase15rb MNEE_MESH_FILM_THROUGH_GLASS_CAMERA_TRANSMISSION_SUMMARY "
		"path=CAMERA_TO_RECEIVER reference=DOUBLE_DIELECTRIC_FRESNEL "
		"comparedPaths=%llu comparedLanes=%llu skippedPaths=%llu maxRelativeError=%.9g\n",
		cameraAudit.comparedPaths.load(std::memory_order_relaxed),
		cameraAudit.comparedLanes.load(std::memory_order_relaxed),
		cameraAudit.skippedPaths.load(std::memory_order_relaxed),
		cameraAudit.maxRelativeError.load(std::memory_order_relaxed));
	// 15rf BEGIN dispersive camera summary
	const auto &cameraDispersion = mnee15rfCameraTransmissionAudit;
	const auto &cameraPdf = mnee15rfCameraPdfAudit;
	fprintf(f, "phase15rf MNEE_MESH_DISPERSIVE_CAMERA_SUMMARY added=%llu cieAfterSnapshot=%llu "
		"cameraCompared=%llu cameraLanes=%llu cameraSkipped=%llu maxCameraTransmissionRelativeError=%.9g "
		"pdfCompared=%llu pdfInvalid=%llu nonUnitRR=%llu maxNativePdfRelativeError=%.9g "
		"maxMeshPdfRelativeError=%.9g maxNativeWeightAbsoluteError=%.9g reconstruction=HERO_ONLY\n",
		mnee15rfCameraAdded.load(std::memory_order_relaxed), mnee15rfCameraCieAfterSnapshot.load(std::memory_order_relaxed),
		cameraDispersion.comparedPaths.load(std::memory_order_relaxed),
		cameraDispersion.comparedLanes.load(std::memory_order_relaxed),
		cameraDispersion.skippedPaths.load(std::memory_order_relaxed),
		cameraDispersion.maxRelativeError.load(std::memory_order_relaxed),
		cameraPdf.compared.load(std::memory_order_relaxed), cameraPdf.invalid.load(std::memory_order_relaxed),
		cameraPdf.nonUnitRR.load(std::memory_order_relaxed), cameraPdf.maxNativeRelativeError.load(std::memory_order_relaxed),
		cameraPdf.maxMeshRelativeError.load(std::memory_order_relaxed),
		cameraPdf.maxNativeWeightError.load(std::memory_order_relaxed));
	// 15rf END dispersive camera summary
	// 15rg BEGIN dispersive Matte audit summary
	for (unsigned i = 0; i < mnee15rgDispersiveMatteAudits.size(); ++i) {
		const auto &audit = mnee15rgDispersiveMatteAudits[i];
		fprintf(f, "phase15rg MNEE_MESH_DISPERSIVE_MATTE_SUMMARY path=%s added=%llu "
			"comparedPaths=%llu comparedLanes=%llu skippedPaths=%llu maxAbsoluteError=%.9g maxRelativeError=%.9g\n",
			i == 0 ? "PRIMARY" : "THROUGH_GLASS", audit.added.load(std::memory_order_relaxed),
			audit.replay.comparedPaths.load(std::memory_order_relaxed),
			audit.replay.comparedLanes.load(std::memory_order_relaxed),
			audit.replay.skippedPaths.load(std::memory_order_relaxed),
			audit.replay.maxAbsoluteError.load(std::memory_order_relaxed),
			audit.replay.maxRelativeError.load(std::memory_order_relaxed));
	}
	// 15rg END dispersive Matte audit summary
	LogMNEE15rbNativeMeshFallbacks(f, "phase15rb MNEE_MESH_FILM_THROUGH_GLASS", mnee15rbNativeMeshFallbacks);
	// 15re BEGIN dispersive fallback output
	LogMNEE15rbNativeMeshFallbacks(f, "phase15re MNEE_MESH_DISPERSION_MIS", mnee15reNativeMeshFallbacks);
	// 15re END dispersive fallback output
	if (!hybridBackForwardEnable) {
		const auto *subRegion = film.GetSubRegion();
		const auto logLinearRegion = [&](const char *name, const double minX, const double maxX,
				const double minY, const double maxY) {
			const unsigned x0 = std::max(subRegion[0], static_cast<unsigned>(std::ceil(minX * film.GetWidth() - .5)));
			const unsigned x1 = std::min(subRegion[1] + 1u, static_cast<unsigned>(std::ceil(maxX * film.GetWidth() - .5)));
			const unsigned y0 = std::max(subRegion[2], static_cast<unsigned>(std::ceil(minY * film.GetHeight() - .5)));
			const unsigned y1 = std::min(subRegion[3] + 1u, static_cast<unsigned>(std::ceil(maxY * film.GetHeight() - .5)));
			unsigned pixels = 0, invalid = 0;
			std::array<double, 3> sumRgb{};
			double sumY = 0., sumY2 = 0., peakY = -std::numeric_limits<double>::infinity();
			for (unsigned y = y0; y < y1; ++y) {
				for (unsigned x = x0; x < x1; ++x) {
					if (!film.HasSamples(true, false, x, y))
						continue;
					Spectrum pixel;
					film.GetPixelFromMergedSampleBuffers(true, false, nullptr, 0., x, y, pixel.c);
					const double luminance = pixel.Y();
					if (pixel.IsNaN() || pixel.IsInf() || !std::isfinite(luminance)) {
						++invalid;
						continue;
					}
					++pixels;
					for (unsigned channel = 0; channel < sumRgb.size(); ++channel)
						sumRgb[channel] += pixel.c[channel];
					sumY += luminance;
					sumY2 += luminance * luminance;
					peakY = std::max(peakY, luminance);
				}
			}
			const double meanY = pixels ? sumY / pixels : 0.;
			const double pixelStdDevY = pixels ? std::sqrt(std::max(0., sumY2 / pixels - meanY * meanY)) : 0.;
			const double invPixels = pixels ? 1. / pixels : 0.;
			fprintf(f, "phase15rb MNEE_MESH_FILM_LINEAR region=%s pixels=%u invalid=%u "
				"meanY=%.12g pixelStdDevY=%.12g maxY=%.12g meanRgb=(%.12g,%.12g,%.12g)\n",
				name, pixels, invalid, meanY, pixelStdDevY, pixels ? peakY : 0.,
				sumRgb[0] * invPixels, sumRgb[1] * invPixels, sumRgb[2] * invPixels);
		};
		for (const auto &region : mnee15rbFilmRegions)
			logLinearRegion(region.name, region.minX, region.maxX, region.minY, region.maxY);
		// Floor seen through the plate in the side-view reference camera.
		logLinearRegion("throughGlass", .467, .497, .425, .438);
	}
	const Spectrum filmWhite = MLHeroPathXYZD65ToFilmRGB(.3127f / .329f, 1.f, .3583f / .329f);
	const Spectrum filmRed = MLHeroPathXYZD65ToFilmRGB(.4123908f, .2126390f, .0193308f);
	fprintf(f, "phase15rb MNEE_FILM_COLORSPACE space=LINEAR_REC709_D65 whiteRGB=(%.9g,%.9g,%.9g) redRGB=(%.9g,%.9g,%.9g)\n",
		filmWhite.c[0], filmWhite.c[1], filmWhite.c[2], filmRed.c[0], filmRed.c[1], filmRed.c[2]);
	for (const auto &band : mnee15rbGlassColorBands) {
		const unsigned count = band.count.load(std::memory_order_relaxed);
		for (unsigned j = 0; j < count; ++j) {
			const auto &probe = band.probes[j];
			const unsigned bandIndex = MNEE15rbSpectralBandIndex(probe.wavelength);
			const char *const tintClass = probe.tintedInterfaces ? "tinted" : "neutral";
			double tintProduct = 1., transportProduct = 1., eventMassProduct = 1.;
			for (unsigned k = 0; k < probe.vertexCount; ++k) {
				const auto &glass = probe.interfaces[k];
				tintProduct *= probe.tintAtLambda[k];
				transportProduct *= glass.transportFactor;
				eventMassProduct *= glass.nativeEventMass;
				fprintf(f, "phase15rb MNEE_GLASS_COLOR_INTERFACE glassVertices=%u tintClass=%s band=%u sample=%u interfaceFromEye=%u wavelengthNm=%.9g tintRgb=(%.9g,%.9g,%.9g) tintAtLambda=%.9g fresnelR=%.9g materialTransport=%.9g nativeTransmitMass=%.9g\n",
					probe.vertexCount, tintClass, bandIndex, j, k + 1u, probe.wavelength,
					glass.tint.c[0], glass.tint.c[1], glass.tint.c[2],
					probe.tintAtLambda[k], glass.fresnel, glass.transportFactor, glass.nativeEventMass);
			}
			fprintf(f, "phase15rb MNEE_GLASS_COLOR_CHAIN glassVertices=%u tintClass=%s tintedInterfaces=%u band=%u sample=%u wavelengthNm=%.9g tintProduct=%.12g materialTransportProduct=%.12g nativeTransmitMassProduct=%.12g tintedMaterialProduct=%.12g activeGlassRgb=(%.9g,%.9g,%.9g) diagnosticOnly=1\n",
				probe.vertexCount, tintClass, probe.tintedInterfaces, bandIndex, j, probe.wavelength,
				tintProduct, transportProduct, eventMassProduct, tintProduct * transportProduct,
				probe.activeGlassRgb.c[0], probe.activeGlassRgb.c[1], probe.activeGlassRgb.c[2]);
		}
	}
	for (unsigned i = 0; i < mnee15rbSpectralBands.size(); ++i) {
		const auto &band = mnee15rbSpectralBands[i];
		const unsigned count = band.count.load(std::memory_order_relaxed);
		for (unsigned j = 0; j < count; ++j) {
			const auto &probe = band.probes[j];
			fprintf(f, "phase15rb MNEE_SPECTRAL_FILM_PROBE band=%u sample=%u wavelengthNm=%.9g sampleWeight=%.9g lightRgb=(%.9g,%.9g,%.9g) lightAtLambda=%.9g throughput=%.9g receiver=%.9g receiverChromatic=%u receiverRgb=(%.9g,%.9g,%.9g) receiverFitError=%.9g glass=%.9g tintedInterfaces=%u estimator=%.9g laneValue=%.9g legacyPreFilmRgb=(%.9g,%.9g,%.9g) cieLane0Rgb=(%.9g,%.9g,%.9g) spectralApplied=1\n",
				i, j, probe.wavelength, probe.sampleWeight,
				probe.lightRgb.c[0], probe.lightRgb.c[1], probe.lightRgb.c[2], probe.lightAtLambda,
				probe.throughput, probe.receiver, static_cast<unsigned>(probe.receiverChromatic),
				probe.receiverRgb.c[0], probe.receiverRgb.c[1], probe.receiverRgb.c[2], probe.receiverFitError,
				probe.glass, probe.tintedInterfaces, probe.estimator, probe.laneValue,
				probe.legacyPreFilmRgb.c[0], probe.legacyPreFilmRgb.c[1], probe.legacyPreFilmRgb.c[2],
				probe.cieLane0Rgb.c[0], probe.cieLane0Rgb.c[1], probe.cieLane0Rgb.c[2]);
		}
	}
	const bool mneeEyeEnabled = mlHeroMNEEEye15rb && !hybridBackForwardEnable && !photonGICache;
	// 15ta BEGIN log isolated Metal2 proposal coverage
	if (mlHeroSMSReflection15td && maxPathDepth.glossyDepth > 1u && scene.GetLightSources().GetLightTypeCount(TYPE_POINT))
		fprintf(f, "phase15ta SMS_METAL_REFLECTION measure=RECEIVER_SOLID_ANGLE seeds=%llu solved=%llu added=%llu nativeWeighted=%llu\n",
			smsMetalSeeds15ta.load(), smsMetalSolved15ta.load(), smsMetalAdded15ta.load(), smsMetalNative15ta.load());
	// 15tb BEGIN report the isolated Metal2 estimator with its production MIS weights
	if (mlHeroSMSFilm15rn && mlHeroSMSReflection15td && !hybridBackForwardEnable && !photonGICache &&
			(scene.GetLightSources().GetLightTypeCount(TYPE_POINT) ||
			 scene.GetLightSources().GetLightTypeCount(TYPE_SPHERE)))
		fprintf(f, "phase15tb SMS_METAL_FILM mode=ISOLATED mis=PRODUCTION added=%llu\n",
			smsMetalAdded15ta.load() + smsMetalSphereAdded15tc.load());
	// 15tb END report the isolated Metal2 estimator with its production MIS weights
	if (mlHeroSMSReflection15td && maxPathDepth.glossyDepth > 1u && scene.GetLightSources().GetLightTypeCount(TYPE_SPHERE))
		fprintf(f, "phase15tc SMS_METAL_SPHERE measure=RECEIVER_SOLID_ANGLE_TIMES_EMITTER_AREA seeds=%llu solved=%llu added=%llu nativeWeighted=%llu\n",
			smsMetalSphereSeeds15tc.load(), smsMetalSphereSolved15tc.load(),
			smsMetalSphereAdded15tc.load(), smsMetalSphereNative15tc.load());
	// 15ta END log isolated Metal2 proposal coverage
	if (mlHeroSMSReflection15td && maxPathDepth.specularDepth > 1u &&
			(scene.GetLightSources().GetLightTypeCount(TYPE_POINT) ||
			 scene.GetLightSources().GetLightTypeCount(TYPE_SPHERE)))
		fprintf(f, "phase15td SMS_GLASS_REFLECTION mode=%s pointAdded=%llu sphereAdded=%llu\n",
			mlHeroSMSFilm15rn ? "ISOLATED" : "COMBINED",
			smsGlassReflectPoint15td.load(), smsGlassReflectSphere15td.load());
    if (!smsGlassSideBoxes15th.empty())
        fprintf(f, "phase15th SMS_GLASS_SIDE boxes=%zu directAdded=%llu throughGlassAdded=%llu "
            "directNativeOwned=%llu throughGlassNativeOwned=%llu chain=TRT\n",
            smsGlassSideBoxes15th.size(), smsGlassSide15th.added[0].load(), smsGlassSide15th.added[1].load(),
            smsGlassSide15th.nativeTaken[0].load(), smsGlassSide15th.nativeTaken[1].load());
    if (!smsGlassSideBoxes15th.empty() &&
            (scene.GetLightSources().GetLightTypeCount(TYPE_SPHERE) || scene.GetLightSources().GetLightTypeCount(TYPE_MAPSPHERE)))
        fprintf(f, "phase15ti SMS_GLASS_SIDE_SPHERE directAdded=%llu throughGlassAdded=%llu "
            "measure=EMITTER_AREA chain=TRT\n",
            smsGlassSideSphereAdded15ti[0].load(), smsGlassSideSphereAdded15ti[1].load());
    if (mlHeroSMSCombined15rq) {
        const auto &boxes = smsGlassSideBoxes15th;
        size_t meshes = boxes.empty() ? 0u : 1u;
        for (size_t i = 1u; i < boxes.size(); ++i)
            meshes += boxes[i - 1].meshIndex != boxes[i].meshIndex;
        fprintf(f, "phase15tk SMS_GLASS_COMPONENTS recognizedPanes=%zu sourceMeshes=%zu\n",
            boxes.size(), meshes);
    }
    // 15tp BEGIN report the first failed condition for the direct TT solver.
    if (mlHeroSMSParallelTT15to) {
        fprintf(f, "phase15to SMS_PARALLEL_TT certifiedPanes=%zu added=%llu\n",
            smsParallelStack15to.slabs.size(), smsExactTTAdded15to.load());
        const auto &check = smsParallelStack15to.certification;
        const char *name = check.mesh >= 0 ? scene.GetObjects().GetSceneObject(check.mesh).GetName().c_str() : "-";
        fprintf(f, "phase15tp SMS_PARALLEL_TT_CERTIFICATION reason=%s mesh=%d object=\"%s\" triangle=%d "
            "observed=%zu expected=%zu localFrame=%u\n", check.reason, check.mesh, name, check.triangle,
            check.observed, check.expected, smsParallelStack15to.localFrame ? 1u : 0u);
    }
    // 15tp END
    if (mlHeroSMSCombined15rq)
        fprintf(f, "phase15tj SMS_STACK_AND_STARTS directAdded=%llu throughGlassAdded=%llu "
            "longestLight=%u startAttempts=%u evaluatedStarts=%llu lengthLimit=PATH_DEPTH\n",
            smsGlassStackAdded15tj[0].load(), smsGlassStackAdded15tj[1].load(), smsGlassStackLongest15tj.load(),
            mlHeroSMSStartAttempts15tj, smsStartAttempts15tj.load());
	// 15sz BEGIN report Sun contributions separately by mode
	if (scene.GetLightSources().GetLightTypeCount(TYPE_SUN) > 0u)
		fprintf(f, "phase15sz SUN_CAUSTICS mode=%s measure=SOLID_ANGLE added=%llu nativeWeighted=%llu "
			"longestCamera=%u longestLight=%u\n",
			mlHeroSMSCombined15rq && !hybridBackForwardEnable && !photonGICache ? "SMS" :
				(mneeEyeEnabled && !mlHeroSMSFilm15rn && mlHeroWavelengthCount > 1u &&
					rrDepth > 1u && maxPathDepth.diffuseDepth > 1u ? "MNEE" : "OFF"),
			sunCausticsAdded15sz.load(), sunNativeWeighted15sz.load(),
			sunLongestCamera15sz.load(), sunLongestLight15sz.load());
	// 15sz END report Sun contributions separately by mode
	if (mneeEyeEnabled) {
		for (const auto &region : mnee15rbFilmRegions) {
			const auto samples = region.cameraSamples.load(std::memory_order_relaxed);
			const auto attempts = region.solverAttempts.load(std::memory_order_relaxed);
			const auto converged = region.converged.load(std::memory_order_relaxed);
			const auto noProgress = region.noProgress.load(std::memory_order_relaxed);
			const auto contributed = region.contributed.load(std::memory_order_relaxed);
			const double sum = region.mneeY.load(std::memory_order_relaxed);
			fprintf(f, "phase15rb MNEE_FILM_REGION name=%s bounds=(%.3f,%.3f,%.3f,%.3f) cameraSamples=%llu attempts=%llu converged=%llu noProgress=%llu contributed=%llu linearYSum=%.12g linearYPerCameraSample=%.12g linearYPerContribution=%.12g\n",
				region.name, region.minX, region.maxX, region.minY, region.maxY,
				samples, attempts, converged, noProgress, contributed, sum,
				samples ? sum / samples : 0., contributed ? sum / contributed : 0.);
			unsigned long long pairCount = 0;
			double pairedRgbY = 0., pairedSpectralY = 0.;
			for (unsigned bandIndex = 0; bandIndex < region.pairedBands.size(); ++bandIndex) {
				const auto &band = region.pairedBands[bandIndex];
				const auto count = band.samples.load(std::memory_order_relaxed);
				const double rgbY = band.rgbY.load(std::memory_order_relaxed);
				const double spectralY = band.spectralY.load(std::memory_order_relaxed);
				pairCount += count;
				pairedRgbY += rgbY;
				pairedSpectralY += spectralY;
				fprintf(f, "phase15rb MNEE_SPECTRAL_FILM_PAIR_BAND region=%s band=%u samples=%llu rgbYSum=%.12g spectralYSum=%.12g\n",
					region.name, bandIndex, count, rgbY, spectralY);
			}
			fprintf(f, "phase15rb MNEE_SPECTRAL_FILM_PAIR region=%s paired=%llu rgbOnly=%llu rgbYSum=%.12g spectralYSum=%.12g spectralOverRgb=%.12g\n",
				region.name, pairCount, contributed - pairCount, pairedRgbY, pairedSpectralY,
				pairedRgbY > 0. ? pairedSpectralY / pairedRgbY : 0.);
			unsigned long long fallbackCount = 0;
			for (unsigned outcome = 1; outcome < region.spectralOutcomes.size(); ++outcome) {
				const auto count = region.spectralOutcomes[outcome].load(std::memory_order_relaxed);
				fallbackCount += count;
				fprintf(f, "phase15rb MNEE_SPECTRAL_FALLBACK region=%s reason=%s count=%llu\n",
					region.name, mnee15rbSpectralOutcomeNames[outcome], count);
			}
			const auto appliedCount = region.spectralOutcomes[MNEE_SPECTRAL_APPLIED].load(std::memory_order_relaxed);
			fprintf(f, "phase15rb MNEE_SPECTRAL_GLASS_APPLIED region=%s tinted=%llu totalApplied=%llu\n",
				region.name, region.tintedGlassApplied.load(std::memory_order_relaxed), appliedCount);
			const auto before = region.indirectReflectionBeforeSnapshot.load(std::memory_order_relaxed);
			const auto after = region.indirectReflectionAfterSnapshot.load(std::memory_order_relaxed);
			fprintf(f, "phase15rb MNEE_SPECTRAL_INDIRECT_APPLIED region=%s depth=2 event=SPECULAR_REFLECT beforeSnapshot=%llu afterSnapshot=%llu totalApplied=%llu\n",
				region.name, before, after, appliedCount);
			fprintf(f, "phase15rb MNEE_SPECTRAL_DEEP_APPLIED region=%s minDepth=4 source=collapsedContinuation reflected=%llu transmitted=%llu\n",
				region.name, region.indirectDeepCollapsedReflect.load(std::memory_order_relaxed),
				region.indirectDeepCollapsedTransmit.load(std::memory_order_relaxed));
			fprintf(f, "phase15rb MNEE_SPECTRAL_DEEP_APPLIED region=%s minDepth=4 source=packetContinuation reflected=%llu transmitted=0\n",
				region.name, region.indirectDeepPacketReflect.load(std::memory_order_relaxed));
			fprintf(f, "phase15rb MNEE_SPECTRAL_FALLBACK_ACCOUNTING region=%s applied=%llu fallback=%llu contributed=%llu accountingPass=%u\n",
				region.name, appliedCount, fallbackCount, contributed,
				static_cast<unsigned>(appliedCount == pairCount && appliedCount + fallbackCount == contributed));
			unsigned long long indirectCount = 0;
			for (unsigned depth = 0; depth < region.indirectPrefixes.size(); ++depth) {
				const auto &entries = region.indirectPrefixes[depth];
				for (unsigned source = 0; source < entries.size(); ++source) {
					const auto &entry = entries[source];
					const auto count = entry.samples.load(std::memory_order_relaxed);
					if (!count)
						continue;
					indirectCount += count;
					const auto scalar = entry.scalarLane0.load(std::memory_order_relaxed);
					fprintf(f, "phase15rb MNEE_INDIRECT_PREFIX region=%s depth=%u depthOrMore=%u source=%s count=%llu lastReflect=%llu lastTransmit=%llu lastSpecular=%llu lastGlossy=%llu lastDiffuse=%llu nearlySpecularPrefix=%llu transmittedPrefix=%llu scalarLane0=%llu meanScalarLane0=%.12g matteWithNeutralGlass=%llu bothSupported=%llu legacyYSum=%.12g\n",
						region.name, depth + 1u, static_cast<unsigned>(depth + 1u == MNEE15rbIndirectDepthBins),
						mnee15rbPrefixSourceNames[source], count, entry.lastReflect.load(std::memory_order_relaxed),
						entry.lastTransmit.load(std::memory_order_relaxed), entry.lastSpecular.load(std::memory_order_relaxed),
						entry.lastGlossy.load(std::memory_order_relaxed), entry.lastDiffuse.load(std::memory_order_relaxed),
						entry.nearlySpecularPrefix.load(std::memory_order_relaxed),
						entry.transmittedPrefix.load(std::memory_order_relaxed),
						scalar, scalar ? entry.lane0Sum.load(std::memory_order_relaxed) / scalar : 0.,
						entry.matteWithNeutralGlass.load(std::memory_order_relaxed),
						entry.bothSupported.load(std::memory_order_relaxed), entry.legacyYSum.load(std::memory_order_relaxed));
				}
			}
			const auto indirectFallback = region.spectralOutcomes[MNEE_SPECTRAL_INDIRECT].load(std::memory_order_relaxed);
			fprintf(f, "phase15rb MNEE_INDIRECT_PREFIX_ACCOUNTING region=%s classified=%llu indirectFallback=%llu accountingPass=%u\n",
				region.name, indirectCount, indirectFallback, static_cast<unsigned>(indirectCount == indirectFallback));
			for (unsigned pathClass = 0; pathClass < region.splitProbePools.size(); ++pathClass) {
				const auto &pool = region.splitProbePools[pathClass];
				const unsigned splitCount = pool.tickets.load(std::memory_order_relaxed);
				for (unsigned j = 0; j < splitCount; ++j) {
					const auto &probe = pool.probes[j];
					fprintf(f, "phase15rb MNEE_POST_SNAPSHOT_FILM region=%s pathClass=%s sample=%u group=%u completed=%u contributions=%u mneeRgb=(%.9g,%.9g,%.9g) observedDelta=(%.12g,%.12g,%.12g) finalRgb=(%.9g,%.9g,%.9g) legacyTint=(%.9g,%.9g,%.9g) maxCieInsertError=%.12g maxPreservedError=%.12g tintDifference=%.12g\n",
						region.name, mnee15rbSplitPathNames[pathClass], j, probe.lightGroup,
						static_cast<unsigned>(probe.completed), probe.contributions,
						probe.mneeRgb.c[0], probe.mneeRgb.c[1], probe.mneeRgb.c[2],
						probe.observedDelta[0], probe.observedDelta[1], probe.observedDelta[2],
						probe.finalRgb.c[0], probe.finalRgb.c[1], probe.finalRgb.c[2],
						probe.legacyColor.c[0], probe.legacyColor.c[1], probe.legacyColor.c[2],
						probe.maxCieInsertError, probe.maxPreservedError, probe.tintDifference);
				}
			}
			const unsigned recorded = std::min(region.noProgressAudit.tickets.load(std::memory_order_relaxed),
				mnee15rb::NewtonNoProgressAudit::budget);
			for (unsigned i = 0; i < recorded; ++i) {
				const auto &sample = region.noProgressAudit.samples[i];
				fprintf(f, "phase15rb MNEE_NEWTON_SMALL_STEP region=%s sample=%u vertices=%u iteration=%u firstSmallInterface=%u projected=%u failedProjectionInterface=%u projectionOutcome=%u transmissionValid=%u residualValid=%u accepted=%u wavelengthNm=%.9g beta=%.9g initialResidual=%.9g residualBefore=%.9g residualAfter=%.9g receiver=(%.9g,%.9g,%.9g) light=(%.9g,%.9g,%.9g)\n",
					region.name, i, sample.vertexCount, sample.iteration, sample.firstSmallInterface,
					sample.projected, sample.failedProjectionInterface, static_cast<unsigned>(sample.projectionOutcome),
					static_cast<unsigned>(sample.transmissionValid), static_cast<unsigned>(sample.residualValid),
					static_cast<unsigned>(sample.accepted),
					sample.wavelength, sample.beta, sample.initialResidual, sample.residualBefore, sample.residualAfter,
					sample.receiver.x, sample.receiver.y, sample.receiver.z, sample.light.x, sample.light.y, sample.light.z);
				for (unsigned j = 0; j < sample.projected; ++j)
					fprintf(f, "phase15rb MNEE_NEWTON_INTERFACE region=%s sample=%u interface=%u projectedDistance=%.9g\n",
						region.name, i, j + 1u, sample.projectedDistance[j]);
				fprintf(f, "phase15rb MNEE_NEWTON_RESIDUAL_HISTORY region=%s sample=%u residuals=", region.name, i);
				for (unsigned j = 0; j < sample.iteration; ++j)
					fprintf(f, "%s%.9g", j ? "," : "", sample.residualHistory[j]);
				fprintf(f, "\n");
			}
		}
	}
	fprintf(f, "phase15rb HYBRID_MNEE_AUDIT_CONFIG enabled=%u\n",
		static_cast<unsigned>(mlHeroMNEEHybridAudit15rb && hybridBackForwardEnable && !photonGICache));
	fprintf(f, "phase15rb COVERAGE_CONFIG revision=r22 hybridLightTracing=%u mneeEyeEnabled=%u photonGI=%u replayBudgetPerLength=%u replayMode=NATIVE_GLASS_FORCED_TRANSMISSION mneeGlassWeight=PHYSICAL_TRANSPORT\n",
		static_cast<unsigned>(hybridBackForwardEnable),
		static_cast<unsigned>(mneeEyeEnabled),
		static_cast<unsigned>(bool(photonGICache)), mnee15rb::LT_REPLAY_BUDGET);
	for (unsigned i = 0; i < mnee15rbCoverage.size(); ++i) {
		const auto &counts = mnee15rbCoverage[i];
		const auto eyePrimary = counts.eyePrimary.load(std::memory_order_relaxed);
		const auto eyeSpecular = counts.eyeNearlySpecularPrefix.load(std::memory_order_relaxed);
		const auto eyeOther = counts.eyeOtherPrefix.load(std::memory_order_relaxed);
		const auto lightAttempts = counts.lightReceiverAttempts.load(std::memory_order_relaxed);
		const auto lightConnected = counts.lightCameraConnections.load(std::memory_order_relaxed);
		const auto eyeContributed = mnee15rbEstimatorAudit[i].contributed.load(std::memory_order_relaxed);
		const auto hybridEyeCandidates = counts.hybridEyeCandidates.load(std::memory_order_relaxed);
		fprintf(f, "phase15rb COVERAGE_SUMMARY glassVertices=%u eyePrimary=%llu eyeNearlySpecularPrefix=%llu eyeOtherPrefix=%llu eyeContributed=%llu lightReceiverAttempts=%llu lightCameraConnections=%llu accountingPass=%u\n",
			i + 1u, eyePrimary, eyeSpecular, eyeOther, eyeContributed, lightAttempts, lightConnected,
			static_cast<unsigned>(eyePrimary + eyeSpecular + eyeOther == eyeContributed &&
				lightConnected <= lightAttempts));
		unsigned long long supportTotal = 0;
		for (unsigned outcome = 0; outcome < counts.ltSupport.size(); ++outcome) {
			const auto count = counts.ltSupport[outcome].load(std::memory_order_relaxed);
			supportTotal += count;
			fprintf(f, "phase15rb LT_SUPPORT_SUMMARY glassVertices=%u outcome=%s count=%llu\n",
				i + 1u, mnee15rbLTSupportNames[outcome], count);
		}
		fprintf(f, "phase15rb LT_SUPPORT_ACCOUNTING glassVertices=%u checked=%llu eyeContributed=%llu hybridEyeCandidates=%llu accountingPass=%u\n",
			i + 1u, supportTotal, eyeContributed, hybridEyeCandidates,
			static_cast<unsigned>(supportTotal == eyeContributed + hybridEyeCandidates));
		auto &replay = mnee15rb::ltReplayCounters[i];
		const auto started = replay.started.load(std::memory_order_relaxed);
		const auto eligible = counts.ltSupport[static_cast<unsigned>(MNEE15rbLTSupport::Candidate)]
			.load(std::memory_order_relaxed);
		unsigned completed = 0;
		for (unsigned outcome = 0; outcome < replay.outcomes.size(); ++outcome) {
			const auto count = replay.outcomes[outcome].load(std::memory_order_relaxed);
			completed += count;
			if (count)
				fprintf(f, "phase15rb LT_REPLAY_SUMMARY glassVertices=%u outcome=%s count=%u\n",
					i + 1u, mnee15rb::LT_REPLAY_NAMES[outcome], count);
		}
		fprintf(f, "phase15rb LT_REPLAY_ACCOUNTING glassVertices=%u eligible=%llu replayed=%u completed=%u accountingPass=%u\n",
			i + 1u, eligible, started, completed,
			static_cast<unsigned>(started == completed && started <= eligible &&
				started <= mnee15rb::LT_REPLAY_BUDGET));
		const auto matched = replay.outcomes[mnee15rb::LT_REPLAY_MATCH].load(std::memory_order_relaxed);
		std::lock_guard<std::mutex> pdfLock(replay.pdfMutex);
		fprintf(f, "phase15rb LT_REPLAY_PDF_ACCOUNTING glassVertices=%u matched=%u valid=%u zeroEmitPick=%u invalid=%u accountingPass=%u\n",
			i + 1u, matched, replay.pdfValid, replay.pdfZeroEmitPick, replay.pdfInvalid,
			static_cast<unsigned>(matched == replay.pdfValid + replay.pdfZeroEmitPick + replay.pdfInvalid));
		const unsigned jacStarted = replay.jacobianStarted.load(std::memory_order_relaxed);
		const unsigned slabSamples = std::min(replay.slabReferenceTickets.load(std::memory_order_relaxed),
			mnee15rb::LTReplayCounters::slabReferenceBudget);
		double slabMaxRelativeError = 0.;
		for (unsigned j = 0; j < slabSamples; ++j) {
			const auto &sample = replay.slabReferences[j];
			const double relativeError = (sample.measured - sample.analytic) / sample.analytic;
			slabMaxRelativeError = std::max(slabMaxRelativeError, std::abs(relativeError));
			fprintf(f, "phase15rb LT_SLAB_REFERENCE glassVertices=%u sample=%u wavelengthNm=%.9g exteriorDepth=%.12g glassDepth=%.12g relativeIor=%.12g cosIncident=%.12g measured=%.12g analytic=%.12g relativeError=%.12g light=(%.9g,%.9g,%.9g) receiver=(%.9g,%.9g,%.9g)\n",
				i + 1u, j, sample.wavelength, sample.airDepth, sample.glassDepth, sample.relativeIor,
				sample.cosIncident, sample.measured, sample.analytic, relativeError,
				sample.light.x, sample.light.y, sample.light.z, sample.receiver.x, sample.receiver.y, sample.receiver.z);
			for (unsigned level = 0; level < sample.floatSweep.size(); ++level) {
				const auto &replayValue = sample.floatSweep[level];
				const double doubleValue = sample.doubleSweep[level];
				const double step = .5 * mnee15rb::LTSlabReference::sweepScales[level] *
					mnee15rb::LT_JACOBIAN_STEP;
				const bool replayValid = replayValue.status == mnee15rb::LT_JACOBIAN_OK;
				fprintf(f, "phase15rb LT_SLAB_STEP_SWEEP sample=%u step=%.9g floatStatus=%s floatArea=%.12g floatRelativeError=%.12g doubleArea=%.12g doubleRelativeError=%.12g\n",
					j, step, mnee15rb::LT_JACOBIAN_NAMES[replayValue.status],
					replayValid ? replayValue.areaPerSolidAngle : NAN,
					replayValid ? (replayValue.areaPerSolidAngle - sample.analytic) / sample.analytic : NAN,
					doubleValue, (doubleValue - sample.analytic) / sample.analytic);
			}
			for (unsigned k = 0; k < sample.interfaceOptics.size(); ++k) {
				const auto &optics = sample.interfaceOptics[k];
				fprintf(f, "phase15rb LT_SLAB_INTERFACE_OPTICS sample=%u segmentFromLight=%u wavelengthNm=%.9g valid=%u cosIncident=%.9g fresnelAnalytic=%.12g fresnelHelper=%.9g transmittanceAnalytic=%.12g lightTransportAnalytic=%.12g lightTransportHelper=%.9g helperReflectMass=%.9g helperTransmitMass=%.9g nativeTransmitMass=%.9g\n",
					j, k + 1u, sample.wavelength, static_cast<unsigned>(optics.valid), optics.incidentCos,
					optics.analyticR, optics.helperR, 1. - optics.analyticR,
					optics.analyticLightTransport, optics.helperLightTransport, optics.helperReflectMass,
					optics.helperTransmitMass, optics.nativeTransmitMass);
				fprintf(f, "phase15rb LT_SLAB_NATIVE_RECIPROCITY sample=%u segmentFromLight=%u wavelengthNm=%.9g valid=%u forwardReflectMass=%.9g forwardTransmitMass=%.9g reverseReflectMass=%.9g reverseTransmitMass=%.9g reverseReflectY=%.9g reverseTransmitY=%.9g analyticReflectance=%.12g analyticEyeTransport=%.12g reciprocalDirectionError=%.9g\n",
					j, k + 1u, sample.wavelength, static_cast<unsigned>(optics.nativeReverseValid),
					optics.nativeForwardReflectMass, optics.nativeTransmitMass,
					optics.nativeReverseReflectMass, optics.nativeReverseTransmitMass,
					optics.nativeReverseReflectY, optics.nativeReverseTransmitY,
					optics.analyticR, optics.analyticEyeTransport, optics.reciprocalDirectionError);
			}
			const double lightLaunchChain = sample.emitPickMass * sample.emitPositionPdfA *
				sample.emitDirectionPdfW * sample.lightChainMass;
			const double mneeConditional = sample.mneePickMass * sample.mneeEndpointPdfGivenLightA *
				sample.mneeSelectionMass;
			if (sample.interfaceOptics[0].valid && sample.interfaceOptics[1].valid &&
					mneeConditional > 0. && sample.eyeGeometry > 0. && sample.cosIncident > 0. &&
					MLHeroPathIsScalarSpectrum15ev(sample.eyeReceiverRgb)) {
				double tintAtLambda = 1., analyticTransmission = 1., materialTransport = 1., eventMass = 1.;
				for (unsigned k = 0; k < sample.eyeGlassInterfaces.size(); ++k) {
					const auto &side = sample.eyeGlassInterfaces[k];
					tintAtLambda *= MLHeroPathKdReflectance15fx(side.tint, sample.wavelength);
					// Both exterior media match. The two radiance eta^2
					// factors cancel for the complete slab transmission.
					analyticTransmission *= 1. - sample.interfaceOptics[k].analyticR;
					materialTransport *= side.transportFactor;
					eventMass *= side.nativeEventMass;
				}
				// Project emitter area onto the slab plane along the exterior ray,
				// then invert the analytic solid-angle-to-plane-area Jacobian.
				const double analyticGeometry = sample.solvedEmissionCos / (sample.cosIncident * sample.analytic);
				const double lightAtLambda = MLHeroPathRGBIllumSample15ev(sample.eyeLightRgb, sample.wavelength);
				const double receiverAtLambda = sample.eyeReceiverRgb.c[0];
				const double common = lightAtLambda * receiverAtLambda * tintAtLambda;
				const double eventMassModelLane0 = common * eventMass * sample.eyeEstimatorFactor;
				const double materialModelLane0 = common * materialTransport * sample.eyeEstimatorFactor;
				const double analyticLane0 = common * analyticTransmission * analyticGeometry / mneeConditional;
				fprintf(f, "phase15rb MNEE_SLAB_CONTRIBUTION_REFERENCE sample=%u wavelengthNm=%.9g measuredGeometry=%.12g analyticGeometry=%.12g geometryRatio=%.12g tintAtLambda=%.12g materialTransport=%.12g analyticTransmission=%.12g eventMass=%.12g endpointPdfA=%.12g receiverAtLambda=%.12g lightAtLambda=%.12g eventMassModelLane0=%.12g materialModelLane0=%.12g analyticLane0=%.12g activeIncomingRgb=(%.9g,%.9g,%.9g) diagnosticOnly=1\n",
					j, sample.wavelength, sample.eyeGeometry, analyticGeometry, sample.eyeGeometry / analyticGeometry,
					tintAtLambda, materialTransport, analyticTransmission, eventMass, mneeConditional,
					receiverAtLambda, lightAtLambda, eventMassModelLane0, materialModelLane0, analyticLane0,
					sample.eyeIncomingRgb.c[0], sample.eyeIncomingRgb.c[1], sample.eyeIncomingRgb.c[2]);
			}
			fprintf(f, "phase15rb LT_SLAB_PATH_PDF_FACTORS sample=%u wavelengthNm=%.9g emitPickMass=%.12g emitPositionPdfA=%.12g emitDirectionPdfW=%.12g lightChainMass=%.12g lightEndpointPairPdfAA=%.12g lightEndpointPairAnalyticPdfAA=%.12g mneePickMass=%.12g mneeEndpointPdfGivenLightA=%.12g mneeSelectionMass=%.12g mneeEndpointGivenReceiverPdfA=%.12g cameraFactorIncluded=%u\n",
				j, sample.wavelength, sample.emitPickMass, sample.emitPositionPdfA,
				sample.emitDirectionPdfW, sample.lightChainMass, lightLaunchChain / sample.measured,
				lightLaunchChain / sample.analytic, sample.mneePickMass, sample.mneeEndpointPdfGivenLightA,
				sample.mneeSelectionMass, mneeConditional, static_cast<unsigned>(sample.cameraPdfA > 0.));
			if (sample.cameraPdfA > 0.)
				fprintf(f, "phase15rb LT_SLAB_CAMERA_PDF sample=%u model=PINHOLE_FULL_SCREEN cameraDistance=%.12g receiverCos=%.12g cameraPdfW=%.12g cameraPdfA=%.12g eyeEndpointPairPdfAA=%.12g lightEndpointPairPdfAA=%.12g\n",
					j, sample.cameraDistance, sample.cameraReceiverCos, sample.cameraPdfW,
					sample.cameraPdfA, sample.cameraPdfA * mneeConditional, lightLaunchChain / sample.measured);
		}
		if (i == 1u)
			fprintf(f, "phase15rb LT_SLAB_REFERENCE_SUMMARY samples=%u maxAbsoluteRelativeError=%.12g\n",
				slabSamples, slabMaxRelativeError);
		if (i + 1u == 2u * mnee15rb::LTThreeSlabReference::plateCount) {
			const unsigned samples = replay.threeSlabReferenceTickets.load(std::memory_order_relaxed);
			double maxJacobianError = 0., maxGeometryError = 0., maxTransportError = 0., maxContributionError = 0.;
			unsigned usableContributions = 0;
			for (unsigned j = 0; j < samples; ++j) {
				const auto &sample = replay.threeSlabReferences[j];
				double tint = 1., material = 1.;
				unsigned tintedInterfaces = 0;
				for (const auto &side : sample.eyeInterfaces) {
					tint *= MLHeroPathKdReflectance15fx(side.tint, sample.wavelength);
					material *= side.transportFactor;
					if (!MLHeroPathIsScalarSpectrum15ev(side.tint))
						++tintedInterfaces;
				}
				const double jacobianRatio = sample.measuredJacobian / sample.analyticJacobian;
				const double geometryRatio = sample.measuredGeometry / sample.analyticGeometry;
				const double transportRatio = material / sample.analyticTransmission;
				maxJacobianError = std::max(maxJacobianError, std::abs(jacobianRatio - 1.));
				maxGeometryError = std::max(maxGeometryError, std::abs(geometryRatio - 1.));
				maxTransportError = std::max(maxTransportError, std::abs(transportRatio - 1.));
				const bool neutralReceiver = MLHeroPathIsScalarSpectrum15ev(sample.receiverRgb);
				const double common = neutralReceiver ? tint * sample.receiverRgb.c[0] *
					MLHeroPathRGBIllumSample15ev(sample.lightRgb, sample.wavelength) / sample.endpointPdfA : 0.;
				const double measuredLane0 = common * sample.measuredGeometry * material;
				const double analyticLane0 = common * sample.analyticGeometry * sample.analyticTransmission;
				if (analyticLane0 > 0. && std::isfinite(measuredLane0) && std::isfinite(analyticLane0)) {
					++usableContributions;
					maxContributionError = std::max(maxContributionError,
						std::abs(measuredLane0 / analyticLane0 - 1.));
				}
				fprintf(f, "phase15rb MNEE_THREE_SLAB_REFERENCE sample=%u wavelengthNm=%.9g exteriorDepth=%.12g thickness=(%.12g,%.12g,%.12g) relativeIor=(%.12g,%.12g,%.12g) cosIncident=%.12g jacobianRatio=%.12g geometryRatio=%.12g materialTransport=%.12g analyticTransmission=%.12g transportRatio=%.12g tintedInterfaces=%u tintAtLambda=%.12g endpointPdfA=%.12g neutralReceiver=%u materialModelLane0=%.12g analyticLane0=%.12g diagnosticOnly=1\n",
					j, sample.wavelength, sample.exteriorDepth,
					sample.thickness[0], sample.thickness[1], sample.thickness[2],
					sample.relativeIor[0], sample.relativeIor[1], sample.relativeIor[2],
					sample.cosIncident, jacobianRatio, geometryRatio, material, sample.analyticTransmission,
					transportRatio, tintedInterfaces, tint, sample.endpointPdfA,
					static_cast<unsigned>(neutralReceiver), measuredLane0, analyticLane0);
			}
			fprintf(f, "phase15rb MNEE_THREE_SLAB_REFERENCE_SUMMARY samples=%u usableContributions=%u maxJacobianRelativeError=%.12g maxGeometryRelativeError=%.12g maxTransportRelativeError=%.12g maxContributionRelativeError=%.12g\n",
				samples, usableContributions, maxJacobianError, maxGeometryError, maxTransportError, maxContributionError);
		}
		unsigned jacCompleted = 0;
		for (unsigned outcome = 0; outcome < replay.jacobianOutcomes.size(); ++outcome) {
			const auto n = replay.jacobianOutcomes[outcome];
			jacCompleted += n;
			if (n)
				fprintf(f, "phase15rb LT_JACOBIAN_OUTCOME glassVertices=%u outcome=%s count=%u\n",
					i + 1u, mnee15rb::LT_JACOBIAN_NAMES[outcome], n);
		}
		unsigned probeFailures = 0;
		for (unsigned segment = 0; segment < replay.jacobianProbeFailures.size(); ++segment) {
			const auto &failures = replay.jacobianProbeFailures[segment];
			for (unsigned reason = 0; reason < failures.size(); ++reason) {
				const unsigned count = failures[reason];
				if (!count)
					continue;
				probeFailures += count;
				const char *name = reason == mnee15rb::LT_JACOBIAN_EMITTER_HEMISPHERE ?
					"emitterHemisphere" : mnee15rb::LT_REPLAY_NAMES[reason];
				fprintf(f, "phase15rb LT_JACOBIAN_PROBE_FAILURE glassVertices=%u segmentFromLight=%u reason=%s count=%u\n",
					i + 1u, segment, name, count);
			}
		}
		const unsigned expectedProbeFailures = replay.jacobianOutcomes[mnee15rb::LT_JACOBIAN_PROBE_FAILED];
		for (unsigned mode = 0; mode < replay.failureDetails.size(); ++mode) {
			for (unsigned reason = 0; reason < replay.failureDetails[mode].size(); ++reason) {
				const auto &details = replay.failureDetails[mode][reason];
				const unsigned n = replay.failureDetailTickets[mode][reason].load(std::memory_order_relaxed);
				for (unsigned slot = 0; slot < n && slot < details.size(); ++slot) {
					const auto &detail = details[slot];
					const auto &probe = detail.probe;
					fprintf(f, "phase15rb LT_JACOBIAN_FAILURE_DETAIL glassVertices=%u edgeRetry=%u reason=%s sample=%u wavelengthNm=%.9g segmentFromLight=%u step=%.9g direction=%u actualSurface=%u actualVolume=%u\n",
						i + 1u, mode, mnee15rb::LT_REPLAY_NAMES[reason], slot,
						detail.wavelength, detail.original.segmentFromLight, detail.original.failedStep,
						detail.original.failedDirection, static_cast<unsigned>(probe.hasFailedHit),
						static_cast<unsigned>(probe.failedVolume));
					const auto logHit = [f](const char *side, const HitPoint &hit,
							const int material, const std::array<float, 3> &ior) {
						fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_HIT side=%s object=%u triangle=%u material=%d intoObject=%u position=(%.9g,%.9g,%.9g) geometryN=(%.9g,%.9g,%.9g) shadeN=(%.9g,%.9g,%.9g) exteriorIorBase=%.9g interiorIorBase=%.9g cauchyB=%.9g\n",
							side, hit.objectID, hit.triangleIndex, material, static_cast<unsigned>(hit.intoObject),
							hit.p.x, hit.p.y, hit.p.z, hit.geometryN.x, hit.geometryN.y, hit.geometryN.z,
							hit.shadeN.x, hit.shadeN.y, hit.shadeN.z, ior[0], ior[1], ior[2]);
						if (hit.mesh) {
							const auto &triangle = hit.mesh->GetTriangles()[hit.triangleIndex];
							std::array<Point, 3> corners;
							for (unsigned j = 0; j < 3; ++j) {
								const auto point = corners[j] = hit.mesh->GetVertex(hit.localToWorld, triangle.v[j]);
								fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_VERTEX side=%s corner=%u index=%u world=(%.9g,%.9g,%.9g)\n",
									side, j, triangle.v[j], point.x, point.y, point.z);
							}
							for (unsigned j = 0; j < corners.size(); ++j) {
								const unsigned next = (j + 1u) % corners.size();
								const Vector edge = corners[next] - corners[j];
								const Vector offset = hit.p - corners[j];
								const float length2 = edge.LengthSquared();
								const float t = length2 > 0.f ? Clamp(Dot(offset, edge) / length2, 0.f, 1.f) : 0.f;
								fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_EDGE side=%s from=%u to=%u distance=%.9g\n",
									side, triangle.v[j], triangle.v[next], (offset - t * edge).Length());
							}
						}
					};
					logHit("expected", detail.center, detail.centerMaterial, detail.centerIor);
					const auto logOptics = [f](const char *side, const mnee15rb::LTJacobianGlassOptics &optics) {
						if (optics.present)
							fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_OPTICS side=%s helperValid=%u tir=%u exteriorIor=%.9g interiorIorLambda=%.9g eta=%.9g cosFixed=%.9g sinT2=%.9g laneTransmissionMass=%.9g\n",
								side, static_cast<unsigned>(optics.valid), static_cast<unsigned>(optics.tir),
								optics.exteriorIor, optics.interiorIorLambda, optics.eta, optics.cosFixed,
								optics.sinT2, optics.transmissionMass);
					};
					logOptics("expected", detail.centerOptics);
					if (probe.hasFailedHit) {
						logHit("actual", probe.failedHit, probe.failedMaterial, probe.failedIor);
						logOptics("actual", detail.actualOptics);
						fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_MEDIA sameMesh=%u sameExterior=%u sameInterior=%u\n",
							static_cast<unsigned>(detail.center.mesh == probe.failedHit.mesh),
							static_cast<unsigned>(detail.center.exteriorVolume == probe.failedHit.exteriorVolume),
							static_cast<unsigned>(detail.center.interiorVolume == probe.failedHit.interiorVolume));
					}
					const auto logStep = [f](const double scale, const mnee15rb::LTJacobianResult &result) {
						const char *reason = result.status != mnee15rb::LT_JACOBIAN_PROBE_FAILED ? "none" :
							(result.failedProbeReason == mnee15rb::LT_JACOBIAN_EMITTER_HEMISPHERE ?
								"emitterHemisphere" : mnee15rb::LT_REPLAY_NAMES[result.failedProbeReason]);
						fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_STEP scale=%.3g outcome=%s reason=%s segmentFromLight=%u areaPerSolidAngle=%.12g relativeStepError=%.12g\n",
							scale, mnee15rb::LT_JACOBIAN_NAMES[result.status], reason, result.segmentFromLight,
							result.areaPerSolidAngle, result.relativeStepError);
					};
					logStep(.25, detail.quarter);
					logStep(.125, detail.eighth);
					if (detail.hasSideDetails) {
						const char *const sideNames[] = {
							"+U", "-U", "+V", "-V", "+U+V", "+U-V", "-U+V", "-U-V"};
						double previousArea = 0., previousStep = 0.;
						for (unsigned level = 0; level < detail.sides.size(); ++level) {
							const double step = mnee15rb::LT_JACOBIAN_STEP *
								mnee15rb::LTJacobianFailureDetail::sideStepScales[level];
							unsigned matched = 0;
							for (unsigned side = 0; side < detail.sides[level].size(); ++side) {
								const auto &sample = detail.sides[level][side];
								if (sample.reason == mnee15rb::LT_REPLAY_MATCH)
									++matched;
								const char *outcome = sample.reason == mnee15rb::LT_JACOBIAN_EMITTER_HEMISPHERE ?
									"emitterHemisphere" : mnee15rb::LT_REPLAY_NAMES[sample.reason];
								fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_SIDE glassVertices=%u edgeRetry=%u failure=%s sample=%u side=%s step=%.9g outcome=%s segmentFromLight=%u hasSurface=%u object=%u triangle=%u receiverDelta=(%.9g,%.9g,%.9g)\n",
									i + 1u, mode, mnee15rb::LT_REPLAY_NAMES[reason], slot,
									sideNames[side], step, outcome, sample.segmentFromLight,
									static_cast<unsigned>(sample.hasSurface), sample.object, sample.triangle,
									sample.receiverDelta.x, sample.receiverDelta.y, sample.receiverDelta.z);
							}
							if (matched != detail.sides[level].size()) {
								previousArea = previousStep = 0.;
								continue;
							}
							std::array<Point, 4> offsets;
							for (unsigned axis = 0; axis < offsets.size(); ++axis) {
								const auto &delta = detail.sides[level][axis].receiverDelta;
								offsets[axis] = Point(delta.x, delta.y, delta.z);
							}
							const double area = mnee15rb::LTReceiverAreaDerivative(
								offsets, detail.receiverNormal, step);
							if (!std::isfinite(area) || area == 0.) {
								previousArea = previousStep = 0.;
								continue;
							}
							fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_AREA glassVertices=%u edgeRetry=%u failure=%s sample=%u step=%.9g signedAreaPerSolidAngle=%.12g\n",
								i + 1u, mode, mnee15rb::LT_REPLAY_NAMES[reason], slot, step, area);
							if (previousStep > 0.) {
								const double relativeChange = std::abs(area - previousArea) /
									std::max(std::abs(area), std::abs(previousArea));
								fprintf(f, "phase15rb LT_JACOBIAN_DETAIL_CONVERGENCE glassVertices=%u edgeRetry=%u failure=%s sample=%u coarseStep=%.9g fineStep=%.9g relativeChange=%.12g sameSign=%u\n",
									i + 1u, mode, mnee15rb::LT_REPLAY_NAMES[reason], slot,
									previousStep, step, relativeChange,
									static_cast<unsigned>((area > 0.) == (previousArea > 0.)));
							}
							previousArea = area;
							previousStep = step;
						}
					}
				}
			}
		}
		fprintf(f, "phase15rb LT_JACOBIAN_PROBE_ACCOUNTING glassVertices=%u probeFailed=%u classified=%u accountingPass=%u\n",
			i + 1u, expectedProbeFailures, probeFailures,
			static_cast<unsigned>(probeFailures == expectedProbeFailures));
		unsigned edgeRetryTotal = 0;
		for (unsigned outcome = 0; outcome < replay.edgeRetryOutcomes.size(); ++outcome) {
			const unsigned count = replay.edgeRetryOutcomes[outcome];
			edgeRetryTotal += count;
			if (count)
				fprintf(f, "phase15rb LT_JACOBIAN_EDGE_RETRY glassVertices=%u outcome=%s count=%u\n",
					i + 1u, mnee15rb::LT_JACOBIAN_NAMES[outcome], count);
		}
		unsigned expectedRetries = 0;
		unsigned classifiedRetries = 0;
		for (unsigned segment = 0; segment < replay.edgeRetryFailures.size(); ++segment) {
			expectedRetries += replay.jacobianProbeFailures[segment][mnee15rb::LT_REPLAY_TRIANGLE_CHANGED];
			const auto &failures = replay.edgeRetryFailures[segment];
			for (unsigned reason = 0; reason < failures.size(); ++reason) {
				const unsigned count = failures[reason];
				if (!count)
					continue;
				classifiedRetries += count;
				const char *name = reason == mnee15rb::LT_JACOBIAN_EMITTER_HEMISPHERE ?
					"emitterHemisphere" : mnee15rb::LT_REPLAY_NAMES[reason];
				fprintf(f, "phase15rb LT_JACOBIAN_EDGE_FAILURE glassVertices=%u segmentFromLight=%u reason=%s count=%u\n",
					i + 1u, segment, name, count);
			}
		}
		const unsigned recovered = replay.edgeRetryOutcomes[mnee15rb::LT_JACOBIAN_OK];
		fprintf(f, "phase15rb LT_JACOBIAN_EDGE_ACCOUNTING glassVertices=%u eligible=%u retried=%u recovered=%u classifiedFailures=%u accountingPass=%u\n",
			i + 1u, expectedRetries, edgeRetryTotal, recovered, classifiedRetries,
			static_cast<unsigned>(expectedRetries == edgeRetryTotal &&
				classifiedRetries == replay.edgeRetryOutcomes[mnee15rb::LT_JACOBIAN_PROBE_FAILED]));
		const unsigned jacValid = replay.jacobianOutcomes[mnee15rb::LT_JACOBIAN_OK];
		fprintf(f, "phase15rb LT_JACOBIAN_ACCOUNTING glassVertices=%u matched=%u started=%u completed=%u valid=%u convertedPdfSamples=%u coarseStep=%.9g relativeTolerance=%.9g accountingPass=%u\n",
			i + 1u, matched, jacStarted, jacCompleted, jacValid, replay.ltEndpointPdfSamples,
			mnee15rb::LT_JACOBIAN_STEP, mnee15rb::LT_JACOBIAN_REL_TOLERANCE,
			static_cast<unsigned>(jacStarted == jacCompleted && jacStarted <= matched &&
				jacStarted <= mnee15rb::LT_JACOBIAN_BUDGET && replay.ltEndpointPdfSamples <= jacValid));
		const auto printJacStats = [f, i](const char *factor,
				const mnee15rb::LTReplayFactorStats &stats, const unsigned samples) {
			if (samples)
				fprintf(f, "phase15rb LT_JACOBIAN_SUMMARY glassVertices=%u factor=%s min=%.12g mean=%.12g max=%.12g\n",
					i + 1u, factor, stats.minimum, stats.sum / samples, stats.maximum);
		};
		printJacStats("dReceiverArea_dEmitSolidAngle", replay.jacobianAreaPerW, jacValid);
		printJacStats("relativeStepError", replay.jacobianStepError, jacValid);
		printJacStats("edgeRetryRelativeStepError", replay.edgeRetryStepError, recovered);
		printJacStats("ltConditionalEndpointsPdfAA", replay.ltEndpointPdfAA, replay.ltEndpointPdfSamples);
		if (replay.pdfValid == 0)
			continue;
		for (unsigned factor = 0; factor < replay.pdfFactors.size(); ++factor) {
			const auto &stats = replay.pdfFactors[factor];
			fprintf(f, "phase15rb LT_REPLAY_PDF_SUMMARY glassVertices=%u factor=%s min=%.12g mean=%.12g max=%.12g\n",
				i + 1u, mnee15rb::LT_FACTOR_NAMES[factor], stats.minimum,
				stats.sum / replay.pdfValid, stats.maximum);
		}
		for (unsigned j = 0; j <= i; ++j) {
			const auto &stats = replay.interfaceMass[j];
			fprintf(f, "phase15rb LT_REPLAY_INTERFACE_PDF glassVertices=%u interfaceFromLight=%u min=%.12g mean=%.12g max=%.12g\n",
				i + 1u, j + 1u, stats.minimum, stats.sum / replay.pdfValid, stats.maximum);
		}
	}
	fprintf(f, "phase15rb SPHERE_ENDPOINT_SUMMARY corrected=%llu rejected=%llu pointApproximationSkipped=0 pdfRaised1000x=%llu\n",
		sphereEndpoints.corrected.load(std::memory_order_relaxed),
		sphereEndpoints.rejected.load(std::memory_order_relaxed),
		sphereEndpoints.pdfRaised1000x.load(std::memory_order_relaxed));
	fprintf(f, "phase15rb CONFIG revision=r14 engine=PATHCPU scope=SPHERE_LIGHT_NORMAL_GLASS_MNEE_ROBUST_SPHERE_ENDPOINT diagnosticOnly=0 activeMNEE=%u auditOnlyDeltaFromR13=0 radianceChangedFromR13=1 transportChangedFromR13=1 samplerChangedFromR13=0 sampleDimensionsAddedFromR13=0 productionPDFChangedFromR13=1 productionMISChangedFromR13=0 filmChangedFromR13=1 activeSelectionProbability=%.9g activeSelectionCompensation=%.9g selectionSource=ALL_ELIGIBLE_SPHERE_SAMPLES unbiasedThinning=0 referenceMode=1 renderBorderRecommended=1 geometryClamp=NONE hybridLightTracingSupported=0 photonGISupported=0 MISPolicy=PROVISIONAL_RECEIVER_ONLY_CORRELATION_NOT_APPLIED legacyAuditMaxVertices=%u maxIterations=%u solverThreshold=%.9g source=Cycles_Apache2_MNEE_adaptation\n",
		static_cast<unsigned>(mneeEyeEnabled), mnee15rb::ACTIVE_SELECTION_PROBABILITY,
		mnee15rb::ACTIVE_SELECTION_COMPENSATION, mnee15rb::MAX_VERTICES,
		mnee15rb::MAX_ITERATIONS, mnee15rb::SOLVER_THRESHOLD);
	for (unsigned i = 0; i < LIGHT_SOURCE_TYPE_COUNT; ++i) {
		const auto &counts = mnee15rb::lightCounters[i];
		const auto selected = counts.selected.load(std::memory_order_relaxed);
		if (!selected)
			continue;
		const auto type = LightSource::LightSourceType2String(static_cast<LightSourceType>(i));
		fprintf(f, "phase15rb LIGHT_TYPE_SUMMARY type=%s selected=%llu illuminated=%llu tested=%llu blocked=%llu nativeGlass=%llu invalidSegment=%llu\n",
			type.c_str(), selected, counts.illuminated.load(std::memory_order_relaxed),
			counts.tested.load(std::memory_order_relaxed), counts.blocked.load(std::memory_order_relaxed),
			counts.nativeGlass.load(std::memory_order_relaxed),
			counts.invalidSegment.load(std::memory_order_relaxed));
	}
	fprintf(f, "phase15rb CANDIDATE_SUMMARY eligibleFiniteBlocked=%llu selectionAccepted=%llu selectionSkipped=%llu seedOK=%llu solverRuns=%llu converged=%llu\n",
		mnee15rb::Count(mnee15rb::CNT_ELIGIBLE),
		mnee15rb::Count(mnee15rb::CNT_BUDGET_ACCEPTED),
		mnee15rb::Count(mnee15rb::CNT_BUDGET_SKIPPED),
		mnee15rb::Count(mnee15rb::CNT_SEED_OK), solverRuns,
		mnee15rb::Count(mnee15rb::CNT_CONVERGED));
	const auto activeSelected = mnee15rb::Count(mnee15rb::CNT_BUDGET_ACCEPTED);
	const auto &active = mnee15rb::activeCounters;
	const auto activeContributed = active.outcomes[mnee15rb::ACTIVE_CONTRIBUTED].load(std::memory_order_relaxed);
	const auto activeSolver = active.outcomes[mnee15rb::ACTIVE_REJECT_SOLVER].load(std::memory_order_relaxed);
	const auto activeTransfer = active.outcomes[mnee15rb::ACTIVE_REJECT_TRANSFER].load(std::memory_order_relaxed);
	const auto activeSolution = active.outcomes[mnee15rb::ACTIVE_REJECT_SOLUTION].load(std::memory_order_relaxed);
	const auto activeVolume = active.outcomes[mnee15rb::ACTIVE_REJECT_VOLUME].load(std::memory_order_relaxed);
	const auto activeReceiver = active.outcomes[mnee15rb::ACTIVE_REJECT_RECEIVER].load(std::memory_order_relaxed);
	const auto activePdf = active.outcomes[mnee15rb::ACTIVE_REJECT_PDF].load(std::memory_order_relaxed);
	const auto activeNonFinite = active.outcomes[mnee15rb::ACTIVE_REJECT_NON_FINITE].load(std::memory_order_relaxed);
	fprintf(f, "phase15rb ACTIVE_SUMMARY selected=%llu contributed=%llu solverRejected=%llu transferRejected=%llu solutionRejected=%llu volumeRejected=%llu receiverRejected=%llu pdfRejected=%llu nonFiniteRejected=%llu accountingPass=%u\n",
		activeSelected, activeContributed, activeSolver, activeTransfer,
		activeSolution, activeVolume, activeReceiver, activePdf, activeNonFinite,
		static_cast<unsigned>(activeSelected == activeContributed + activeSolver +
			activeTransfer + activeSolution + activeVolume + activeReceiver +
			activePdf + activeNonFinite));
	const auto printActiveBins = [f](const char *quantity,
			const std::array<std::atomic<unsigned long long>, mnee15rb::VALUE_BIN_COUNT> &bins) {
		fprintf(f, "phase15rb ACTIVE_VALUE_SUMMARY quantity=%s zero=%llu lt1e-6=%llu lt1e-3=%llu lt1=%llu lt1e3=%llu ge1e3=%llu\n",
			quantity,
			bins[mnee15rb::VALUE_ZERO].load(std::memory_order_relaxed),
			bins[mnee15rb::VALUE_LT_1E_6].load(std::memory_order_relaxed),
			bins[mnee15rb::VALUE_LT_1E_3].load(std::memory_order_relaxed),
			bins[mnee15rb::VALUE_LT_1].load(std::memory_order_relaxed),
			bins[mnee15rb::VALUE_LT_1E3].load(std::memory_order_relaxed),
			bins[mnee15rb::VALUE_GE_1E3].load(std::memory_order_relaxed));
	};
	printActiveBins("geometryFactor", active.geometryFactor);
	printActiveBins("estimatorFactor", active.estimatorFactor);
	for (unsigned i = 0u; i < mnee15rb::MAX_VERTICES; ++i) {
		const auto &audit = mnee15rbEstimatorAudit[i];
		const auto contributed = audit.contributed.load(std::memory_order_relaxed);
		if (!contributed)
			continue;
		const auto competitorPositive =
			audit.receiverCompetitorPositive.load(std::memory_order_relaxed);
		const auto checked = audit.estimatorChecked.load(std::memory_order_relaxed);
		const auto mismatches = audit.estimatorMismatches.load(std::memory_order_relaxed);
		fprintf(f, "phase15rb ESTIMATOR_IDENTITY_SUMMARY vertices=%u checked=%llu mismatches=%llu maxFiniteRelativeError=%.9g tolerance=%.9g accountingPass=%u\n",
			i + 1u, checked, mismatches,
			audit.estimatorMaxRelativeError.load(std::memory_order_relaxed),
			MNEE15RB_ESTIMATOR_REL_TOLERANCE,
			static_cast<unsigned>(checked == contributed && mismatches <= checked));
		{
			std::lock_guard<std::mutex> outlierLock(audit.outlierMutex);
			for (unsigned rank = 0u; rank < audit.outliers.size(); ++rank) {
				const auto &outlier = audit.outliers[rank];
				if (outlier.radianceY < MNEE15RB_OUTLIER_MIN_Y)
					break;
				fprintf(f, "phase15rb JACOBIAN_PDF_OUTLIER vertices=%u rank=%u incomingRadianceY=%.9g rawGeometry=%.9g lightPdfA=%.9g estimatorFactor=%.9g dx1DxLight=%.9g dhDx=%.9g receiverEvalY=%.9g glassTransmissionY=%.9g lightRadianceY=%.9g relativeError=%.9g\n",
					i + 1u, rank + 1u, outlier.radianceY, outlier.rawGeometry,
					outlier.lightPdfA, outlier.estimatorFactor, outlier.dx1DxLight,
					outlier.dhDx, outlier.receiverEvalY, outlier.glassTransmissionY,
					outlier.lightRadianceY, outlier.relativeError);
				const auto &sphere = outlier.sphere;
				fprintf(f, "phase15rb SPHERE_PDF_OUTLIER vertices=%u rank=%u incomingRadianceY=%.9g directPdfW=%.9g directPdfA=%.9g lightPickPdf=%.9g lightPdfA=%.9g lightCos=%.9g lightDistance=%.9g sphereRadius=%.9g directionLength=%.17g doubleStatus=%s limbMarginOverRadius=%.17g seedRadialErrorOverRadius=%.17g doubleT=%.17g deltaT=%.17g doubleCos=%.17g doubleLightPdfA=%.17g originalLightCos=%.9g originalLightPdfA=%.9g\n",
					i + 1u, rank + 1u, outlier.radianceY, outlier.directPdfW,
					outlier.directPdfA, outlier.lightPickPdf, outlier.lightPdfA,
					outlier.lightCos, outlier.lightDistance, sphere.radius, sphere.directionLength,
					sphere.status, sphere.limbMarginOverRadius, sphere.seedRadialErrorOverRadius,
					sphere.referenceT, sphere.deltaT, sphere.referenceCos, sphere.referenceLightPdfA,
					sphere.originalLightCos, sphere.originalLightPdfA);
			}
		}
		fprintf(f, "phase15rb ESTIMATOR_AUDIT_SUMMARY vertices=%u contributed=%llu receiverCompetitorPositive=%llu competitorModel=RECEIVER_BSDF_ONLY provisionalMISApplied=0 accountingPass=%u\n",
			i + 1u, contributed, competitorPositive,
			static_cast<unsigned>(competitorPositive <= contributed));
		for (unsigned q = 0u; q < MNEE15RB_EST_QUANTITY_COUNT; ++q) {
			const auto &bins = audit.values[q];
			unsigned long long valid = 0ull;
			for (unsigned b = 0u; b < mnee15rb::VALUE_BIN_COUNT; ++b)
				valid += bins[b].load(std::memory_order_relaxed);
			const auto nonFinite = audit.nonFinite[q].load(std::memory_order_relaxed);
			fprintf(f, "phase15rb ESTIMATOR_VALUE_SUMMARY vertices=%u quantity=%s valid=%llu nonFinite=%llu zero=%llu lt1e-6=%llu lt1e-3=%llu lt1=%llu lt1e3=%llu ge1e3=%llu accountingPass=%u\n",
				i + 1u, mnee15rbEstimatorQuantityNames[q], valid, nonFinite,
				bins[mnee15rb::VALUE_ZERO].load(std::memory_order_relaxed),
				bins[mnee15rb::VALUE_LT_1E_6].load(std::memory_order_relaxed),
				bins[mnee15rb::VALUE_LT_1E_3].load(std::memory_order_relaxed),
				bins[mnee15rb::VALUE_LT_1].load(std::memory_order_relaxed),
				bins[mnee15rb::VALUE_LT_1E3].load(std::memory_order_relaxed),
				bins[mnee15rb::VALUE_GE_1E3].load(std::memory_order_relaxed),
				static_cast<unsigned>(contributed == valid + nonFinite));
		}
		const auto &correlation = audit.radianceRatioCorrelation;
		unsigned long long correlationTotal = 0ull;
		for (const auto &value : correlation)
			correlationTotal += value.load(std::memory_order_relaxed);
		fprintf(f, "phase15rb OUTLIER_CORRELATION_SUMMARY vertices=%u radianceLt1_ratioLt1=%llu radianceLt1_ratioLt1e3=%llu radianceLt1_ratioGe1e3=%llu radianceLt1e3_ratioLt1=%llu radianceLt1e3_ratioLt1e3=%llu radianceLt1e3_ratioGe1e3=%llu radianceGe1e3_ratioLt1=%llu radianceGe1e3_ratioLt1e3=%llu radianceGe1e3_ratioGe1e3=%llu accountingPass=%u\n",
			i + 1u,
			correlation[MNEE15RB_RADIANCE_LT_1 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_LT_1].load(std::memory_order_relaxed),
			correlation[MNEE15RB_RADIANCE_LT_1 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_LT_1E3].load(std::memory_order_relaxed),
			correlation[MNEE15RB_RADIANCE_LT_1 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_GE_1E3].load(std::memory_order_relaxed),
			correlation[MNEE15RB_RADIANCE_LT_1E3 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_LT_1].load(std::memory_order_relaxed),
			correlation[MNEE15RB_RADIANCE_LT_1E3 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_LT_1E3].load(std::memory_order_relaxed),
			correlation[MNEE15RB_RADIANCE_LT_1E3 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_GE_1E3].load(std::memory_order_relaxed),
			correlation[MNEE15RB_RADIANCE_GE_1E3 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_LT_1].load(std::memory_order_relaxed),
			correlation[MNEE15RB_RADIANCE_GE_1E3 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_LT_1E3].load(std::memory_order_relaxed),
			correlation[MNEE15RB_RADIANCE_GE_1E3 * MNEE15RB_RATIO_CLASS_COUNT + MNEE15RB_RATIO_GE_1E3].load(std::memory_order_relaxed),
			static_cast<unsigned>(correlationTotal == contributed));
		const char *const radianceNames[MNEE15RB_RADIANCE_CLASS_COUNT] = {
			"lt1", "lt1e3", "ge1e3"
		};
		for (unsigned r = 0u; r < MNEE15RB_RADIANCE_CLASS_COUNT; ++r) {
			unsigned long long count = 0ull;
			for (unsigned ratio = 0u; ratio < MNEE15RB_RATIO_CLASS_COUNT; ++ratio)
				count += correlation[r * MNEE15RB_RATIO_CLASS_COUNT + ratio].load(
					std::memory_order_relaxed);
			fprintf(f, "phase15rb RADIANCE_ENERGY_SUMMARY vertices=%u class=%s count=%llu sumY=%.17g maxY=%.9g finite=%u\n",
				i + 1u, radianceNames[r], count,
				audit.radianceEnergySum[r].load(std::memory_order_relaxed),
				audit.radianceMaximum[r].load(std::memory_order_relaxed),
				static_cast<unsigned>(std::isfinite(
					audit.radianceEnergySum[r].load(std::memory_order_relaxed)) &&
					std::isfinite(audit.radianceMaximum[r].load(
						std::memory_order_relaxed))));
		}
		const auto &mis = audit.fineMISWeights;
		unsigned long long misTotal = 0ull;
		for (const auto &value : mis)
			misTotal += value.load(std::memory_order_relaxed);
		fprintf(f, "phase15rb MIS_WEIGHT_FINE_SUMMARY vertices=%u lt0_5=%llu lt0_9=%llu lt0_99=%llu lt0_999=%llu lt0_9999=%llu lt0_99999=%llu lt0_999999=%llu ge0_999999=%llu accountingPass=%u\n",
			i + 1u, mis[MNEE15RB_MIS_LT_05].load(std::memory_order_relaxed),
			mis[MNEE15RB_MIS_LT_09].load(std::memory_order_relaxed),
			mis[MNEE15RB_MIS_LT_099].load(std::memory_order_relaxed),
			mis[MNEE15RB_MIS_LT_0999].load(std::memory_order_relaxed),
			mis[MNEE15RB_MIS_LT_09999].load(std::memory_order_relaxed),
			mis[MNEE15RB_MIS_LT_099999].load(std::memory_order_relaxed),
			mis[MNEE15RB_MIS_LT_0999999].load(std::memory_order_relaxed),
			mis[MNEE15RB_MIS_GE_0999999].load(std::memory_order_relaxed),
			static_cast<unsigned>(misTotal == contributed));
		const auto &glass = audit.fineGlassTransmission;
		unsigned long long glassTotal = 0ull;
		for (const auto &value : glass)
			glassTotal += value.load(std::memory_order_relaxed);
		fprintf(f, "phase15rb GLASS_TRANSMISSION_FINE_SUMMARY vertices=%u lt1=%llu lt2=%llu lt4=%llu lt16=%llu lt64=%llu lt256=%llu ge256=%llu accountingPass=%u\n",
			i + 1u, glass[MNEE15RB_GLASS_LT_1].load(std::memory_order_relaxed),
			glass[MNEE15RB_GLASS_LT_2].load(std::memory_order_relaxed),
			glass[MNEE15RB_GLASS_LT_4].load(std::memory_order_relaxed),
			glass[MNEE15RB_GLASS_LT_16].load(std::memory_order_relaxed),
			glass[MNEE15RB_GLASS_LT_64].load(std::memory_order_relaxed),
			glass[MNEE15RB_GLASS_LT_256].load(std::memory_order_relaxed),
			glass[MNEE15RB_GLASS_GE_256].load(std::memory_order_relaxed),
			static_cast<unsigned>(glassTotal == contributed));
	}
	fprintf(f, "phase15rb SEED_VERTEX_SUMMARY v1=%llu v2=%llu v3=%llu v4=%llu v5=%llu v6=%llu\n",
		mnee15rb::Count(mnee15rb::CNT_SEED_VERTICES_1),
		mnee15rb::Count(mnee15rb::CNT_SEED_VERTICES_2),
		mnee15rb::Count(mnee15rb::CNT_SEED_VERTICES_3),
		mnee15rb::Count(mnee15rb::CNT_SEED_VERTICES_4),
		mnee15rb::Count(mnee15rb::CNT_SEED_VERTICES_5),
		mnee15rb::Count(mnee15rb::CNT_SEED_VERTICES_6));
	for (unsigned i = 0; i < mnee15rb::MAX_VERTICES; ++i) {
		const auto runs = mnee15rb::Count(static_cast<mnee15rb::Counter>(
			mnee15rb::CNT_SEED_VERTICES_1 + i));
		if (!runs)
			continue;
		const auto &entry = mnee15rb::solverVertexCounters[i];
		const auto converged = entry.converged.load(std::memory_order_relaxed);
		const auto failure = [&entry](const mnee15rb::Failure reason) {
			return entry.failures[reason].load(std::memory_order_relaxed);
		};
		fprintf(f, "phase15rb SOLVER_VERTEX_SUMMARY vertices=%u solverRuns=%llu converged=%llu failed=%llu constraint=%llu matrix=%llu projection=%llu noProgress=%llu transmission=%llu stepSize=%llu iterationLimit=%llu unknown=%llu\n",
			i + 1u, runs, converged, runs - converged,
			failure(mnee15rb::FAIL_CONSTRAINT), failure(mnee15rb::FAIL_MATRIX),
			failure(mnee15rb::FAIL_PROJECTION), failure(mnee15rb::FAIL_PROGRESS),
			failure(mnee15rb::FAIL_TRANSMISSION), failure(mnee15rb::FAIL_STEP_SIZE),
			failure(mnee15rb::FAIL_ITERATIONS), failure(mnee15rb::FAIL_NONE));
		for (unsigned j = 0; j <= i; ++j) {
			const auto &counts = mnee15rb::terminalProjectionCounters[i][j];
			const auto invalidDistance = counts[mnee15rb::PROJECTION_INVALID_DISTANCE].load(std::memory_order_relaxed);
			const auto rayMiss = counts[mnee15rb::PROJECTION_RAY_MISS].load(std::memory_order_relaxed);
			const auto missAfterOtherMesh = counts[mnee15rb::PROJECTION_MISS_AFTER_OTHER_MESH].load(std::memory_order_relaxed);
			const auto vertexSetup = counts[mnee15rb::PROJECTION_VERTEX_SETUP].load(std::memory_order_relaxed);
			const auto segmentExhausted = counts[mnee15rb::PROJECTION_SEGMENT_EXHAUSTED].load(std::memory_order_relaxed);
			const auto hitLimit = counts[mnee15rb::PROJECTION_HIT_LIMIT].load(std::memory_order_relaxed);
			const auto total = invalidDistance + rayMiss + missAfterOtherMesh +
				vertexSetup + segmentExhausted + hitLimit;
			if (total)
				fprintf(f, "phase15rb PROJECTION_FAILURE_SUMMARY vertices=%u interface=%u terminal=%llu invalidDistance=%llu rayMiss=%llu missAfterOtherMesh=%llu vertexSetup=%llu segmentExhausted=%llu hitLimit=%llu\n",
					i + 1u, j + 1u, total, invalidDistance, rayMiss, missAfterOtherMesh,
					vertexSetup, segmentExhausted, hitLimit);
			if (rayMiss) {
				const auto &plane = mnee15rb::terminalRayMissPlaneCounters[i][j];
				fprintf(f, "phase15rb RAY_MISS_PLANE_SUMMARY vertices=%u interface=%u terminalRayMiss=%llu notEvaluated=%llu nonFinite=%llu parallel=%llu beforeMint=%llu withinSegment=%llu beyondMaxt=%llu accountingPass=%u\n",
					i + 1u, j + 1u, rayMiss,
					plane[mnee15rb::PROJECTION_PLANE_NOT_EVALUATED].load(std::memory_order_relaxed),
					plane[mnee15rb::PROJECTION_PLANE_NON_FINITE].load(std::memory_order_relaxed),
					plane[mnee15rb::PROJECTION_PLANE_PARALLEL].load(std::memory_order_relaxed),
					plane[mnee15rb::PROJECTION_PLANE_BEFORE_MINT].load(std::memory_order_relaxed),
					plane[mnee15rb::PROJECTION_PLANE_WITHIN_SEGMENT].load(std::memory_order_relaxed),
					plane[mnee15rb::PROJECTION_PLANE_BEYOND_MAXT].load(std::memory_order_relaxed),
					static_cast<unsigned>(rayMiss ==
						plane[mnee15rb::PROJECTION_PLANE_NOT_EVALUATED].load(std::memory_order_relaxed) +
						plane[mnee15rb::PROJECTION_PLANE_NON_FINITE].load(std::memory_order_relaxed) +
						plane[mnee15rb::PROJECTION_PLANE_PARALLEL].load(std::memory_order_relaxed) +
						plane[mnee15rb::PROJECTION_PLANE_BEFORE_MINT].load(std::memory_order_relaxed) +
						plane[mnee15rb::PROJECTION_PLANE_WITHIN_SEGMENT].load(std::memory_order_relaxed) +
						plane[mnee15rb::PROJECTION_PLANE_BEYOND_MAXT].load(std::memory_order_relaxed)));
			}
		}
		const auto &transfer = mnee15rb::transferCounters[i];
		const auto transferOK = transfer.outcomes[mnee15rb::TRANSFER_OK].load(std::memory_order_relaxed);
		const auto invalidLight = transfer.outcomes[mnee15rb::TRANSFER_INVALID_LIGHT_SURFACE].load(std::memory_order_relaxed);
		const auto invalidGeometry = transfer.outcomes[mnee15rb::TRANSFER_INVALID_GEOMETRY].load(std::memory_order_relaxed);
		const auto singularMatrix = transfer.outcomes[mnee15rb::TRANSFER_SINGULAR_MATRIX].load(std::memory_order_relaxed);
		const auto nonFinite = transfer.outcomes[mnee15rb::TRANSFER_NON_FINITE].load(std::memory_order_relaxed);
		const auto transferRuns = transferOK + invalidLight + invalidGeometry + singularMatrix + nonFinite;
		if (transferRuns) {
			fprintf(f, "phase15rb TRANSFER_SUMMARY vertices=%u runs=%llu valid=%llu invalidLightSurface=%llu invalidGeometry=%llu singularMatrix=%llu nonFinite=%llu accountingPass=%u\n",
				i + 1u, transferRuns, transferOK, invalidLight, invalidGeometry,
				singularMatrix, nonFinite, static_cast<unsigned>(transferRuns == converged));
			const auto printBins = [f, i](const char *quantity,
					const std::array<std::atomic<unsigned long long>, mnee15rb::VALUE_BIN_COUNT> &bins) {
				fprintf(f, "phase15rb TRANSFER_VALUE_SUMMARY vertices=%u quantity=%s zero=%llu lt1e-6=%llu lt1e-3=%llu lt1=%llu lt1e3=%llu ge1e3=%llu\n",
					i + 1u, quantity,
					bins[mnee15rb::VALUE_ZERO].load(std::memory_order_relaxed),
					bins[mnee15rb::VALUE_LT_1E_6].load(std::memory_order_relaxed),
					bins[mnee15rb::VALUE_LT_1E_3].load(std::memory_order_relaxed),
					bins[mnee15rb::VALUE_LT_1].load(std::memory_order_relaxed),
					bins[mnee15rb::VALUE_LT_1E3].load(std::memory_order_relaxed),
					bins[mnee15rb::VALUE_GE_1E3].load(std::memory_order_relaxed));
			};
			printBins("dx1DxLight", transfer.dx1DxLight);
			printBins("dhDx", transfer.dhDx);
			printBins("rawGeometry", transfer.rawGeometry);
			fprintf(f, "phase15rb GEOMETRY_CLAMP_SUMMARY vertices=%u valid=%llu aboveClamp2=%llu withinClamp=%llu\n",
				i + 1u, transferOK,
				transfer.geometryClamped.load(std::memory_order_relaxed),
				transferOK - transfer.geometryClamped.load(std::memory_order_relaxed));
		}
		const auto &solution = mnee15rb::solutionPathCounters[i];
		const auto audited = solution.audited.load(std::memory_order_relaxed);
		if (audited) {
			const auto lightClear = solution.light[mnee15rb::LIGHT_SEGMENT_CLEAR].load(std::memory_order_relaxed);
			const auto lightPrematureLastMesh = solution.light[mnee15rb::LIGHT_SEGMENT_PREMATURE_LAST_MESH].load(std::memory_order_relaxed);
			const auto lightOtherBlocker = solution.light[mnee15rb::LIGHT_SEGMENT_OTHER_BLOCKER].load(std::memory_order_relaxed);
			const auto lightInvalid = solution.light[mnee15rb::LIGHT_SEGMENT_INVALID].load(std::memory_order_relaxed);
			fprintf(f, "phase15rb SOLUTION_PATH_SUMMARY vertices=%u audited=%llu geometryComplete=%llu materialComplete=%llu fullyValid=%llu lightClear=%llu lightPrematureLastMesh=%llu lightOtherBlocker=%llu lightInvalid=%llu accountingPass=%u\n",
				i + 1u, audited,
				solution.geometryComplete.load(std::memory_order_relaxed),
				solution.materialComplete.load(std::memory_order_relaxed),
				solution.fullyValid.load(std::memory_order_relaxed),
				lightClear, lightPrematureLastMesh, lightOtherBlocker, lightInvalid,
				static_cast<unsigned>(audited == converged &&
					audited == lightClear + lightPrematureLastMesh + lightOtherBlocker + lightInvalid));
			for (unsigned j = 0; j <= i; ++j) {
				const auto &segment = mnee15rb::solutionSegmentCounters[i][j].outcomes;
				const auto exact = segment[mnee15rb::SOLUTION_SEGMENT_EXACT_TRIANGLE].load(std::memory_order_relaxed);
				const auto adjacent = segment[mnee15rb::SOLUTION_SEGMENT_ADJACENT_TRIANGLE].load(std::memory_order_relaxed);
				const auto premature = segment[mnee15rb::SOLUTION_SEGMENT_PREMATURE_TARGET_MESH].load(std::memory_order_relaxed);
				const auto other = segment[mnee15rb::SOLUTION_SEGMENT_OTHER_BLOCKER].load(std::memory_order_relaxed);
				const auto miss = segment[mnee15rb::SOLUTION_SEGMENT_MISS].load(std::memory_order_relaxed);
				const auto invalid = segment[mnee15rb::SOLUTION_SEGMENT_INVALID].load(std::memory_order_relaxed);
				const auto wrongInterface = segment[mnee15rb::SOLUTION_SEGMENT_WRONG_INTERFACE].load(std::memory_order_relaxed);
				fprintf(f, "phase15rb SOLUTION_SEGMENT_SUMMARY vertices=%u segment=%u exactTriangle=%llu adjacentTriangle=%llu prematureTargetMesh=%llu otherBlocker=%llu miss=%llu invalid=%llu wrongInterface=%llu accountingPass=%u\n",
					i + 1u, j + 1u, exact, adjacent, premature, other, miss, invalid, wrongInterface,
					static_cast<unsigned>(audited == exact + adjacent + premature + other + miss + invalid + wrongInterface));
				const auto &material = mnee15rb::materialInterfaceCounters[i][j];
				const auto materialOK = material.outcomes[mnee15rb::MATERIAL_OK].load(std::memory_order_relaxed);
				const auto invalidWavelength = material.outcomes[mnee15rb::MATERIAL_INVALID_WAVELENGTH].load(std::memory_order_relaxed);
				const auto helperRejected = material.outcomes[mnee15rb::MATERIAL_HELPER_REJECTED].load(std::memory_order_relaxed);
				const auto tir = material.outcomes[mnee15rb::MATERIAL_TIR].load(std::memory_order_relaxed);
				const auto materialNonFinite = material.outcomes[mnee15rb::MATERIAL_NON_FINITE].load(std::memory_order_relaxed);
				const auto outOfRange = material.outcomes[mnee15rb::MATERIAL_OUT_OF_RANGE].load(std::memory_order_relaxed);
				const auto zeroTransmission = material.outcomes[mnee15rb::MATERIAL_ZERO_TRANSMISSION].load(std::memory_order_relaxed);
				const auto delta1e4 = material.directionDelta[mnee15rb::DIRECTION_DELTA_LE_1E_4].load(std::memory_order_relaxed);
				const auto delta1e3 = material.directionDelta[mnee15rb::DIRECTION_DELTA_LE_1E_3].load(std::memory_order_relaxed);
				const auto delta1e2 = material.directionDelta[mnee15rb::DIRECTION_DELTA_LE_1E_2].load(std::memory_order_relaxed);
				const auto deltaLarge = material.directionDelta[mnee15rb::DIRECTION_DELTA_GT_1E_2].load(std::memory_order_relaxed);
				fprintf(f, "phase15rb MATERIAL_INTERFACE_SUMMARY vertices=%u interface=%u runs=%llu valid=%llu invalidWavelength=%llu helperRejected=%llu tir=%llu nonFinite=%llu outOfRange=%llu zeroTransmission=%llu directionDeltaLe1e4=%llu directionDeltaLe1e3=%llu directionDeltaLe1e2=%llu directionDeltaGt1e2=%llu accountingPass=%u directionAccountingPass=%u\n",
					i + 1u, j + 1u, audited, materialOK, invalidWavelength,
					helperRejected, tir, materialNonFinite, outOfRange, zeroTransmission,
					delta1e4, delta1e3, delta1e2, deltaLarge,
					static_cast<unsigned>(audited == materialOK + invalidWavelength +
						helperRejected + tir + materialNonFinite + outOfRange + zeroTransmission),
					static_cast<unsigned>(materialOK == delta1e4 + delta1e3 + delta1e2 + deltaLarge));
			}
		}
	}
	fprintf(f, "phase15rb SOLVER_SUMMARY totalIterations=%llu maxIterations=%u averageIterations=%.9g averageFinalResidual=%.9g threshold=%.9g\n",
		totalIterations, mnee15rb::maxIterations.load(std::memory_order_relaxed),
		averageIterations, averageFinalResidual, mnee15rb::SOLVER_THRESHOLD);
	fprintf(f, "phase15rb FAILURE_SUMMARY noGlass=%llu nonGlassBlocker=%llu vertexOverflow=%llu vertexSetup=%llu constraint=%llu matrix=%llu projection=%llu noProgress=%llu transmission=%llu stepSize=%llu iterationLimit=%llu\n",
		mnee15rb::Count(mnee15rb::CNT_FAIL_NO_GLASS),
		mnee15rb::Count(mnee15rb::CNT_FAIL_NON_GLASS_BLOCKER),
		mnee15rb::Count(mnee15rb::CNT_FAIL_VERTEX_OVERFLOW),
		mnee15rb::Count(mnee15rb::CNT_FAIL_VERTEX_SETUP),
		mnee15rb::Count(mnee15rb::CNT_FAIL_CONSTRAINT),
		mnee15rb::Count(mnee15rb::CNT_FAIL_MATRIX),
		mnee15rb::Count(mnee15rb::CNT_FAIL_PROJECTION),
		mnee15rb::Count(mnee15rb::CNT_FAIL_PROGRESS),
		mnee15rb::Count(mnee15rb::CNT_FAIL_TRANSMISSION),
		mnee15rb::Count(mnee15rb::CNT_FAIL_STEP_SIZE),
		mnee15rb::Count(mnee15rb::CNT_FAIL_ITERATIONS));
	fclose(f);
}
// 15rb END

void PathTracer::InitPixelFilterDistribution(const FilterUPtr& pixelFilter) {
	// Compile sample distribution
	delete pixelFilterDistribution;
	pixelFilterDistribution = new FilterDistribution(pixelFilter, 64);
}

void  PathTracer::DeletePixelFilterDistribution() {
	delete pixelFilterDistribution;
	pixelFilterDistribution = NULL;
}

void PathTracer::InitEyeSampleResults(FilmConstRef film, vector<SampleResult> &sampleResults,
		const bool useFilmSplat) {
	SampleResult &sampleResult = sampleResults[0];

	sampleResult.Init(&eyeSampleResultsChannels, film.GetRadianceGroupCount());
	sampleResult.useFilmSplat = useFilmSplat;
}

void PathTracer::ResetEyeSampleResults(vector<SampleResult> &sampleResults) {
	SampleResult &sampleResult = sampleResults[0];

	// Set to 0.0 all result colors
	sampleResult.emission = Spectrum();
	for (u_int i = 0; i < sampleResult.radiance.Size(); ++i)
		sampleResult.radiance[i] = Spectrum();
	sampleResult.directDiffuseReflect = Spectrum();
	sampleResult.directDiffuseTransmit = Spectrum();
	sampleResult.directGlossyReflect = Spectrum();
	sampleResult.directGlossyTransmit = Spectrum();
	sampleResult.indirectDiffuseReflect = Spectrum();
	sampleResult.indirectDiffuseTransmit = Spectrum();
	sampleResult.indirectGlossyReflect = Spectrum();
	sampleResult.indirectGlossyTransmit = Spectrum();
	sampleResult.indirectSpecularReflect = Spectrum();
	sampleResult.indirectSpecularTransmit = Spectrum();
	sampleResult.directShadowMask = 1.f;
	sampleResult.indirectShadowMask = 1.f;
	sampleResult.irradiance = Spectrum();
	sampleResult.albedo = Spectrum();
	sampleResult.isHoldout = false;

	sampleResult.rayCount = 0.f;
}

//------------------------------------------------------------------------------
// RenderEyeSample methods
//------------------------------------------------------------------------------

PathTracer::DirectLightResult PathTracer::DirectLightSampling(
		luxrays::IntersectionDevice *device, SceneConstRef scene,
		const float time,
		const float u0, const float u1, const float u2,
		const float u3, const float u4,
		const EyePathInfo &pathInfo, const Spectrum &pathThroughput,
		const BSDF &bsdf, SampleResult *sampleResult,
		const bool useBSDFEVal, const Spectrum *mlHeroLaneThroughput,
		const u_int mlHeroLaneCount, const bool mlHeroPacketValid,
		const Ray *mneePrimaryCameraRay, const bool mneeAfterDispersionSnapshot,
		const bool mneeMeshFilmReceiver, const BSDF *smsMetalReceiver,
		const float smsMetalReceiverPdf, const cpupathguiding::Snapshot *pathGuide) const {
	if (!bsdf.IsDelta()) {
		// Select the light strategy to use
		auto& lightStrategy =
			bsdf.IsShadowCatcherOnlyInfiniteLights() ?
			scene.GetLightSources().GetInfiniteLightStrategy() :
			scene.GetLightSources().GetIlluminateLightStrategy();

		// Pick a light source to sample
		const Normal landingNormal = bsdf.hitPoint.intoObject ? bsdf.hitPoint.shadeN : -bsdf.hitPoint.shadeN;
		float lightPickPdf;
		auto light = lightStrategy.SampleLights(
			scene,
			u0,
			bsdf.hitPoint.p,
			landingNormal,
			bsdf.IsVolume(),
			&lightPickPdf
		);

		if (light) {
			// 15sf BEGIN bound the production sphere chain by the remaining path budget
			const unsigned mneeVertexBudget = SMS15sfAvailableInterfaces(mlHeroMNEEMaxChain15sf,
				maxPathDepth.depth - std::min(maxPathDepth.depth, pathInfo.depth.depth),
				maxPathDepth.specularDepth - std::min(maxPathDepth.specularDepth, pathInfo.depth.specularDepth));
			// 15sf END bound the production sphere chain by the remaining path budget
			auto *mneeLight = mneeVertexBudget && mlHeroMNEEAvailable15rb && useBSDFEVal &&
					(hybridBackForwardEnable ? (mlHeroMNEEDiagnostic15rb && mlHeroMNEEHybridAudit15rb) :
						mlHeroMNEEEye15rb) && !photonGICache &&
					(light->GetType() == TYPE_SPHERE) ?
				&mnee15rb::lightCounters[light->GetType()] : nullptr;
			if (mneeLight)
				mneeLight->selected.fetch_add(1, std::memory_order_relaxed);
			Ray shadowRay;
			float directPdfW;
			SphereLight::DirectSample sphereSample;
			Spectrum lightRadiance = mneeLight ?
				static_cast<const SphereLight &>(*light).IlluminateWithEndpoint(bsdf, time,
					u1, u2, shadowRay, directPdfW, &sphereSample) :
				light->Illuminate(scene, bsdf, time, u1, u2, u3, shadowRay, directPdfW);
			verify (!lightRadiance.IsNaN() && !lightRadiance.IsInf());

			if (!lightRadiance.Black()) {
				if (mneeLight)
					mneeLight->illuminated.fetch_add(1, std::memory_order_relaxed);
				verify (!isnan(directPdfW) && !isinf(directPdfW));

				BSDFEvent event;
				float bsdfPdfW;
				Spectrum bsdfEval;
				
				if (useBSDFEVal)
					bsdfEval = bsdf.Evaluate(shadowRay.d, &event, &bsdfPdfW);
				else {
					// This is used by BAKECPU and must be aligned with its BSDF sampling
					bsdfEval = Spectrum(Dot(shadowRay.d, bsdf.hitPoint.shadeN) * INV_PI);
					bsdfPdfW = INV_TWOPI;
					event = DIFFUSE | REFLECT;
				}
				verify (!bsdfEval.IsNaN() && !bsdfEval.IsInf());

				if (!bsdfEval.Black() &&
						(!hybridBackForwardEnable ||
						!pathInfo.IsCausticPath(event, bsdf.GetGlossiness(), hybridBackForwardGlossinessThreshold))) {
					verify (!isnan(bsdfPdfW) && !isinf(bsdfPdfW));
					
					// Create a new PathDepthInfo for the path to the light source
					PathDepthInfo directLightDepthInfo = pathInfo.depth;
					directLightDepthInfo.IncDepths(event);
					
					RayHit shadowRayHit;
					BSDF shadowBsdf;
					Spectrum connectionThroughput;
					// Create a new PathVolumeInfo for the path to the light source
					PathVolumeInfo volInfo = pathInfo.volume;
					// 15rb: preserve the untouched finite-light sample. Scene::Intersect()
					// shortens shadowRay.maxt at the native blocker.
					const Ray mneeSeedRay15rb(shadowRay);
					mnee15rb::ActiveResult mneeActiveResult15rb;
					MNEE15rbSphereReference mneeSphereEndpoint15rb;
					bool mneeActiveContribution15rb = false;
					// Check if the light source is visible
					const bool shadowed15rb = scene.Intersect(device, EYE_RAY | SHADOW_RAY,
							&volInfo, u4, &shadowRay,
							&shadowRayHit, &shadowBsdf, &connectionThroughput, nullptr,
							nullptr, true);
					// 15ri BEGIN exact-length SMS probe call
					if (mlHeroMNEEDiagnostic15rb && (mlHeroMNEEEye15rb || mlHeroSMSCombined15rq) &&
							!hybridBackForwardEnable && !photonGICache && pathInfo.depth.depth == 0u && useBSDFEVal &&
							MNEE15rbMeshFilmMatte(bsdf) && shadowed15rb &&
							shadowBsdf.GetMaterialType() == GLASS && light->GetType() == TYPE_TRIANGLE &&
							sms15ri::InDepthBudget(mlHeroSMSChainLength15ri, maxPathDepth.depth, maxPathDepth.specularDepth)) {
						sms15ri::probe.Run(device, scene, pathInfo.volume, bsdf,
							static_cast<const TriangleLight &>(*light), u1, u2, mneeSeedRay15rb,
							mlHeroSMSChainLength15ri, GetMLHeroWaveLengthAt(0u),
							sampleResult->pixelX, sampleResult->pixelY);
					}
					// 15ri END exact-length SMS probe call
					// The guarded constant emitter does not use u3 for its sampled position or radiance.
					if (mneeMeshFilmReceiver && shadowed15rb && shadowBsdf.GetMaterialType() == GLASS &&
							light->GetType() == TYPE_TRIANGLE && u3 < MNEE_MESH_FILM_SELECTION15rb) {
						const bool throughGlassReceiver = pathInfo.depth.depth == 2u;
						auto &meshFilm = mnee15rbMeshFilmCounters[throughGlassReceiver];
						const Spectrum *filmThroughput = throughGlassReceiver ?
							mlHeroContinuation15ev.tp : mlHeroLaneThroughput;
						if (mlHeroMNEEDiagnostic15rb)
							meshFilm.selected.fetch_add(1, std::memory_order_relaxed);
						const bool added = AddMNEE15rbMeshFilmSample(device, scene, bsdf,
							static_cast<const TriangleLight &>(*light), time, u1, u2, lightPickPdf,
							filmThroughput, throughGlassReceiver ? mlHeroContinuation15ev.count : mlHeroLaneCount,
							pathInfo.depth.depth, mneeAfterDispersionSnapshot, *sampleResult, mlHeroMNEEDiagnostic15rb);
						if (added && mlHeroMNEEDiagnostic15rb)
							meshFilm.added.fetch_add(1, std::memory_order_relaxed);
					}
					if (shadowed15rb && mlHeroMNEEDiagnostic15rb && mlHeroMNEEEye15rb &&
							useBSDFEVal && !hybridBackForwardEnable && !photonGICache &&
							light->GetType() == TYPE_TRIANGLE && shadowBsdf.GetMaterialType() == GLASS) {
						using Audit = MNEE15rbTriangleEndpointAudit;
						auto prefixExclusion = Audit::PDF_NOT_TESTED;
						if (pathInfo.depth.depth != 0u)
							prefixExclusion = Audit::PDF_INDIRECT;
						else if (bsdf.GetMaterialType() != MATTE)
							prefixExclusion = Audit::PDF_NON_MATTE;
						else if (bsdf.hitPoint.throughShadowTransparency)
							prefixExclusion = Audit::PDF_TRANSPARENT_PREFIX;
						else if (maxPathDepth.depth <= 3u || maxPathDepth.diffuseDepth <= 1u ||
								maxPathDepth.specularDepth <= 2u)
							prefixExclusion = Audit::PDF_DEPTH_LIMIT;
						const bool glassRR = mlHeroRRGlassEtaExperiment && mlHeroWavelengthCount > 1;
						const bool nativeRRInactive = MNEE15rbTwoGlassRRInactive(rrDepth, glassRR);
						RecordMNEE15rbTriangleEndpoint(device, scene, pathInfo.volume, bsdf,
							static_cast<const TriangleLight &>(*light), u1, u2, mneeSeedRay15rb,
							directPdfW, lightPickPdf, prefixExclusion,
							// 15rc BEGIN dispersion probe argument
							shadowBsdf.HasMLHeroGlassDispersion(),
							// 15rc END dispersion probe argument
							nativeRRInactive);
					}
					if (mneeLight) {
						mneeLight->tested.fetch_add(1, std::memory_order_relaxed);
						if (shadowed15rb) {
							mneeLight->blocked.fetch_add(1, std::memory_order_relaxed);
							if (shadowBsdf.GetMaterialType() == GLASS)
								mneeLight->nativeGlass.fetch_add(1, std::memory_order_relaxed);
							if (std::isfinite(mneeSeedRay15rb.maxt) &&
									mneeSeedRay15rb.maxt > mneeSeedRay15rb.mint)
							{
								const auto &sphereLight = *static_cast<const SphereLight *>(light.get());
								auto &counters = mnee15rbSphereEndpointCounters;
								const float sampledPdfA = static_cast<float>(sphereSample.pdfA);
								if (sampledPdfA > 0.f && std::isfinite(sampledPdfA)) {
									Point center;
									if (mlHeroMNEEDiagnostic15rb) {
										float centerData[3];
										sphereLight.GetPreprocessedData(nullptr, centerData, nullptr);
										center = Point(centerData);
										const Ray physicalSeed(bsdf.hitPoint.p, mneeSeedRay15rb.d,
											0.f, sphereSample.distance, mneeSeedRay15rb.time);
										auto &sphere = mneeSphereEndpoint15rb;
										sphere = CheckMNEE15rbSphereEndpoint(physicalSeed, center,
											sphereLight.radius, directPdfW, lightPickPdf);
										sphere.originalLightCos = sphereSample.cosine;
										sphere.originalLightPdfA = sampledPdfA * lightPickPdf;
										if (sphere.referenceLightPdfA >= 1000. * sphere.originalLightPdfA)
											counters.pdfRaised1000x.fetch_add(1ull, std::memory_order_relaxed);
									}
									counters.corrected.fetch_add(1ull, std::memory_order_relaxed);
									mneeActiveContribution15rb = mnee15rb::Run(
										device, scene, pathInfo.volume, bsdf, sphereLight,
										mneeSeedRay15rb, sphereSample.point, sphereSample.normal,
										sphereSample.cosine, sampledPdfA,
										true, GetMLHeroWaveLengthAt(0u), u3, directPdfW,
										lightPickPdf, lightRadiance,
										(mlHeroMNEEDiagnostic15rb && pathInfo.depth.depth == 0 &&
											!bsdf.IsShadowCatcher()) ?
											maxPathDepth.depth : 0u,
										&mneeActiveResult15rb, mnee15rbCurrentFilmRegion ?
											&mnee15rbCurrentFilmRegion->noProgressAudit : nullptr,
										mneePrimaryCameraRay, mneeVertexBudget, sms15sj::PrepareVertex);
									// Replay MNEE paths in SMS without adding them to the film.
									const auto *replayRegion = smsProfileSeedReplay ? &sms15sg::regions[std::size(sms15sg::regions) - 1] : &sms15sg::regions[0];
									if (mlHeroMNEEDiagnostic15rb && mneeActiveContribution15rb &&
											(smsProfileReflectedReplay ? sms15sg::eyePathReflectedInGlass :
												mneeActiveResult15rb.vertexCount == (smsProfileSeedReplay ? 6u : 10u)) &&
											sms15sg::current == replayRegion && u4 < 1.f / (smsProfileSeedReplay && !smsProfileReflectedReplay ? 512.f : 128.f)) {
										const auto slot = smsSphereReplayCount.fetch_add(1, std::memory_order_relaxed);
										if (slot < smsSphereReplaySamples.size()) {
											struct SpectralScope {
												SpectralScope() { slg::PushMLHeroTransportTLS15lx(); }
												~SpectralScope() { slg::PopMLHeroTransportTLS15lx(); }
											} spectralScope;
											auto &audit = smsSphereReplaySamples[slot];
											audit = {};
											audit.mixedEye = sms15sg::eyePathOtherScattering;
											audit.mneeInterfaces = mneeActiveResult15rb.vertexCount;
											audit.receiverMaterial = static_cast<unsigned>(bsdf.GetMaterialType());
											if (smsProfileReflectedReplay)
												audit.eyeEvents = sms15sg::eyePathEvents;
											mnee15rb::ChainScratch<mnee15rb::Vertex> storage(mneeVertexBudget);
											std::span chain(storage.data(), mneeVertexBudget);
											Spectrum transmission;
											const Point endpoint = sphereSample.point;
											const bool solved = FindSMS15rnPath(device, scene, bsdf, pathInfo.volume,
												std::numeric_limits<unsigned>::max(), endpoint, mneeSeedRay15rb,
												GetMLHeroWaveLengthAt(0u), chain, transmission, nullptr, true, nullptr, true, nullptr, &audit);
											if (audit.faceReplay == SMSFaceReplay::Valid)
												audit.retryDirectionDelta = (audit.retryDirection - mneeActiveResult15rb.receiverDirection).Length();
											if (smsProfileSeedReplay && solved) {
												const Point &origin = bsdf.hitPoint.p;
												audit.receiverDirectionDelta = (Normalize(chain.front().p - origin) - mneeActiveResult15rb.receiverDirection).Length();
												float dx, jacobian, geometry;
												audit.transferValid = mnee15rb::ComputeTransferDiagnostics(chain.size(), chain.data(), origin, endpoint,
													sphereSample.normal, true, &dx, &jacobian, &geometry, true) == mnee15rb::TRANSFER_OK;
												if (audit.transferValid && mneeActiveResult15rb.geometryFactor > 0.f) {
													audit.geometryRatio = geometry / mneeActiveResult15rb.geometryFactor;
													if (mneeActiveResult15rb.dx1DxLight > 0.f && dx > 0.f) {
														audit.transferDeterminantRatio = dx / mneeActiveResult15rb.dx1DxLight;
														audit.firstCosineRatio = audit.geometryRatio / audit.transferDeterminantRatio;
													}
													AuditSMSProfileGeometry(device, scene, bsdf, pathInfo.volume, mneeSeedRay15rb.time,
														GetMLHeroWaveLengthAt(0u), center, sphereLight.radius, endpoint, chain, geometry, audit);
												}
												if (mneeActiveResult15rb.glassTransmission.Y() > 0.f)
													audit.transmissionRatio = transmission.Y() / mneeActiveResult15rb.glassTransmission.Y();
											}
										}
									}
									if (auto *region = mnee15rbCurrentFilmRegion) {
										region->solverAttempts.fetch_add(1, std::memory_order_relaxed);
										if (mneeActiveResult15rb.solverConverged)
											region->converged.fetch_add(1, std::memory_order_relaxed);
										if (mneeActiveResult15rb.solverNoProgress)
											region->noProgress.fetch_add(1, std::memory_order_relaxed);
									}
								} else {
									counters.rejected.fetch_add(1ull, std::memory_order_relaxed);
								}
							}
							else
								mneeLight->invalidSegment.fetch_add(1, std::memory_order_relaxed);
						}
					}
					if (shadowed15rb && mneeActiveContribution15rb &&
							!bsdf.IsShadowCatcher()) {
						if (mlHeroMNEEDiagnostic15rb)
							RecordMNEE15rbLTSupport(mneeActiveResult15rb, pathInfo, bsdf, maxPathDepth.depth);
						if (hybridBackForwardEnable) {
							if (mneeActiveResult15rb.vertexCount <= mnee15rbCoverage.size())
								mnee15rbCoverage[mneeActiveResult15rb.vertexCount - 1].hybridEyeCandidates.fetch_add(
									1ull, std::memory_order_relaxed);
						} else {
							if (mlHeroMNEEDiagnostic15rb) {
								AtomicMaxMNEE15rb(mnee15sfLongestLight, mneeActiveResult15rb.vertexCount);
								if (mneeActiveResult15rb.vertexCount > mnee15rb::MAX_VERTICES)
									mnee15sfLongAdded.fetch_add(1u, std::memory_order_relaxed);
								RecordMNEE15rbEyeCoverage(mneeActiveResult15rb.vertexCount, pathInfo);
								RecordMNEE15rbEstimatorAudit(mneeActiveResult15rb, mneeSphereEndpoint15rb);
								if (sampleResult->firstPathVertex && bsdf.GetMaterialType() == MATTE)
									RecordMNEE15rbGlassColorProbe(mneeActiveResult15rb);
							}
							Spectrum spectralFilm;
							unsigned tintedInterfaces = 0;
							const auto spectralOutcome = EvaluateMNEE15rbSpectralFilm(mneeActiveResult15rb,
								bsdf, pathInfo, sampleResult->firstPathVertex, mneeAfterDispersionSnapshot,
								pathThroughput, lightRadiance, spectralFilm, tintedInterfaces, mlHeroMNEEDiagnostic15rb);
							const bool spectralApplied = spectralOutcome == MNEE_SPECTRAL_APPLIED;
							const auto pathClass = pathInfo.depth.depth < 4u ? MNEE_SPLIT_DEPTH2_REFLECTION :
								(mlHeroContinuation15ev.collapsed ? MNEE_SPLIT_DEEP_COLLAPSED : MNEE_SPLIT_DEEP_PACKET);
							if (spectralApplied) {
								sampleResult->AddDirectLight(light->GetID(), mneeActiveResult15rb.receiverEvent,
									Spectrum(1.f), spectralFilm, 1.f);
								// A later snapshot will already contain any contribution made
								// before it. Only register CIE additions made after the snapshot.
								if (mneeAfterDispersionSnapshot) {
									const unsigned group = light->GetID();
									auto *probe = ClaimMNEE15rbSplitProbe(group, pathClass);
									const auto &cie = mlHeroContinuation15ev.cieRadiance;
									const Spectrum cieBefore = probe && group < cie.size() ? cie[group] : Spectrum();
									MLHeroPathContinuationRecord15ev(light->GetID(), spectralFilm);
									if (probe) {
										++probe->contributions;
										probe->mneeRgb += spectralFilm;
										for (unsigned c = 0; c < 3; ++c) {
											const double inserted = static_cast<double>(cie[group].c[c]) - cieBefore.c[c];
											probe->maxCieInsertError = std::max(probe->maxCieInsertError,
												std::abs(inserted - spectralFilm.c[c]));
										}
									}
								}
							} else {
								sampleResult->AddDirectLight(light->GetID(), mneeActiveResult15rb.receiverEvent,
									pathThroughput, mneeActiveResult15rb.incomingRadiance, 1.f);
							}
							// 15sg BEGIN sum sphere MNEE contributions in the same regions
							if (sms15sg::current) {
								sms15sg::current->mneeAdded.fetch_add(1, std::memory_order_relaxed);
								const Spectrum rgb = spectralApplied ? spectralFilm : pathThroughput * mneeActiveResult15rb.incomingRadiance;
								AtomicAddMNEE15rb(sms15sg::current->mneeY, rgb.Y());
								sms15sg::current->RecordChain(false, mneeActiveResult15rb.vertexCount, rgb.Y());
							}
							// 15sg END sum sphere MNEE contributions in the same regions
							if (auto *region = mnee15rbCurrentFilmRegion) {
								region->contributed.fetch_add(1, std::memory_order_relaxed);
								region->spectralOutcomes[spectralOutcome].fetch_add(1, std::memory_order_relaxed);
								const Spectrum legacy = pathThroughput * mneeActiveResult15rb.incomingRadiance;
								const float legacyY = legacy.Y();
								const float filmY = spectralApplied ? spectralFilm.Y() : legacyY;
								AtomicAddMNEE15rb(region->mneeY, filmY);
								if (spectralOutcome == MNEE_SPECTRAL_INDIRECT)
									RecordMNEE15rbIndirectPrefix(*region, pathInfo, bsdf, mneeActiveResult15rb,
										mlHeroLaneThroughput, mlHeroLaneCount, mlHeroPacketValid, legacyY);
								if (spectralApplied) {
									if (tintedInterfaces)
										region->tintedGlassApplied.fetch_add(1, std::memory_order_relaxed);
									if (pathClass == MNEE_SPLIT_DEEP_PACKET) {
										region->indirectDeepPacketReflect.fetch_add(1, std::memory_order_relaxed);
									} else if (pathClass == MNEE_SPLIT_DEEP_COLLAPSED) {
										auto &counter = (pathInfo.lastBSDFEvent & TRANSMIT) ?
											region->indirectDeepCollapsedTransmit : region->indirectDeepCollapsedReflect;
										counter.fetch_add(1, std::memory_order_relaxed);
									} else if (!sampleResult->firstPathVertex) {
										auto &counter = mneeAfterDispersionSnapshot ?
											region->indirectReflectionAfterSnapshot : region->indirectReflectionBeforeSnapshot;
										counter.fetch_add(1, std::memory_order_relaxed);
									}
									auto &band = region->pairedBands[MNEE15rbSpectralBandIndex(GetMLHeroWaveLengthAt(0u))];
									band.samples.fetch_add(1, std::memory_order_relaxed);
									AtomicAddMNEE15rb(band.rgbY, legacyY);
									AtomicAddMNEE15rb(band.spectralY, filmY);
								}
							}
							return ILLUMINATED;
						}
					}
					if (!shadowed15rb) {
						// Add the light contribution only if it is not a shadow catcher
						// (because, if the light is visible, the material will be
						// transparent in the case of a shadow catcher).

						if (!bsdf.IsShadowCatcher()) {
							// I'm ignoring volume emission because it is not sampled in
							// direct light step.
							const float directLightSamplingPdfW = directPdfW * lightPickPdf;
							const float factor = 1.f / directLightSamplingPdfW;


                            // 15fm: native CPU PATH uses raw directional PDFs in both
                            // NEE and DirectHit. RR is compensated in throughput.
                            // BAKE proposals and hybrid light tracing keep their baseline.
                            // 15fm BEGIN live PDF policy
                            const bool rawPathMIS15fm = useBSDFEVal && (!hybridBackForwardEnable ||
                                (mlHeroRRCPUPath15fz && mlHeroHybridMISRawExperiment15px));
                            if(mlHeroState15fh.enabled && mlHeroRRCPUPath15fz && hybridBackForwardEnable) {
                                ++mlHeroEyeHybrid15pv.dls;
                                mlHeroEyeHybrid15pv.dlsAdjusted+=!rawPathMIS15fm && directLightDepthInfo.GetRRDepth()>=rrDepth;
                                mlHeroEyeHybrid15pv.dlsInvalid+=!std::isfinite(bsdfPdfW)||bsdfPdfW<0.f;
                            }
    if (mlHeroState15fh.enabled) MLHeroRRAudit15fk(7,directLightDepthInfo.GetRRDepth(),bsdf.GetMaterialType(),event,bsdfEval,bsdfPdfW,0.f,rrImportanceCap,RenderEngine::RussianRouletteProb(bsdfEval,rrImportanceCap),(!rawPathMIS15fm && directLightDepthInfo.GetRRDepth() >= rrDepth),(!rawPathMIS15fm && directLightDepthInfo.GetRRDepth() >= rrDepth),false);
                            if (pathGuide)
                                bsdfPdfW = pathGuide->Pdf(shadowRay.d, bsdfPdfW);
                            const float rawForwardPdf15fl=bsdfPdfW;
							if (!rawPathMIS15fm && directLightDepthInfo.GetRRDepth() >= rrDepth) {
								// Russian Roulette
								bsdfPdfW *= RenderEngine::RussianRouletteProb(bsdfEval, rrImportanceCap);
							}

                            // 15fm END live PDF policy
							// Account for material transparency
							bsdfPdfW *= light->GetAvgPassThroughTransparency();

							// MIS between direct light sampling and BSDF sampling
							//
							// Note: I have to avoid MIS on the last path vertex
                            const bool sphereMIS = !analyticSphereLights.empty() && useBSDFEVal &&
                                PathMISSphere(*light) && SupportsSphereMIS(bsdf, mlHeroEnabled,
                                    mlHeroMNEEEye15rb || mlHeroSMSCombined15rq || mlHeroSMSReflection15td);
							const bool misEnabled = !sampleResult->lastPathVertex &&
                                (sphereMIS || ((light->IsEnvironmental() || light->IsIntersectable()) &&
                                    CheckDirectHitVisibilityFlags(*light, directLightDepthInfo, event))) &&
								!shadowBsdf.hitPoint.throughShadowTransparency;

							if (misEnabled && pathGuide && cpuPathGuidingFloorAudit)
								cpuPathGuidingFloorAudit->ThreadCounters().competingMIS.fetch_add(1, std::memory_order_relaxed);
                            float weight = 1.f;
                            if (misEnabled)
                                weight = sphereMIS ? static_cast<float>(MLHeroMISWeight15pw(directLightSamplingPdfW, bsdfPdfW)) :
                                    PowerHeuristic(directLightSamplingPdfW, bsdfPdfW);
							// Analytic-light NEE competes with the Metal2 offset proposal.
							if (smsMetalReceiver && mlHeroPacketValid && event == (GLOSSY | REFLECT) &&
									SMSMetalLight15tc(light->GetType()) && connectionThroughput == Spectrum(1.f) &&
									shadowRay.mint == mneeSeedRay15rb.mint && !volInfo.HasCurrentVolume() &&
									volInfo.GetListSize() == 0u) {
								weight = SMSMetalNativeWeight15ta(device, scene, static_cast<const PointLight &>(*light),
									time, *smsMetalReceiver, smsMetalReceiverPdf, bsdf, lightPickPdf,
									mneeSeedRay15rb, mlHeroLaneCount);
								if (weight < 1.f && mlHeroMNEEDiagnostic15rb)
									(light->GetType() == TYPE_SPHERE ? smsMetalSphereNative15tc : smsMetalNative15ta)
										.fetch_add(1u, std::memory_order_relaxed);
							}
                            if(mlHeroState15fh.enabled && mlHeroRRCPUPath15fz && hybridBackForwardEnable) {
                                const bool adjusted=!rawPathMIS15fm && directLightDepthInfo.GetRRDepth()>=rrDepth;
                                const double q=adjusted?RenderEngine::RussianRouletteProb(bsdfEval,rrImportanceCap):1.;
                                const double raw=static_cast<double>(rawForwardPdf15fl)*light->GetAvgPassThroughTransparency();
                                const double dl=directLightSamplingPdfW;
                                const bool valid=misEnabled && std::isfinite(raw) && raw>=0. &&
                                    std::isfinite(dl) && dl>0. && std::isfinite(q) && q>=0. && q<=1.;
                                const double ref=valid?MLHeroMISWeight15pw(dl,raw):0.;
                                MLHeroMISRecord15pw(0u,directLightDepthInfo.depth,valid,
                                    adjusted,adjusted,q,weight,ref);
                            }
                            if(mlHeroState15fh.enabled) {
                                unsigned skip15fl=MLHeroTerminalLightGuard15fl(*light,time);
                                if(bsdf.GetMaterialType()!=MATTE && bsdf.GetMaterialType()!=MATTETRANSLUCENT)skip15fl=3u;
                                if(!misEnabled || !useBSDFEVal || bsdf.IsShadowCatcher())skip15fl=1u;
                                else if(lightStrategy.GetType()==TYPE_DLS_CACHE)skip15fl=4u;
                                else if(bsdf.IsVolume())skip15fl=5u;
                                MLHeroTerminalMIS15fl(0u,directLightDepthInfo.GetRRDepth(),bsdf.GetMaterialType(),
                                    event,light->GetID(),skip15fl,weight,rawForwardPdf15fl,bsdfPdfW,
                                    directPdfW,0.,0.,1.,0.,0.,0.,lightPickPdf);
                            }
							const Spectrum incomingRadiance = bsdfEval * (weight * factor) * connectionThroughput * lightRadiance;
                            const Spectrum classicContribution15ev = pathThroughput * incomingRadiance;
                            Spectrum continuationContribution15ev;
                            // NEE uses f*cos here. Only the MIS competitor uses the continuation density.
                            const float spectralComponentPdf = mlHeroRRCPUPath15fz && useBSDFEVal &&
                                bsdf.GetMaterialType() == GLOSSY2 ? 1.f : bsdfPdfW;
                            const bool useContinuation15ev = MLHeroPathContinuationEndpoint15ev("DLS", pathInfo.depth.depth,
                                &continuationContribution15ev, classicContribution15ev, lightRadiance, weight * factor,
                                connectionThroughput, &bsdf, &shadowRay.d, event, spectralComponentPdf, bsdfEval);
                            bool usePacketContribution15ev = false;
                            Spectrum packetContribution15ev;
                            float laneScalar15ev[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                            bool supported15ev = false;

                            if (mlHeroEnabled && mlHeroLaneThroughput && mlHeroPacketValid) {
                                const bool connScalar15ev = MLHeroPathIsScalarSpectrum15ev(connectionThroughput);
                                const bool bsdfScalar15ev = MLHeroPathIsScalarSpectrum15ev(bsdfEval);
                                const bool matte15ev = (bsdf.GetMaterialType() == MATTE) &&
                                    (event & DIFFUSE) && (event & REFLECT) && !(event & SPECULAR);
                                const bool glossy215ev = (bsdf.GetMaterialType() == GLOSSY2) &&
                                    (event & REFLECT) && !(event & SPECULAR);
                                const Spectrum matteKd15ev = matte15ev ? bsdf.Albedo().Clamp(0.f, 1.f) : Spectrum();
                                float matteFitError15ev = 0.f;
                                float matteProbe15ev = 0.f;
                                const bool matteFit15ev = matte15ev && MLHeroPathMatteLaneMultiplier15ev(
                                    matteKd15ev, bsdfEval, GetMLHeroWaveLengthAt(0), &matteProbe15ev, &matteFitError15ev);
                                float glossy2FitError15ev = 0.f;
                                float glossy2Probe15ev = 0.f;
                                const bool glossy2Fit15ev = glossy215ev && MLHeroPathGlossy2LaneMultiplier15ev(
                                    bsdf, shadowRay.d, spectralComponentPdf, event, bsdfEval, GetMLHeroWaveLengthAt(0),
                                    &glossy2Probe15ev, &glossy2FitError15ev);
                                const bool metal215ev = bsdf.GetMaterialType() == METAL2;
                                bool metal2LaneOK15ev[8] = {};
                                float metal2LaneValue15ev[8] = {};
                                const bool metal2Fit15ev = metal215ev && MLHeroPathMetal2Lanes15ev(
                                    bsdf, shadowRay.d, false, mlHeroLaneCount, 1.f,
                                    metal2LaneOK15ev, metal2LaneValue15ev);
// 15fg BEGIN
                                const bool translucent15fg = useBSDFEVal && bsdf.GetMaterialType() == MATTETRANSLUCENT;
                                float translucentFactors15fg[8] = {};
                                const bool translucentFit15fg = translucent15fg && MLHeroPathTranslucentLanes15fg(
                                    bsdf,shadowRay.d,event,false,mlHeroLaneCount,1.f,
                                    mlHeroGenericReflectanceCompensation,1u,translucentFactors15fg);
// 15fg END
                                supported15ev = connScalar15ev && (translucent15fg ? translucentFit15fg :
                                    (metal215ev ? metal2Fit15ev : (bsdfScalar15ev || matteFit15ev || glossy2Fit15ev)));

                                if (supported15ev) {
                                    const float conn15ev = (connectionThroughput.c[0] + connectionThroughput.c[1] + connectionThroughput.c[2]) / 3.f;
                                    const float bsdfScalarValue15ev = (bsdfEval.c[0] + bsdfEval.c[1] + bsdfEval.c[2]) / 3.f;
                                    for (u_int lane15ev = 0; lane15ev < mlHeroLaneCount; ++lane15ev) {
                                        const float lambda15ev = GetMLHeroWaveLengthAt(lane15ev);
                                        float bsdfLane15ev = bsdfScalarValue15ev;
// 15fg BEGIN
                                        if (translucentFit15fg)
                                            bsdfLane15ev = translucentFactors15fg[lane15ev];
                                        else
// 15fg END
                                        if (metal2Fit15ev)
                                            bsdfLane15ev = metal2LaneValue15ev[lane15ev];
                                        else if (matteFit15ev)
                                            MLHeroPathMatteLaneMultiplier15ev(matteKd15ev, bsdfEval, lambda15ev, &bsdfLane15ev);
                                        else if (glossy2Fit15ev)
                                            MLHeroPathGlossy2LaneMultiplier15ev(bsdf, shadowRay.d, spectralComponentPdf, event,
                                                bsdfEval, lambda15ev, &bsdfLane15ev);
                                        const float lightLane15ev = MLHeroPathRGBIllumSample15ev(lightRadiance, lambda15ev);
                                        laneScalar15ev[lane15ev] = mlHeroLaneThroughput[lane15ev].c[0] *
                                            bsdfLane15ev * (weight * factor) * conn15ev * lightLane15ev;
                                    }
                                    packetContribution15ev = MLHeroPathReconstructEndpoint15ev(
                                        mlHeroLaneCount, laneScalar15ev, true);
                                    usePacketContribution15ev = true;
                                    mlHeroPathEndpointDLS15ev.fetch_add(1ull, std::memory_order_relaxed);
                                } else
                                    mlHeroPathEndpointUnsupported15ev.fetch_add(1ull, std::memory_order_relaxed);

                                if (metal215ev)
                                    MLHeroPathLogMetal2Audit15ev("DLS", bsdf, false,
                                        mlHeroPacketValid, mlHeroPacketValid, true, supported15ev,
                                        supported15ev ? "METAL2_SPECTRAL_DLS" : "METAL2_DLS_FALLBACK",
                                        1.f, mlHeroLaneCount, metal2LaneOK15ev, metal2LaneValue15ev,
                                        nullptr, nullptr);
                                MLHeroPathLogEndpoint15ev("DLS", classicContribution15ev,
                                    mlHeroLaneCount, laneScalar15ev, supported15ev);
                            }

                            if (useContinuation15ev) {
                                sampleResult->AddDirectLight(light->GetID(), event, Spectrum(1.f), continuationContribution15ev, 1.f);
                                MLHeroPathContinuationRecord15ev(light->GetID(), continuationContribution15ev);
// 15fg BEGIN
                                if (bsdf.GetMaterialType()==MATTETRANSLUCENT)
                                    MLHeroPathTranslucentApplied15fg(3u,event,&continuationContribution15ev,1u,false);
// 15fg END

                            } else if (usePacketContribution15ev) {
                                sampleResult->AddDirectLight(light->GetID(), event, Spectrum(1.f), packetContribution15ev, 1.f);
// 15fg BEGIN
                                if (useBSDFEVal && bsdf.GetMaterialType()==MATTETRANSLUCENT)
                                    MLHeroPathTranslucentApplied15fg(1u,event,&packetContribution15ev,1u,false);
// 15fg END
                            }
                            else
                                sampleResult->AddDirectLight(light->GetID(), event, pathThroughput, incomingRadiance, 1.f);

// 15fh BEGIN diagnostic-only
                            MLHeroRecord15fh(pathInfo.depth.depth==0?0u:1u,
                                useContinuation15ev?continuationContribution15ev:
                                    (usePacketContribution15ev?packetContribution15ev:classicContribution15ev),
                                useContinuation15ev||usePacketContribution15ev,pathInfo.depth.depth+1u);
// 15fh END
							// The first path vertex is not handled by AddDirectLight(). This is valid
							// for irradiance AOV only if it is not a SPECULAR material.
							//
							// Note: irradiance samples the light sources only here (i.e. no
							// direct hit, no MIS, it would be useless)
							//
							// Note: RR is ignored here because it can not happen on first path vertex
							if ((sampleResult->firstPathVertex) && !(bsdf.GetEventTypes() & SPECULAR))
								sampleResult->irradiance =
										(INV_PI * fabsf(Dot(bsdf.hitPoint.shadeN, shadowRay.d)) *
										factor) * connectionThroughput * lightRadiance;
						}

						return ILLUMINATED;
					} else
						return SHADOWED; 
				}
			}
		}
	}

	return NOT_VISIBLE;
}

bool PathTracer::CheckDirectHitVisibilityFlags(LightSourceConstRef lightSource, const PathDepthInfo &depthInfo,
		const BSDFEvent lastBSDFEvent) const {
	if (depthInfo.depth == 0)
		return true;

	if ((lastBSDFEvent & DIFFUSE) && lightSource.IsVisibleIndirectDiffuse())
		return true;
	if ((lastBSDFEvent & GLOSSY) && lightSource.IsVisibleIndirectGlossy())
		return true;
	if ((lastBSDFEvent & SPECULAR) && lightSource.IsVisibleIndirectSpecular())
		return true;

	return false;
}

void PathTracer::AddAnalyticSphereHits(IntersectionDevice *device, SceneConstRef scene,
        const EyePathInfo &pathInfo, const Ray &originalRay, const Ray &tracedRay,
        const Point &receiver, const float passThrough, const Spectrum &pathThroughput,
        const Spectrum *laneThroughput, const u_int laneCount, const bool packetValid,
        SampleResult &sample) const {
    // Analytic lights are additive emitters. They neither occlude each other nor
    // replace the mesh surface that determines path continuation and the AOVs.
    Ray segment = originalRay;
    segment.maxt = tracedRay.maxt;
    const auto &strategy = scene.GetLightSources().GetIlluminateLightStrategy();
    for (const auto *sphere : analyticSphereLights) {
        double distance;
        if (!sphere->IntersectEmission(segment, receiver, distance))
            continue;

        Spectrum connection(1.f);
        if (tracedRay.mint != originalRay.mint) {
            // Trace the same sequence of surface cutouts only up to the emitter.
            // Transparent geometry beyond the light must not attenuate this hit.
            Ray visibility = originalRay;
            visibility.maxt = std::nextafter(static_cast<float>(distance), 0.f);
            RayHit blocker;
            BSDF blockerBSDF;
            PathVolumeInfo volume = pathInfo.volume;
            if (scene.Intersect(device, EYE_RAY | (sample.firstPathVertex ? CAMERA_RAY : INDIRECT_RAY),
                    &volume, passThrough, &visibility, &blocker, &blockerBSDF,
                    &connection, nullptr, nullptr))
                continue;
        }

        const Spectrum emission = sphere->EvaluateEmission(-segment.d);
        if (emission.Black() || connection.Black())
            continue;

        float weight = 1.f;
        if (pathInfo.depth.depth > 0u && !(pathInfo.lastBSDFEvent & SPECULAR)) {
            const double pdf = sphere->DirectPdfW(receiver);
            if (pdf > 0. && pdf <= std::numeric_limits<float>::max()) {
                const float choose = strategy.SampleLightPdf(*sphere, receiver, pathInfo.lastShadeN, pathInfo.lastFromVolume);
                weight = static_cast<float>(MLHeroMISWeight15pw(pathInfo.lastBSDFPdfW,
                    static_cast<float>(pdf) * choose));
            }
        }

        const Spectrum classic = pathThroughput * connection * (weight * emission);
        Spectrum result;
        const bool usesContinuation = MLHeroPathContinuationEndpoint15ev("SPHERE", pathInfo.depth.depth,
            &result, classic, emission, weight, connection);
        const bool usesPacket = !usesContinuation && mlHeroEnabled && packetValid &&
            MLHeroPathIsScalarSpectrum15ev(connection);
        if (!usesContinuation) {
            result = classic;
            if (usesPacket) {
                float lanes[8]{};
                for (u_int i = 0; i < laneCount; ++i)
                    lanes[i] = laneThroughput[i].c[0] * connection.c[0] * weight *
                        MLHeroPathRGBIllumSample15ev(emission, GetMLHeroWaveLengthAt(i));
                result = MLHeroPathReconstructEndpoint15ev(laneCount, lanes, true);
            }
        }
        sample.AddEmission(sphere->GetID(), Spectrum(1.f), result);
        if (usesContinuation)
            MLHeroPathContinuationRecord15ev(sphere->GetID(), result);
        MLHeroRecord15fh(MLHeroHitBucket15fh(pathInfo.depth.depth), result,
            usesContinuation || usesPacket, pathInfo.depth.depth);
    }
}

void PathTracer::DirectHitFiniteLight(IntersectionDevice *device, SceneConstRef scene,
		const EyePathInfo &pathInfo,
		const Spectrum &pathThroughput, const Ray &ray,
		const float distance, const BSDF &bsdf,
		SampleResult *sampleResult, const Spectrum *mlHeroLaneThroughput,
		const u_int mlHeroLaneCount, const bool mlHeroPacketValid,
		const MNEE15rbNativeMeshPrefix *nativeMeshPrefix,
		cpupathguiding::StackLightTrace *stackLightTrace) const {

	auto lightSource = bsdf.GetLightSource();

	// Check if the light source is visible according the settings
	if (!CheckDirectHitVisibilityFlags(*lightSource, pathInfo.depth, pathInfo.lastBSDFEvent) ||
			// If the material is shadow transparent, Direct Light sampling
			// will take care of transporting all emitted light
			bsdf.hitPoint.throughShadowTransparency)
		return;

	float directPdfA;
	const Spectrum emittedRadiance = bsdf.GetEmittedRadiance(&directPdfA);

	if (!emittedRadiance.Black()) {
		if(mlHeroState15fh.enabled && mlHeroRRCPUPath15fz && hybridBackForwardEnable) {
			if(pathInfo.lastBSDFEvent & SPECULAR)++mlHeroEyeHybrid15pv.finiteSpecular;
			else ++mlHeroEyeHybrid15pv.finiteOther;
		}
		float weight;
		if (!(pathInfo.lastBSDFEvent & SPECULAR)) {
			auto& lightStrategy = scene.GetLightSources().GetIlluminateLightStrategy();
			const float lightPickProb = lightStrategy.SampleLightPdf(
				*lightSource,
				ray.o, pathInfo.lastShadeN, pathInfo.lastFromVolume);

			// This is a specific check to avoid fireflies with DLSC
			if ((lightPickProb == 0.f) && lightSource->IsDirectLightSamplingEnabled() &&
					(lightStrategy.GetType() == TYPE_DLS_CACHE))
				return;

			const float directPdfW = PdfAtoW(directPdfA, distance,
					AbsDot(bsdf.hitPoint.fixedDir, bsdf.hitPoint.shadeN));

			// MIS between BSDF sampling and direct light sampling
			weight = PowerHeuristic(pathInfo.lastBSDFPdfW * lightSource->GetAvgPassThroughTransparency(), directPdfW * lightPickProb);
			if(mlHeroState15fh.enabled && mlHeroRRCPUPath15fz && hybridBackForwardEnable) {
				const auto &prev=mlHeroHybridPrevious15pw;
				const bool matches=prev.available && prev.rawPdf==pathInfo.lastBSDFPdfW && prev.depth==pathInfo.depth.depth;
				if(!prev.available)++mlHeroHybridMIS15pw.previousUnavailable[1];
				else if(!matches)++mlHeroHybridMIS15pw.previousMismatch[1];
				const double pdf=pathInfo.lastBSDFPdfW*lightSource->GetAvgPassThroughTransparency();
				const double lightPdf=directPdfW*lightPickProb;
				const bool valid=matches && std::isfinite(pdf) && pdf>=0. && std::isfinite(lightPdf) && lightPdf>=0. && (pdf>0.||lightPdf>0.);
				const double ref=valid?MLHeroMISWeight15pw(pdf*prev.q,lightPdf):0.;
				MLHeroMISRecord15pw(1u,pathInfo.depth.depth,valid,prev.nativeRR,prev.nativeRR,prev.q,weight,ref);
			}
		} else
			weight = 1.f;

        std::optional<MNEE15rbNativeMeshFallback> fallback;
        const bool primaryDispersive = nativeMeshPrefix && nativeMeshPrefix->receiverDepth == 0u &&
            nativeMeshPrefix->lightDispersive;
        const bool heroOnlyNative = nativeMeshPrefix &&
            (nativeMeshPrefix->cameraHeroOnly || nativeMeshPrefix->lightDispersive);
        const bool meshPacketMatches = heroOnlyNative ?
            (mlHeroContinuation15ev.collapsed && mlHeroContinuation15ev.count == 1u) :
            (!mlHeroContinuation15ev.collapsed && mlHeroContinuation15ev.count == mlHeroLaneCount);
        if (nativeMeshPrefix && nativeMeshPrefix->filmEligible &&
                lightSource->GetType() == TYPE_TRIANGLE && (pathInfo.lastBSDFEvent & SPECULAR) &&
                mlHeroContinuation15ev.active && mlHeroContinuation15ev.valid && meshPacketMatches) {
            auto &meshFilm = mnee15rbMeshFilmCounters[nativeMeshPrefix->receiverDepth == 2u];
            if (mlHeroMNEEDiagnostic15rb)
                meshFilm.nativeEligible.fetch_add(1, std::memory_order_relaxed);
            const auto &triangle = static_cast<const TriangleLight &>(*lightSource);
            if (mlHeroMNEEDiagnostic15rb && (nativeMeshPrefix->receiverDepth == 2u
                    // 15re BEGIN dispersive fallback capture
                    || primaryDispersive
                    // 15re END dispersive fallback capture
                    )) {
                fallback.emplace();
                fallback->mesh = triangle.meshIndex;
                fallback->triangle = triangle.triangleIndex;
            }
            // 15rd BEGIN dispersive native hit count
            const bool auditDispersion = mlHeroMNEEDiagnostic15rb && primaryDispersive;
            if (auditDispersion)
                mnee15rdDispersiveEligible.fetch_add(1, std::memory_order_relaxed);
            // 15rd END dispersive native hit count
            weight = MNEE15rbNativeMeshFilmWeight(device, scene, *nativeMeshPrefix, bsdf,
                triangle, directPdfA, mlHeroContinuation15ev.count,
                // 15rd BEGIN dispersive replay audit argument
                auditDispersion ? &mnee15rdDispersivePdfAudit : nullptr,
                // 15rd END dispersive replay audit argument
                // 15rg BEGIN dispersive Matte audit argument
                mlHeroMNEEDiagnostic15rb,
                // 15rg END dispersive Matte audit argument
                fallback ? &*fallback : nullptr);
            if (weight < 1.f && mlHeroMNEEDiagnostic15rb)
                meshFilm.nativeWeighted.fetch_add(1, std::memory_order_relaxed);
            // 15rd BEGIN dispersive weighted hit count
            if (auditDispersion && weight < 1.f)
                mnee15rdDispersiveWeighted.fetch_add(1, std::memory_order_relaxed);
            // 15rd END dispersive weighted hit count
        }

        const Spectrum classicContribution15ev = pathThroughput * (weight * emittedRadiance);
        Spectrum continuationContribution15ev;
        const bool useContinuation15ev = MLHeroPathContinuationEndpoint15ev("FINITE", pathInfo.depth.depth,
            &continuationContribution15ev, classicContribution15ev, emittedRadiance, weight, Spectrum(1.f));
        bool usePacketContribution15ev = false;
        Spectrum packetContribution15ev;
        if (mlHeroEnabled && mlHeroLaneThroughput && mlHeroPacketValid) {
            float laneScalar15ev[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (u_int lane15ev = 0; lane15ev < mlHeroLaneCount; ++lane15ev) {
                const float lambda15ev = GetMLHeroWaveLengthAt(lane15ev);
                laneScalar15ev[lane15ev] = mlHeroLaneThroughput[lane15ev].c[0] * weight *
                    MLHeroPathRGBIllumSample15ev(emittedRadiance, lambda15ev);
            }
            packetContribution15ev = MLHeroPathReconstructEndpoint15ev(
                mlHeroLaneCount, laneScalar15ev, true);
            usePacketContribution15ev = true;
            mlHeroPathEndpointFinite15ev.fetch_add(1ull, std::memory_order_relaxed);
            MLHeroPathLogEndpoint15ev("FINITE", classicContribution15ev,
                mlHeroLaneCount, laneScalar15ev, true);
        }

        if (useContinuation15ev) {
            sampleResult->AddEmission(bsdf.GetLightID(), Spectrum(1.f), continuationContribution15ev);
            MLHeroPathContinuationRecord15ev(bsdf.GetLightID(), continuationContribution15ev);
        } else if (usePacketContribution15ev)
            sampleResult->AddEmission(bsdf.GetLightID(), Spectrum(1.f), packetContribution15ev);
        else
            sampleResult->AddEmission(bsdf.GetLightID(), pathThroughput, weight * emittedRadiance);
        const Spectrum &contribution = useContinuation15ev ? continuationContribution15ev :
            (usePacketContribution15ev ? packetContribution15ev : classicContribution15ev);
		if (stackLightTrace)
			*stackLightTrace = {emittedRadiance, weight, AbsDot(bsdf.hitPoint.fixedDir, bsdf.hitPoint.shadeN),
				useContinuation15ev ? 3u : (usePacketContribution15ev ? 2u : 1u)};
        if (fallback && weight == 1.f) {
            auto &fallbacks =
                // 15re BEGIN dispersive fallback routing
                primaryDispersive ? mnee15reNativeMeshFallbacks :
                // 15re END dispersive fallback routing
                mnee15rbNativeMeshFallbacks;
            const auto index = fallbacks.count.fetch_add(1, std::memory_order_relaxed);
            if (index < fallbacks.hits.size()) {
                fallback->pixelX = sampleResult->pixelX;
                fallback->pixelY = sampleResult->pixelY;
                fallback->wavelengthNm = GetMLHeroWaveLengthAt(0u);
                fallback->contributionY = contribution.Y();
                if (fallback->topologyCheck) {
                    for (unsigned i = 0; i < nativeMeshPrefix->glass.size(); ++i) {
                        const auto &native = nativeMeshPrefix->glass[i];
                        fallback->nativeGlass[i] = {native.hit.meshIndex, native.hit.triangleIndex,
                            native.ray(native.hit.t), Vector(native.geometryNormal), i == 0u};
                    }
                }
                fallbacks.hits[index] = *fallback;
            }
        }
        if (mlHeroMNEEDiagnostic15rb && nativeMeshPrefix && nativeMeshPrefix->receiverDepth == 0u &&
                lightSource->GetType() == TYPE_TRIANGLE)
            RecordMNEE15rbNativeMeshHit(device, scene, *nativeMeshPrefix, bsdf,
                static_cast<const TriangleLight &>(*lightSource), directPdfA, *sampleResult, contribution);
// 15fh BEGIN diagnostic-only
        MLHeroRecord15fh(MLHeroHitBucket15fh(pathInfo.depth.depth), contribution,
            useContinuation15ev||usePacketContribution15ev,pathInfo.depth.depth);
// 15fh END

	}
}

void PathTracer::DirectHitInfiniteLight(SceneConstRef scene,
		const EyePathInfo &pathInfo, const Spectrum &pathThroughput,
		const Ray &ray, const BSDF *bsdf, SampleResult *sampleResult,
		const Spectrum *mlHeroLaneThroughput, const u_int mlHeroLaneCount,
		const bool mlHeroPacketValid, const SMS15scEnvironmentMis &smsEnvironmentMis) const {
	// If the material is shadow transparent, Direct Light sampling
	// will take care of transporting all emitted light
	if (bsdf && bsdf->hitPoint.throughShadowTransparency)
		return;

	for(EnvLightSource& envLight: scene.GetLightSources().GetEnvLightSources()) {
		// Check if the light source is visible according the settings
		if (!CheckDirectHitVisibilityFlags(envLight, pathInfo.depth, pathInfo.lastBSDFEvent))
			continue;

		float directPdfW;
		const Spectrum envRadiance = envLight.GetRadiance(scene, bsdf, -ray.d, &directPdfW);
		if (!envRadiance.Black()) {
			if(mlHeroState15fh.enabled && mlHeroRRCPUPath15fz && hybridBackForwardEnable) {
				if(pathInfo.lastBSDFEvent & SPECULAR)++mlHeroEyeHybrid15pv.infiniteSpecular;
				else ++mlHeroEyeHybrid15pv.infiniteOther;
			}
			float weight;
			if (!(pathInfo.lastBSDFEvent & SPECULAR)) {
				const float lightPickProb = scene.GetLightSources().GetIlluminateLightStrategy().
						SampleLightPdf(envLight, ray.o, pathInfo.lastShadeN, pathInfo.lastFromVolume);

				// MIS between BSDF sampling and direct light sampling
				weight = PowerHeuristic(pathInfo.lastBSDFPdfW, directPdfW * lightPickProb);
				if(mlHeroState15fh.enabled && mlHeroRRCPUPath15fz && hybridBackForwardEnable) {
					const auto &prev=mlHeroHybridPrevious15pw;
					const bool matches=prev.available && prev.rawPdf==pathInfo.lastBSDFPdfW && prev.depth==pathInfo.depth.depth;
					if(!prev.available)++mlHeroHybridMIS15pw.previousUnavailable[2];
					else if(!matches)++mlHeroHybridMIS15pw.previousMismatch[2];
					const double pdf=pathInfo.lastBSDFPdfW, lightPdf=directPdfW*lightPickProb;
					const bool valid=matches && std::isfinite(pdf) && pdf>=0. && std::isfinite(lightPdf) && lightPdf>=0. && (pdf>0.||lightPdf>0.);
					const double ref=valid?MLHeroMISWeight15pw(pdf*prev.q,lightPdf):0.;
					MLHeroMISRecord15pw(2u,pathInfo.depth.depth,valid,prev.nativeRR,prev.nativeRR,prev.q,weight,ref);
				}
			} else {
				weight = 1.f;
				// 15sa BEGIN native HDRI MIS for the same two-interface path
				if (smsEnvironmentMis.receiver &&
						(smsEnvironmentMis.lightTypes & DirectionalCausticType15sz(envLight.GetType())) &&
						SunProposalContains15sz(envLight, ray.d)) {
					const auto &receiver = *smsEnvironmentMis.receiver;
					const Normal landingNormal = receiver.hitPoint.intoObject ? receiver.hitPoint.shadeN : -receiver.hitPoint.shadeN;
					const float lightPickPdf = scene.GetLightSources().GetIlluminateLightStrategy().SampleLightPdf(
						envLight, receiver.hitPoint.p, landingNormal, false);
					float environmentPdfW = 0.f;
					envLight.GetRadiance(scene, &receiver, -ray.d, &environmentPdfW);
					const double smsPdfW = static_cast<double>(environmentPdfW) * lightPickPdf * SMS15rnSelectionProbability;
					if (smsPdfW > 0. && std::isfinite(smsPdfW) && smsEnvironmentMis.nativePdfW > 0.) {
						weight = MNEE15rbPowerWeight(smsEnvironmentMis.nativePdfW, smsPdfW);
						if (mlHeroMNEEDiagnostic15rb && envLight.GetType() == TYPE_SUN)
							sunNativeWeighted15sz.fetch_add(1u, std::memory_order_relaxed);
						else if (mlHeroMNEEDiagnostic15rb) {
							// 15sd BEGIN count matched native dispersive paths on colored Matte
							if (smsEnvironmentMis.dispersiveMatte)
								sms15sdSpectralCounters[smsEnvironmentMis.cameraCollapsed].nativeWeighted.fetch_add(1u, std::memory_order_relaxed);
							// 15sd END count matched native dispersive paths on colored Matte
							if (smsEnvironmentMis.glossy2)
								sms15seGlossy2Counters[smsEnvironmentMis.cameraCollapsed].nativeWeighted.fetch_add(1u, std::memory_order_relaxed);
							SMS15sfRecordLength(smsEnvironmentMis.cameraInterfaces, smsEnvironmentMis.lightInterfaces, true);
							const unsigned lightIndex = smsEnvironmentMis.lightInterfaces / 2u - 1u;
							if (lightIndex < sms15sbEnvironmentCounters.size()) {
								sms15sbEnvironmentCounters[lightIndex].nativeWeighted.fetch_add(1u, std::memory_order_relaxed);
								if (SMS15smHasSlabBin(smsEnvironmentMis.cameraInterfaces, sms15scCameraCounters.size()))
									sms15scCameraCounters[smsEnvironmentMis.cameraInterfaces / 2u - 1u][lightIndex].nativeWeighted.fetch_add(1u, std::memory_order_relaxed);
							} else
								sms15sfHdrLongNative.fetch_add(1u, std::memory_order_relaxed);
						}
					}
				}
				// 15sa END native HDRI MIS for the same two-interface path
			}

            const Spectrum classicContribution15ev = pathThroughput * (weight * envRadiance);
            Spectrum continuationContribution15ev;
            const bool useContinuation15ev = MLHeroPathContinuationEndpoint15ev("INFINITE", pathInfo.depth.depth,
                &continuationContribution15ev, classicContribution15ev, envRadiance, weight, Spectrum(1.f));
            bool usePacketContribution15ev = false;
            Spectrum packetContribution15ev;
            if (mlHeroEnabled && mlHeroLaneThroughput && mlHeroPacketValid) {
                float laneScalar15ev[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (u_int lane15ev = 0; lane15ev < mlHeroLaneCount; ++lane15ev) {
                    const float lambda15ev = GetMLHeroWaveLengthAt(lane15ev);
                    laneScalar15ev[lane15ev] = mlHeroLaneThroughput[lane15ev].c[0] * weight *
                        MLHeroPathRGBIllumSample15ev(envRadiance, lambda15ev);
                }
                packetContribution15ev = MLHeroPathReconstructEndpoint15ev(
                    mlHeroLaneCount, laneScalar15ev, true);
                usePacketContribution15ev = true;
                mlHeroPathEndpointInfinite15ev.fetch_add(1ull, std::memory_order_relaxed);
                MLHeroPathLogEndpoint15ev("INFINITE", classicContribution15ev,
                    mlHeroLaneCount, laneScalar15ev, true);
            }

            if (useContinuation15ev) {
                sampleResult->AddEmission(envLight.GetID(), Spectrum(1.f), continuationContribution15ev);
                MLHeroPathContinuationRecord15ev(envLight.GetID(), continuationContribution15ev);
            } else if (usePacketContribution15ev)
                sampleResult->AddEmission(envLight.GetID(), Spectrum(1.f), packetContribution15ev);
            else
                sampleResult->AddEmission(envLight.GetID(), pathThroughput, weight * envRadiance);
// 15fh BEGIN diagnostic-only
        MLHeroRecord15fh(MLHeroHitBucket15fh(pathInfo.depth.depth),
            useContinuation15ev?continuationContribution15ev:
                (usePacketContribution15ev?packetContribution15ev:classicContribution15ev),
            useContinuation15ev||usePacketContribution15ev,pathInfo.depth.depth);
// 15fh END

		}
	}	
}

void PathTracer::GenerateEyeRay(CameraConstRef camera, FilmConstRef film, Ray &eyeRay,
		PathVolumeInfo &volInfo, Sampler& sampler, SampleResult &sampleResult) const {
	float filmX, filmY;
	sampler.GetSample2D(0u, &filmX, &filmY);

	// Use fast pixel filtering, like the one used in TILEPATH.

	const u_int *subRegion = film.GetSubRegion();
	sampleResult.pixelX = Min(Floor2UInt(filmX), subRegion[1]);
	sampleResult.pixelY = Min(Floor2UInt(filmY), subRegion[3]);
	assert (sampleResult.pixelX >= subRegion[0]);
	assert (sampleResult.pixelX <= subRegion[1]);
	assert (sampleResult.pixelY >= subRegion[2]);
	assert (sampleResult.pixelY <= subRegion[3]);
	// 15sg BEGIN choose the sphere diagnostic region for the camera sample
	sms15sg::current = nullptr;
	if (mlHeroMNEEDiagnostic15rb && (mlHeroSMSCombined15rq || mlHeroMNEEEye15rb) &&
			!hybridBackForwardEnable && !photonGICache)
		sms15sg::SetPixel((sampleResult.pixelX + .5) / film.GetWidth(),
			(sampleResult.pixelY + .5) / film.GetHeight());
	// 15sg END choose the sphere diagnostic region for the camera sample
	mnee15rbCurrentFilmRegion = nullptr;
	mnee15rbCurrentSplitProbes.fill(nullptr);
	if (mlHeroMNEEDiagnostic15rb && mlHeroMNEEEye15rb && !hybridBackForwardEnable && !photonGICache) {
		const double x = (sampleResult.pixelX + .5) / film.GetWidth();
		const double y = (sampleResult.pixelY + .5) / film.GetHeight();
		for (auto &region : mnee15rbFilmRegions) {
			if (x >= region.minX && x < region.maxX && y >= region.minY && y < region.maxY) {
				mnee15rbCurrentFilmRegion = &region;
				region.cameraSamples.fetch_add(1, std::memory_order_relaxed);
				break;
			}
		}
	}

	const float uSubPixelX = filmX - sampleResult.pixelX;
	const float uSubPixelY = filmY - sampleResult.pixelY;

	// Sample according the pixel filter distribution
	float distX, distY;
	pixelFilterDistribution->SampleContinuous(uSubPixelX, uSubPixelY, &distX, &distY);

	sampleResult.filmX = sampleResult.pixelX + .5f + distX;
	sampleResult.filmY = sampleResult.pixelY + .5f + distY;

	const float timeSample = sampler.GetSample(4);
	const float time = camera.GenerateRayTime(timeSample);

	float lensU0, lensU1;
	sampler.GetSample2D(2u, &lensU0, &lensU1);
	camera.GenerateRay(time, sampleResult.filmX, sampleResult.filmY, &eyeRay, &volInfo,
		lensU0, lensU1);
}

//------------------------------------------------------------------------------
// RenderEyePath methods
//------------------------------------------------------------------------------

void PathTracer::RenderEyePath(IntersectionDevice *device,
		SceneConstRef scene, Sampler& sampler, EyePathInfo &pathInfo,
		Ray &eyeRay,  const luxrays::Spectrum &eyeTroughput,
		vector<SampleResult> &sampleResults, 		SMSFilm15tf *isolated, const cpupathguiding::StackReplayState *stackReplay) const {
	mlHeroContinuation15ev = MLHeroPathContinuation15ev();
    mlHeroHybridPrevious15pw=MLHeroHybridPrevious15pw();
    // 15qk: the existing Camera / Eye Paths switch follows the selected engine.
    // Hybrid enables only ideal-Glass eye RR; Material and RoughGlass stay off.
    const bool hybridEyeGlassRR15qk=mlHeroRRCPUPath15fz && hybridBackForwardEnable &&
        mlHeroRRGlassEtaExperiment && mlHeroEnabled && mlHeroWavelengthCount>1;
    const bool spectralRR15fz=mlHeroRRCPUPath15fz && mlHeroEnabled &&
        mlHeroWavelengthCount>1 && ((!hybridBackForwardEnable &&
        (mlHeroRRGlassEtaExperiment || mlHeroRRMaterialExperiment)) || hybridEyeGlassRR15qk);
    const bool eyeHybridAudit15pv=mlHeroState15fh.enabled && mlHeroRRCPUPath15fz &&
        hybridBackForwardEnable && mlHeroEnabled && mlHeroWavelengthCount>1;
    bool etaValid15fz=true;
    double eta15fz[8]={1.,1.,1.,1.,1.,1.,1.,1.};
// 15fg BEGIN
    mlHeroPathComp15fg=mlHeroGenericReflectanceCompensation;
    mlHeroPathDiag15fg=mlHeroDiagnostics15fg;
    mlHeroPathRoughConsistencyEnabled15gf=mlHeroPathHeavyDiagnostics15gf.load(std::memory_order_relaxed);
    mlHeroPathNativeSample15fg=false;
// 15fg END

	// To keep track of the number of rays traced
	const double deviceRayCount = device->GetTotalRaysCount();

	// This is used by light strategy
	pathInfo.lastShadeN = Normal(eyeRay.d);

	SampleResult &sampleResult = sampleResults[0];
	bool photonGIShowIndirectPathMixUsed = false;
	bool photonGICausticCacheUsed = false;
	bool photonGICacheEnabledOnLastHit = false;
	bool albedoToDo = true;
	sampleResult.albedo = Spectrum(); // Just in case albedoToDo is never true
	sampleResult.shadingNormal = Normal();
	Spectrum pathThroughput(eyeTroughput);

	// ML HERO 15ev: parallel packet throughput. Supported DLS/FINITE/INFINITE
	// endpoints now reconstruct normalized packet RGB into sampleResult. Unsupported
	// material/event cases preserve the proven HERO-1.0 lane-0 fallback.
	Spectrum mlHeroLaneThroughput15ev[8];
	const u_int mlHeroLaneCount15ev = mlHeroEnabled ? Clamp((u_int)mlHeroWavelengthCount, 1u, 8u) : 1u;
	// 15tm BEGIN share the CIE estimator between one-lane SMS and its native PATH proposals.
	const bool smsSingleLane = mlHeroLaneCount15ev == 1u && !hybridBackForwardEnable && !photonGICache &&
		(mlHeroSMSCombined15rq || mlHeroSMSReflection15td);
	bool mlHeroPacketTransportValid15ev = mlHeroEnabled && (mlHeroLaneCount15ev > 1u || smsSingleLane);
	// 15tm END
	for (u_int lane15ev = 0; lane15ev < 8u; ++lane15ev)
		mlHeroLaneThroughput15ev[lane15ev] = eyeTroughput;

	// ML HERO split-radiance test:
	// Radiance accumulated before the first dispersive GLASS event stays
	// neutral. Only radiance added after that event is HERO-colored.
	bool mlDispersionSnapshotTaken = false;
	std::vector<Spectrum> mlRadianceBeforeDispersion;
	const bool trackNativeMesh = (mlHeroMNEEDiagnostic15rb || mlHeroMNEEMeshFilm15rb) && mlHeroMNEEEye15rb &&
		!hybridBackForwardEnable && !photonGICache;
	MNEE15rbNativeMeshPrefix nativeMeshPrefix;
	const bool smsCombined = mlHeroSMSCombined15rq && !hybridBackForwardEnable && !photonGICache;
	// 15sx BEGIN check for lights with a shared native and SMS proposal
	const auto &smsLights = scene.GetLightSources();
	const bool smsHasMeshLights = smsCombined && smsLights.GetLightTypeCount(TYPE_TRIANGLE) > 0u;
	const bool smsHasSphereLights = smsCombined &&
		(smsLights.GetLightTypeCount(TYPE_SPHERE) || smsLights.GetLightTypeCount(TYPE_MAPSPHERE));
	// 15sx END check for lights with a shared native and SMS proposal
	// 15sz BEGIN select one directional estimator for the Sun
	const bool hasSun = smsLights.GetLightTypeCount(TYPE_SUN) > 0u;
	const bool smsReflection = mlHeroSMSReflection15td && !hybridBackForwardEnable && !photonGICache &&
		(smsLights.GetLightTypeCount(TYPE_POINT) || smsLights.GetLightTypeCount(TYPE_SPHERE));
	const bool smsMetal = smsReflection && maxPathDepth.glossyDepth > 1u;
	const bool smsGlassReflect = smsReflection && maxPathDepth.specularDepth > 1u;
	std::optional<BSDF> smsMetalReceiver;
	float smsMetalReceiverPdf = 0.f;
	const bool mneeSun = hasSun && !smsCombined && !mlHeroSMSFilm15rn &&
		mlHeroMNEEAvailable15rb && mlHeroMNEEEye15rb && !hybridBackForwardEnable && !photonGICache &&
		mlHeroLaneCount15ev > 1u && rrDepth > 1u && maxPathDepth.diffuseDepth > 1u;
	const unsigned directionalLightTypes =
		(smsCombined && smsLights.GetLightTypeCount(TYPE_IL) > 0u ? CAUSTIC_HDRI_15SZ : 0u) |
		((smsCombined || mneeSun) && hasSun ? CAUSTIC_SUN_15SZ : 0u);
	const unsigned causticChainLimit = mneeSun ? mlHeroMNEEMaxChain15sf : SMS15tjUsePathDepth;
	// 15sz END select one directional estimator for the Sun
	// 15rs BEGIN remember a clean camera-side sequence of closed clear slabs
	bool smsCameraPrefix = smsCombined || mneeSun;
	// 15sl BEGIN track the actual transmitted camera path for sphere connections
	bool smsSphereCameraPrefix = smsCombined && !mlHeroMNEEEye15rb;
	bool smsSphereCameraReflected = false;
	const bool trackGlossyGlassEye = smsGlossyGlassEye && smsHasSphereLights && !mlHeroMNEEEye15rb;
	bool firstGlossyReflection = false, exteriorGlassReflection = false;
	// 15sl END track the actual transmitted camera path for sphere connections
	unsigned smsCameraMesh = 0u;
	Normal smsCameraEntryNormal;
	// 15rs END remember a clean camera-side sequence of closed clear slabs
	// 15rp BEGIN keep native path history only during the eight-interface probe
	const bool auditSMSNative = mlHeroMNEEDiagnostic15rb && mlHeroMNEEEye15rb &&
		mlHeroSMSChainLength15ri == 8u && !hybridBackForwardEnable && !photonGICache &&
		sms15ri::InDepthBudget(8u, maxPathDepth.depth, maxPathDepth.specularDepth);
	std::optional<SMS15rpNativePrefix> smsNative;
    // 15th BEGIN track the sampled native TRT path independently of ordinary TT.
    std::optional<SMSGlassSideNative15th> smsSideNative;
    const bool smsSideEnabled = smsCombined && !smsGlassSideBoxes15th.empty();
    // 15th END
	// 15rp END keep native path history only during the eight-interface probe
	const bool glassRR = mlHeroRRGlassEtaExperiment && mlHeroWavelengthCount > 1;
	nativeMeshPrefix.rrInactive = MNEE15rbTwoGlassRRInactive(rrDepth, glassRR);
	const bool meshFilmCameraEnabled = mlHeroMNEEMeshFilm15rb && trackNativeMesh &&
		nativeMeshPrefix.rrInactive && maxPathDepth.depth > 3u && maxPathDepth.diffuseDepth > 1u &&
		maxPathDepth.specularDepth > 2u && mlHeroLaneCount15ev > 1u;
	bool cameraGlassPrefix = meshFilmCameraEnabled && maxPathDepth.depth > 5u &&
		maxPathDepth.specularDepth > 4u && MNEE15rbTwoGlassRRInactive(rrDepth, glassRR, 2u);
	unsigned cameraGlassMesh = 0u;
	Normal cameraGlassEntryNormal;
	bool auditCameraTransmission = false;
	std::array<float, 8> cameraTransmissionInitial;
	double cameraTransmissionReference = 1., cameraTransmissionEventMass = 1.;
	std::optional<unsigned> continuationGlassMesh;

	cpupathguiding::Key guidingKey;
	const auto *floorAudit = cpuPathGuidingFloorAudit.get();
	cpupathguiding::FloorPath floorPath;
	const bool measureStack = floorAudit && !floorAudit->contributionsPath.empty();
	std::optional<cpupathguiding::StackPathTrace> stackTrace;
	thread_local std::vector<std::pair<unsigned, BSDF>> traceGlass;
	luxrays::Vector floorReplayDirection;
	if (measureStack && static_cast<int>(sampleResult.pixelX) == floorAudit->traceX &&
			static_cast<int>(sampleResult.pixelY) == floorAudit->traceY) {
		stackTrace.emplace();
		traceGlass.clear();
		stackTrace->filmX = sampleResult.filmX;
		stackTrace->filmY = sampleResult.filmY;
	}
	struct StackContribution {
		Spectrum rgb;
		bool guided;
	};
	std::vector<StackContribution> stackContributions;
    Point lastSphereReceiver = eyeRay.o;
    bool sphereMISReceiver = true;
    const bool sphereManifoldActive = mlHeroMNEEEye15rb || mlHeroSMSCombined15rq || mlHeroSMSReflection15td;
	bool floorStarted = false;
	bool floorPathHasTrainingKey = false;
	Vector guidingDirection;
	float radianceBeforeGuiding = 0.f;
    float guidingTrainingCorrection = 1.f;
    float guidingTrainingPdf = 0.f;
    float manifoldTrainingScale = 1.f;
    bool trackManifoldTransmission = false, mixedTrainingNeedsPrefixTransform = false;
    unsigned trackedTransmissions = 0;
    float sphereTrainingLuminance = 0.f;
    Spectrum mixedTrainingPrefix;
    Point guidingPosition;
    cpupathguiding::OnlineDirectionBackend *guidingBackend = nullptr;
	bool trainGuiding = false;
	bool trainGuidingGlossy2 = false;
	const auto sampleRadianceY = [&]() {
		float sum = 0.f;
		for (unsigned i = 0; i < sampleResult.radiance.Size(); ++i)
			sum += sampleResult.radiance[i].Y();
		return sum;
	};
	BSDF bsdf;
	for (;;) {
		sampleResult.firstPathVertex = (pathInfo.depth.depth == 0);
		const u_int sampleOffset = eyeSampleBootSize + pathInfo.depth.depth * eyeSampleStepSize;

		RayHit eyeRayHit;
		Spectrum connectionThroughput;
		const float passThroughSample = sampler.GetSample(sampleOffset);
		// Isolate a transmission-only diagnostic without changing the native lobe PDF.
		static const unsigned forceStackPanes = [] {
			const char *value = std::getenv("MLHERO_STACK_TRACE_FORCE_TRANSMIT");
			if (!value)
				return 0u;
			return static_cast<unsigned>(std::min(std::strtoul(value, nullptr, 10), 32ul));
		}();
		const float passThrough = stackTrace && floorPath.active && floorPath.count < forceStackPanes ?
			0.f : passThroughSample;
		bool firstHitPrecomputed = false;
		if (continuationGlassMesh) {
			firstHitPrecomputed = PretraceSMSGlassContinuation(*device, eyeRay, bsdf.hitPoint,
					*continuationGlassMesh, eyeRayHit);
			if (!firstHitPrecomputed)
				eyeRay.Update(bsdf.GetRayOrigin(eyeRay.d), eyeRay.d);
			continuationGlassMesh.reset();
		}
        Ray sphereRay;
        if (!analyticSphereLights.empty())
            sphereRay = eyeRay;
		const float originalMinT = eyeRay.mint;
		const bool hit = scene.Intersect(device,
				EYE_RAY | (sampleResult.firstPathVertex ? CAMERA_RAY : INDIRECT_RAY),
				&pathInfo.volume, passThrough,
				&eyeRay, &eyeRayHit, &bsdf, &connectionThroughput,
				&pathThroughput, &sampleResult, false, firstHitPrecomputed);
		const bool cleanSurfaceIntersection = hit &&
			eyeRay.mint == originalMinT && connectionThroughput == Spectrum(1.f) &&
			!bsdf.IsVolume() && !pathInfo.volume.HasCurrentVolume() && pathInfo.volume.GetListSize() == 0u;
		const bool cleanSMSIntersection = (trackNativeMesh || smsCombined || mneeSun || smsReflection) && cleanSurfaceIntersection;
		const bool cleanNativeMeshSegment = trackNativeMesh && cleanSMSIntersection;
		// 15rp BEGIN reject untracked segment events
		const bool cleanEnvironmentMiss = !hit && eyeRay.mint == originalMinT &&
			connectionThroughput == Spectrum(1.f) && !pathInfo.volume.HasCurrentVolume() &&
			pathInfo.volume.GetListSize() == 0u;
    if (!cleanSMSIntersection)
            smsSideNative.reset();
		if (!cleanSMSIntersection && smsNative && !(cleanEnvironmentMiss && smsNative->environmentLightTypes))
			smsNative.reset();
		// 15rp END reject untracked segment events
		if (!cleanNativeMeshSegment) {
			nativeMeshPrefix.valid = false;
			cameraGlassPrefix = false;
		}
        // With manifolds active, a specular chain from a scattering receiver
        // belongs to the existing caustics estimator. Pure camera chains have
        // no receiver for that estimator and can still see the sphere.
        const bool specularSphereHit = (pathInfo.lastBSDFEvent & SPECULAR) &&
            (!sphereManifoldActive || pathInfo.depth.depth == pathInfo.depth.specularDepth);
        if (!analyticSphereLights.empty() && (pathInfo.depth.depth == 0u || specularSphereHit ||
                (!(pathInfo.lastBSDFEvent & SPECULAR) && sphereMISReceiver))) {
            const bool measure = trackManifoldTransmission && trackedTransmissions >= 2u;
            const float beforeHit = measure ? sampleRadianceY() : 0.f;
            AddAnalyticSphereHits(device, scene, pathInfo, sphereRay, eyeRay, lastSphereReceiver, passThrough,
                pathThroughput, mlHeroLaneThroughput15ev, mlHeroLaneCount15ev, mlHeroPacketTransportValid15ev, sampleResult);
            if (measure)
                sphereTrainingLuminance += sampleRadianceY() - beforeHit;
        }
		pathThroughput *= connectionThroughput;
		MLHeroPathContinuationConnection15ev(connectionThroughput, pathInfo.depth.depth);
		if (mlHeroPacketTransportValid15ev) {
			if (MLHeroPathIsScalarSpectrum15ev(connectionThroughput)) {
				const float c15ev = (connectionThroughput.c[0] + connectionThroughput.c[1] + connectionThroughput.c[2]) / 3.f;
				for (u_int lane15ev = 0; lane15ev < mlHeroLaneCount15ev; ++lane15ev)
					mlHeroLaneThroughput15ev[lane15ev] *= Spectrum(c15ev);
			} else {
				mlHeroPacketTransportValid15ev = false;
				mlHeroPathConnectionFallbackCount15ev.fetch_add(1ull, std::memory_order_relaxed);
			}
		}
		// 15tb BEGIN share the analytic-light reflection proposals with Isolated SMS Film
		const bool smsReflectionPrimary = smsReflection && cleanSMSIntersection && sampleResult.firstPathVertex &&
			!bsdf.IsHoldout() && !pathInfo.depth.IsLastPathVertex(maxPathDepth, bsdf.GetEventTypes()) &&
			!bsdf.HasBakeMap(COMBINED) && !bsdf.HasBakeMap(LIGHTMAP) &&
			mlHeroPacketTransportValid15ev && MNEE15rbMeshFilmMatte(bsdf) &&
			SMS15rsValidCameraLanes(mlHeroLaneThroughput15ev, mlHeroLaneCount15ev);
		const bool smsMetalPrimary = smsReflectionPrimary && smsMetal;
		const auto addSMSReflections = [&](const float u0, const float u1) {
			float endpointU = 0.f, endpointV = 0.f;
			if (smsLights.GetLightTypeCount(TYPE_SPHERE))
				sampler.GetSample2D(sampleOffset + 6u, &endpointU, &endpointV);
			const float lightU = sampler.GetSample(sampleOffset + 1u);
			const float reflectorU = sampler.GetSample(sampleOffset + 4u);
			const float shadowPass = sampler.GetSample(sampleOffset + 5u);
			if (smsMetal)
				AddSMSMetalReflection15ta(device, scene, eyeRay.time, bsdf,
					lightU, reflectorU, u0, u1, endpointU, endpointV, shadowPass,
					mlHeroLaneThroughput15ev, mlHeroLaneCount15ev, sampleResult, mlHeroMNEEDiagnostic15rb, isolated);
			if (smsGlassReflect)
				AddSMSGlassReflection15td(device, scene, eyeRay.time, bsdf,
					lightU, reflectorU, endpointU, endpointV, shadowPass,
					mlHeroLaneThroughput15ev, mlHeroLaneCount15ev, sampleResult, mlHeroMNEEDiagnostic15rb, isolated);
		};
		// 15tb END share the analytic-light reflection proposals with Isolated SMS Film
		// 15rq BEGIN SMS contribution to the regular PATH film
		const unsigned receiverDepth = pathInfo.depth.depth;
		const unsigned smsVertexBudget = SMS15sfAvailableInterfaces(
			causticChainLimit, maxPathDepth.depth, maxPathDepth.specularDepth, receiverDepth);
		// 15sx BEGIN honor the configured chain depth independently of Glass RR
		const bool smsFixedEight = smsVertexBudget >= 8u;
		const bool smsShortMesh = !mlHeroMNEEMeshFilm15rb;
		// 15sx END honor the configured chain depth independently of Glass RR
		// 15sl BEGIN use the spectral throughput from the camera path PATH already sampled
		const bool smsValidCameraThroughput = receiverDepth > 0u && receiverDepth <= causticChainLimit &&
			mlHeroContinuation15ev.active && mlHeroContinuation15ev.valid &&
			(mlHeroContinuation15ev.collapsed ?
				mlDispersionSnapshotTaken && mlHeroContinuation15ev.count == 1u :
				mlHeroContinuation15ev.count == mlHeroLaneCount15ev);
		const bool smsAfterGlass = smsValidCameraThroughput && smsCameraPrefix && receiverDepth % 2u == 0u;
		const bool mixedSphereEye = trackGlossyGlassEye && receiverDepth == 2u &&
			exteriorGlassReflection && cleanSMSIntersection && SMS15seGlossy2Receiver(bsdf);
		const bool smsSphereOnly = smsValidCameraThroughput && (smsSphereCameraPrefix || mixedSphereEye) && !smsAfterGlass;
		const bool smsUsesContinuation = smsAfterGlass || smsSphereOnly;
		const unsigned smsReceiverLanes = smsUsesContinuation ? mlHeroContinuation15ev.count : mlHeroLaneCount15ev;
		const auto *smsThroughput = smsUsesContinuation ? mlHeroContinuation15ev.tp : mlHeroLaneThroughput15ev;
		// 15sl END use the spectral throughput from the camera path PATH already sampled
		const bool smsReceiverEligible = (smsCombined || mneeSun) && cleanSMSIntersection && smsVertexBudget >= 2u &&
			((sampleResult.firstPathVertex && mlHeroPacketTransportValid15ev) || smsUsesContinuation) &&
			SMS15rsValidCameraLanes(smsThroughput, smsReceiverLanes);
		const bool smsReceiver = smsReceiverEligible &&
			(MNEE15rbMeshFilmMatte(bsdf) || SMS15svMetal2Receiver(bsdf));
		const bool smsGlossy2Receiver = smsReceiverEligible && (directionalLightTypes || smsHasSphereLights) &&
			SMS15seGlossy2Receiver(bsdf);
		const bool smsGlossyEnvironment = smsGlossy2Receiver && !smsSphereOnly && directionalLightTypes;
		const bool smsGlossySphere = smsGlossy2Receiver && smsHasSphereLights;
		// 15rz BEGIN retain the receiver throughput before sampling Matte
		const float smsReceiverHeroThroughput = (smsReceiver || smsGlossyEnvironment) ? smsThroughput[0].c[0] : 0.f;
		// 15rz END retain the receiver throughput before sampling Matte
        const bool smsSideEligible = cleanSMSIntersection && smsSideEnabled && smsShortMesh && smsVertexBudget >= 3u &&
            !bsdf.IsHoldout() && !bsdf.HasBakeMap(COMBINED) && !bsdf.HasBakeMap(LIGHTMAP);
        const bool smsSideReceiver = smsSideEligible && smsReceiver && MNEE15rbMeshFilmMatte(bsdf);
		if (smsReceiver || smsGlossyEnvironment || smsGlossySphere)
			AddSMS15rnFilmSample(device, scene, bsdf, pathInfo.volume, eyeRay.time,
				sampler.GetSample(sampleOffset + 1u), sampler.GetSample(sampleOffset + 2u),
				sampler.GetSample(sampleOffset + 3u), sampler.GetSample(sampleOffset + 4u),
				sampler.GetSample(sampleOffset + 5u), smsThroughput, smsReceiverLanes, sampleResult,
				isolated, smsCombined, mlHeroMNEEDiagnostic15rb, receiverDepth, mlDispersionSnapshotTaken,
				// Short sphere chains belong to legacy MNEE while its eye solver is enabled.
				smsVertexBudget, smsFixedEight, !mlHeroMNEEEye15rb, smsVertexBudget, smsShortMesh, smsSphereOnly,
				smsSphereOnly && (smsSphereCameraReflected || mixedSphereEye), mneeSun, mlHeroSMSGuiding15te,
                (!mixedSphereEye && (smsSideReceiver || (smsSideEligible && smsGlossySphere))) ? &smsGlassSideBoxes15th : nullptr,
                mlHeroSMSStartAttempts15tj,
				(!mixedSphereEye && !smsParallelStack15to.slabs.empty()) ? &smsParallelStack15to : nullptr,
				mixedSphereEye, smsSphereFaceFallback, smsLongRetryWarmup);
		// 15rq END SMS contribution to the regular PATH film
		// Note: pass-through check is done inside Scene::Intersect()

		const bool checkDirectLightHit =
				// Avoid to render caustic path if hybridBackForwardEnable
				(!hybridBackForwardEnable || !pathInfo.IsCausticPath()) &&
				// Avoid to render caustic path if PhotonGI caustic cache is enabled
				(!photonGICache ||
					photonGICache->IsDirectLightHitVisible(pathInfo, photonGICausticCacheUsed));

		if (!hit) {
			// Nothing was hit, look for env. lights
			if ((!(forceBlackBackground && pathInfo.isPassThroughPath) || !pathInfo.isPassThroughPath) &&
					checkDirectLightHit) {
				// 15sa BEGIN verify that the native escape is in HDRI-SMS support
				std::optional<BSDF> environmentReceiver;
				SMS15scEnvironmentMis environmentMis;
				if (smsNative && smsNative->environmentLightTypes && smsNative->vertexCount >= 2u &&
						smsNative->vertexCount % 2u == 0u && smsNative->vertexCount <= smsNative->combinedVertexBudget &&
						pathInfo.depth.depth == smsNative->receiverDepth + smsNative->vertexCount + 1u &&
						std::ranges::any_of(scene.GetLightSources().ViewEnvLightSources(), [&](const EnvLightSource &light) {
								return (smsNative->environmentLightTypes & DirectionalCausticType15sz(light.GetType())) &&
									light.IsVisibleIndirectSpecular() && SunProposalContains15sz(light, eyeRay.d) &&
									!light.GetRadiance(scene, nullptr, -eyeRay.d).Black();
							})) {
					PathVolumeInfo volume;
					const BSDF receiver(false, false, scene, smsNative->receiverRay,
						smsNative->receiverHit, smsNative->passThrough, &volume);
					SMS15rnChain storage(smsNative->combinedVertexBudget);
					std::span<mnee15rb::Vertex> slab(storage.data(), smsNative->combinedVertexBudget);
					Spectrum transmission;
					double eventMass;
					if (SMS15sbTraceEnvironmentSlabs(device, scene, receiver, eyeRay.d,
							eyeRay.time, slab, transmission, eventMass) &&
							SameSMS15rnPath(std::span(smsNative->vertices.data(), smsNative->vertexCount), slab, 1e-4f)) {
						// 15sd BEGIN match the proposal's spectral receiver before weighting PATH
						const bool lightDispersive = SMS15ruDispersive(slab);
						BSDFEvent event;
						float receiverPdfW;
						const Spectrum response = receiver.Evaluate(eyeRay.d, &event, &receiverPdfW);
						std::array<float, 8> receiverFactors;
						const bool glossy2 = receiver.GetMaterialType() == GLOSSY2;
						if (SMS15svReceiverFactors(receiver, eyeRay.d, event, response,
								lightDispersive ? 1u : smsNative->receiverLanes, receiverFactors)) {
							environmentReceiver = receiver;
							const bool dispersive = lightDispersive || smsNative->receiverAfterDispersion;
							const bool chromatic = !MLHeroPathIsScalarSpectrum15ev(response, 0.f);
							environmentMis = {&*environmentReceiver, smsNative->receiverPdfW * smsNative->glassMass,
								smsNative->receiverDepth, smsNative->vertexCount,
								receiver.GetMaterialType() == MATTE && dispersive && chromatic,
								smsNative->receiverAfterDispersion, glossy2, smsNative->environmentLightTypes};
							if (mlHeroMNEEDiagnostic15rb && (smsNative->environmentLightTypes & CAUSTIC_HDRI_15SZ) && dispersive && mlHeroContinuation15ev.active &&
									mlHeroContinuation15ev.valid && mlHeroContinuation15ev.collapsed &&
									MLHeroPathContinuationClaim15ev(sms15sdRemaining)) {
								const double nativeTransport = static_cast<double>(mlHeroContinuation15ev.tp[0].c[0]) *
									environmentMis.nativePdfW;
								const double smsTransport = static_cast<double>(smsNative->receiverHeroThroughput) *
									receiverFactors[0] * transmission.c[0];
								if (glossy2)
									AtomicMaxMNEE15rb(sms15seReceiverPdfError,
										std::abs(static_cast<double>(receiverPdfW) / smsNative->receiverPdfW - 1.));
								if (nativeTransport > 0. && smsNative->glassMass > 0.) {
									AtomicMaxMNEE15rb(sms15sdTransportError, std::abs(smsTransport / nativeTransport - 1.));
									AtomicMaxMNEE15rb(sms15sdEventMassError, std::abs(eventMass / smsNative->glassMass - 1.));
									sms15sdCompared.fetch_add(1u, std::memory_order_relaxed);
								}
							}
						}
						// 15sd END match the proposal's spectral receiver before weighting PATH
					}
				}
				// 15sa END verify that the native escape is in HDRI-SMS support
				DirectHitInfiniteLight(scene, pathInfo, pathThroughput,
						eyeRay, sampleResult.firstPathVertex ? nullptr : &bsdf,
						&sampleResult, mlHeroLaneThroughput15ev, mlHeroLaneCount15ev, mlHeroPacketTransportValid15ev,
						environmentMis);
			}

			if (sampleResult.firstPathVertex) {
				sampleResult.alpha = 0.f;
				sampleResult.depth = numeric_limits<float>::infinity();
				sampleResult.position = Point(
						numeric_limits<float>::infinity(),
						numeric_limits<float>::infinity(),
						numeric_limits<float>::infinity());
				sampleResult.geometryNormal = Normal();
				sampleResult.shadingNormal = Normal();
				sampleResult.materialID = 0;
				sampleResult.objectID = 0;
				sampleResult.uv = UV(numeric_limits<float>::infinity(),
						numeric_limits<float>::infinity());
			} else if (!sampleResult.isHoldout && pathInfo.isTransmittedPath) {
				// I set to 0.0 also the alpha all purely transmitted paths hitting nothing
				sampleResult.alpha = 0.f;
			}
			break;
		}

		// Something was hit

		if (albedoToDo && bsdf.IsAlbedoEndPoint(albedoSpecularSetting, albedoSpecularGlossinessThreshold)) {
			sampleResult.albedo = pathThroughput * bsdf.Albedo();
			sampleResult.shadingNormal = bsdf.hitPoint.shadeN;
			albedoToDo = false;
		}

		if (sampleResult.firstPathVertex) {
			// The alpha value can be changed if the material is a shadow catcher (see below)
			sampleResult.alpha = bsdf.IsHoldout() ? 0.f : 1.f;
			sampleResult.depth = eyeRayHit.t;
			sampleResult.position = bsdf.hitPoint.p;
			sampleResult.geometryNormal = bsdf.hitPoint.geometryN;
			sampleResult.materialID = bsdf.GetMaterialID();
			sampleResult.objectID = bsdf.GetObjectID();
			sampleResult.uv = bsdf.hitPoint.GetUV(0);
			sampleResult.isHoldout = bsdf.IsHoldout();
		}
		sampleResult.lastPathVertex = pathInfo.depth.IsLastPathVertex(maxPathDepth, bsdf.GetEventTypes());

		//----------------------------------------------------------------------
		// Check if it is a baked material
		//----------------------------------------------------------------------

		if (bsdf.HasBakeMap(COMBINED)) {
			sampleResult.radiance[0] += pathThroughput * bsdf.GetBakeMapValue();
			break;
		} else if (bsdf.HasBakeMap(LIGHTMAP)) {
			sampleResult.radiance[0] += pathThroughput * bsdf.Albedo() * bsdf.GetBakeMapValue();
			break;
		}

		//----------------------------------------------------------------------
		// Check if it is a light source and I have to add light emission
		//----------------------------------------------------------------------

		if (bsdf.IsLightSource() && checkDirectLightHit) {
			// 15rp BEGIN replay a complete native path
            // 15th BEGIN exact ownership of the same sampled three-event route.
            const bool sideOwned = smsSideNative && smsSideNative->count == 3u &&
                pathInfo.depth.depth == smsSideNative->depth + 4u &&
                SMSGlassSideOwnsNative15th(device, scene, smsGlassSideBoxes15th, *smsSideNative, bsdf, eyeRay.time);
            if (sideOwned && mlHeroMNEEDiagnostic15rb)
                smsGlassSide15th.nativeTaken[smsSideNative->depth != 0u].fetch_add(1u, std::memory_order_relaxed);
            bool keepNative = !sideOwned;
            // 15th END
			if (smsNative && smsNative->vertexCount >= 2u && smsNative->vertexCount % 2u == 0u &&
					pathInfo.depth.depth == smsNative->receiverDepth + 1u + smsNative->vertexCount) {
				const bool audit = auditSMSNative && smsNative->vertexCount == 8u;
				const bool combine = smsNative->combinedEligible &&
					smsNative->vertexCount <= smsNative->combinedVertexBudget &&
					(smsShortMesh || smsNative->vertexCount == 8u);
				if (audit || combine)
					keepNative = KeepSMS15rqNativeHit(device, scene, *smsNative, bsdf, eyeRay.time,
						audit, combine, combine && mlHeroMNEEDiagnostic15rb,
						combine ? sampler.GetSample(sampleOffset + 4u) : 0.f, sampleResult);
			}
			// 15rp END replay a complete native path
			const bool auditEmitter = floorAudit && floorPath.active && !floorPath.insidePane &&
				floorPath.count && bsdf.GetSceneObject().GetName() == floorAudit->lightName;
			const float beforeEmitter = auditEmitter ? sampleRadianceY() : 0.f;
			const bool measureEmitter = measureStack && auditEmitter && floorPath.count == floorAudit->panes;
			const Spectrum beforeStack = measureEmitter ? sampleResult.radiance[bsdf.GetLightID()] : Spectrum();
			if (keepNative)
				DirectHitFiniteLight(device, scene, pathInfo, pathThroughput,
					eyeRay, eyeRayHit.t, bsdf, &sampleResult, mlHeroLaneThroughput15ev,
					mlHeroLaneCount15ev, mlHeroPacketTransportValid15ev,
					nativeMeshPrefix.valid && pathInfo.depth.depth == nativeMeshPrefix.receiverDepth + 3u ?
						&nativeMeshPrefix : nullptr, measureEmitter && stackTrace ? &stackTrace->light : nullptr);
			if (measureEmitter) {
				const Spectrum rgb = sampleResult.radiance[bsdf.GetLightID()] - beforeStack;
				if (!rgb.Black() && !rgb.IsNaN() && !rgb.IsInf()) {
					stackContributions.push_back({rgb, floorPath.fromGuide});
					if (stackTrace && !mlDispersionSnapshotTaken && !sampleResult.isHoldout) {
						for (const auto &[index, glass] : traceGlass) {
							auto &step = stackTrace->steps[index];
							step.glassChecked = true;
							for (unsigned lane = 0; lane < step.laneCount; ++lane) {
								auto &record = step.glass[lane];
								const Vector direction(step.direction[0], step.direction[1], step.direction[2]);
								const auto event = static_cast<BSDFEvent>(step.event);
								float nc, nt, ntLambda, eta2, transport, delta;
								Spectrum multiplier;
								record.valid = glass.EvaluateMLHeroGlassDebugAtWaveLength(direction, event,
									step.eventPdf, step.wavelengths[lane], &nc, &nt, &ntLambda, &record.fresnel,
									&record.eta, &eta2, &transport, &delta, &multiplier,
									nullptr, nullptr, nullptr, &record.tir, &record.laneProbability);
								if (record.valid) {
									record.eta2Applied = (event & TRANSMIT) ? eta2 : 1.f;
									record.weightedBSDF = multiplier.c[0];
								}
							}
						}
						floorAudit->RecordTrace(*stackTrace, floorPath.fromGuide, rgb);
					}
					if (stackReplay && !forceStackPanes && !mlDispersionSnapshotTaken && !sampleResult.isHoldout &&
							rgb.Y() >= floorAudit->replayThreshold)
						floorAudit->RecordReplay(*stackReplay, floorReplayDirection, rgb);
				}
			}
			if (auditEmitter) {
				auto &stats = floorAudit->ThreadCounters();
				const bool full = floorPath.count >= floorAudit->panes;
				(full ? stats.full : stats.partial).fetch_add(1, std::memory_order_relaxed);
				const float contribution = sampleRadianceY() - beforeEmitter;
				if (full && contribution > 0.f && std::isfinite(contribution)) {
					stats.valid.fetch_add(1, std::memory_order_relaxed);
					if (floorPath.fromGuide)
						stats.fullGuided.fetch_add(1, std::memory_order_relaxed);
					else {
						const float score = contribution * floorPath.mixtureOverBsdf;
						if (score > 0.f && std::isfinite(score)) {
							stats.trainable.fetch_add(1, std::memory_order_relaxed);
							// Undo the mixture density for the BSDF-arm training observation only.
							// The rendered contribution already uses the mixture density.
							if (floorPathHasTrainingKey && floorAudit->floorOnly && floorAudit->frozenPath.empty())
								cpuPathGuiding->Train(guidingKey, guidingDirection, score);
						}
					}
				}
				floorPath.active = false;
			}
		}

		//----------------------------------------------------------------------
		// Check if I can use the photon cache
		//----------------------------------------------------------------------

		if (photonGICache) {
			const bool isPhotonGIEnabled = photonGICache->IsPhotonGIEnabled(bsdf);

			// Check if one of the debug modes is enabled
			if (photonGICache->GetDebugType() == PhotonGIDebugType::PGIC_DEBUG_SHOWINDIRECT) {
				if (isPhotonGIEnabled) {
					const SpectrumGroup *group = photonGICache->GetIndirectRadiance(bsdf);
					if (group)
						sampleResult.radiance += *group;
				}
				break;
			} else if (photonGICache->GetDebugType() == PhotonGIDebugType::PGIC_DEBUG_SHOWCAUSTIC) {
				if (isPhotonGIEnabled)
					sampleResult.radiance += photonGICache->ConnectWithCausticPaths(bsdf);
				break;
			} else if (photonGICache->GetDebugType() == PhotonGIDebugType::PGIC_DEBUG_SHOWINDIRECTPATHMIX) {
				// Check if the cache is enabled for this material
				if (isPhotonGIEnabled) {
					if (photonGICacheEnabledOnLastHit &&
							(eyeRayHit.t > photonGICache->GetIndirectUsageThreshold(pathInfo.lastBSDFEvent,
								pathInfo.lastGlossiness,
								passThrough))) {
						sampleResult.radiance[0] = Spectrum(0.f, 0.f, 1.f);
						photonGIShowIndirectPathMixUsed = true;
						break;
					}

					photonGICacheEnabledOnLastHit = true;
				} else
					photonGICacheEnabledOnLastHit = false;
			} else {
				// Check if the cache is enabled for this material
				if (isPhotonGIEnabled) {
					// TODO: add support for AOVs (possible ?)

					if (photonGICache->IsCausticEnabled() && (!hybridBackForwardEnable || pathInfo.depth.depth != 0)) {
						const SpectrumGroup causticRadiance = photonGICache->ConnectWithCausticPaths(bsdf);

						if (!causticRadiance.Black()) {
							sampleResult.radiance.AddWeighted(pathThroughput, causticRadiance);
							photonGICausticCacheUsed = true;
						}
					}

					if (photonGICache->IsIndirectEnabled() && photonGICacheEnabledOnLastHit &&
							(eyeRayHit.t > photonGICache->GetIndirectUsageThreshold(pathInfo.lastBSDFEvent,
								pathInfo.lastGlossiness,
								// I hope to not introduce strange sample correlations
								// by using passThrough here
								passThrough))) {
						const SpectrumGroup *group = photonGICache->GetIndirectRadiance(bsdf);
						if (group)
							sampleResult.radiance.AddWeighted(pathThroughput, *group);
						// I can terminate the path, all done
						break;
					}

					photonGICacheEnabledOnLastHit = true;
				} else
					photonGICacheEnabledOnLastHit = false;
			}
		}

		//------------------------------------------------------------------
		// Direct light sampling
		//------------------------------------------------------------------

		// I avoid to do DL on the last vertex otherwise it introduces a lot of
		// noise because I can not use MIS.
		// I handle as a special case when the path vertex is both the first
		// and the last: I do direct light sampling without MIS.
		if (sampleResult.lastPathVertex && !sampleResult.firstPathVertex)
			break;

        if (mlHeroEnabled && (bsdf.GetMaterialType() == ROUGHGLASS || bsdf.GetMaterialType() == GLASS))
            MLHeroPathContinuationStart15ev(bsdf, GLOSSY, Spectrum(1.f),
                mlHeroPacketTransportValid15ev, mlHeroLaneCount15ev,
                mlHeroLaneThroughput15ev, pathInfo.depth.depth);
		float lightU0, lightU1;
		sampler.GetSample2D(sampleOffset + 2u, &lightU0, &lightU1);
		const bool meshFilmPrimary = sampleResult.firstPathVertex && mlHeroPacketTransportValid15ev &&
			MLHeroPathIsScalarSpectrum15ev(pathThroughput, 0.f);
		const bool cameraHeroOnly = mlHeroContinuation15ev.collapsed && mlHeroContinuation15ev.count == 1u;
		const bool meshFilmThroughGlass = cameraGlassPrefix && pathInfo.depth.depth == 2u &&
			mlHeroContinuation15ev.active && mlHeroContinuation15ev.valid &&
			(cameraHeroOnly || (!mlHeroContinuation15ev.collapsed && mlHeroContinuation15ev.count == mlHeroLaneCount15ev));
		const bool meshFilmReceiver = meshFilmCameraEnabled && cleanNativeMeshSegment &&
			(meshFilmPrimary || meshFilmThroughGlass) && MNEE15rbMeshFilmMatte(bsdf);
		if (auditCameraTransmission && meshFilmReceiver && meshFilmThroughGlass) {
			auto &cameraAudit =
				// 15rf BEGIN dispersive camera Fresnel routing
				cameraHeroOnly ? mnee15rfCameraTransmissionAudit :
				// 15rf END dispersive camera Fresnel routing
				mnee15rbCameraTransmissionAudit;
			AuditMNEE15rbCameraTransmission(cameraAudit, cameraTransmissionInitial,
				cameraTransmissionEventMass, cameraTransmissionReference);
		}
		// 15ta BEGIN retain the primary Matte receiver
		const BSDF *smsMetalPrevious = smsMetalReceiver && pathInfo.depth.depth == 1u &&
			cleanSMSIntersection && bsdf.GetMaterialType() == METAL2 ? &*smsMetalReceiver : nullptr;
		// 15ta END retain the primary Matte receiver
		const bool floorOnly = floorAudit && floorAudit->floorOnly;
		const bool guideSurface = ((cpuPathGuiding && !guidingKey.receiver) ||
				(floorAudit && !floorStarted)) &&
			!sampleResult.lastPathVertex && !bsdf.IsVolume() && !bsdf.IsHoldout() &&
			!bsdf.IsDelta() && !pathInfo.volume.HasCurrentVolume() &&
			bsdf.GetPassThroughShadowTransparency().Black();
		const bool matteGuideCandidate = guideSurface && MNEE15rbMeshFilmMatte(bsdf);
		const bool glossyGuideCandidate = guideSurface && !guidingKey.receiver &&
			bsdf.GetMaterialType() == GLOSSY2 && CpuGlossy2GuideActive() &&
			!bsdf.IsShadowCatcher() && !bsdf.hitPoint.throughShadowTransparency &&
			!bsdf.hitPoint.interiorVolume && !bsdf.hitPoint.exteriorVolume &&
			MNEE15rbMeshFilmOpaque(bsdf.GetSceneObject().GetMaterial(), bsdf.hitPoint);
		const auto &floorPoint = bsdf.hitPoint.p;
		const bool measureFloor = measureStack && !sampleResult.lastPathVertex && !bsdf.IsVolume() &&
			!bsdf.IsHoldout() && !pathInfo.volume.HasCurrentVolume() &&
			MNEE15rbMeshFilmMatte(bsdf) && bsdf.GetSceneObject().GetName() == floorAudit->floorName;
		const bool auditFloor = matteGuideCandidate && floorAudit && !floorStarted &&
			floorPoint.x >= floorAudit->minX && floorPoint.x < floorAudit->maxX &&
			floorPoint.y >= floorAudit->minY && floorPoint.y < floorAudit->maxY &&
			bsdf.GetSceneObject().GetName() == floorAudit->floorName;
		const bool guideThisBounce = (matteGuideCandidate || glossyGuideCandidate) && cpuPathGuiding && !guidingKey.receiver &&
			(!floorOnly || auditFloor);
		const cpupathguiding::Snapshot *proposal = nullptr;
        std::optional<cpupathguiding::OnlineDirectionBackend::LocalPlan> localPlan;
		if (guideThisBounce) {
			guidingKey = {&bsdf.GetSceneObject(),
				Floor2UInt(Max(0.f, sampleResult.filmX)) / 8u,
				Floor2UInt(Max(0.f, sampleResult.filmY)) / 8u, bsdf.hitPoint.intoObject};
			if (floorOnly)
				guidingKey = floorAudit->FloorKey(floorPoint, bsdf.hitPoint.intoObject);
            if (!floorOnly)
                guidingBackend = glossyGuideCandidate ? cpuGlossyDirectionBackend.get() : cpuDirectionBackend.get();
            if (guidingBackend) {
                guidingPosition = bsdf.hitPoint.p;
                guidingKey = guidingBackend->At(&bsdf.GetSceneObject(), guidingPosition, bsdf.hitPoint.intoObject);
                if (guidingBackend->HasLocalMNEE() && matteGuideCandidate && sampleResult.firstPathVertex &&
                        cleanSurfaceIntersection && !bsdf.IsShadowCatcher())
                    localPlan = guidingBackend->Plan(guidingKey);
                proposal = guidingBackend->Read(guidingKey, guidingPosition, localPlan ? &*localPlan : nullptr);
            } else
                proposal = cpuPathGuiding->Read(guidingKey, glossyGuideCandidate);
			if (auditFloor && proposal)
				floorAudit->ThreadCounters().guideReady.fetch_add(1, std::memory_order_relaxed);
			auto &stats = cpuPathGuiding->ThreadCounters();
			stats.eligible.fetch_add(1, std::memory_order_relaxed);
			if (glossyGuideCandidate)
				stats.glossyEligible.fetch_add(1, std::memory_order_relaxed);
			if (!proposal) {
				stats.nativeFallbacks.fetch_add(1, std::memory_order_relaxed);
				if (glossyGuideCandidate)
					stats.glossyNativeFallbacks.fetch_add(1, std::memory_order_relaxed);
			}
		}
		if (auditFloor && !floorAudit->capturePath.empty() && cleanSurfaceIntersection &&
				smsVertexBudget >= 2u * floorAudit->panes &&
				((sampleResult.firstPathVertex && mlHeroPacketTransportValid15ev) || smsValidCameraThroughput)) {
			const auto *throughput = sampleResult.firstPathVertex ? mlHeroLaneThroughput15ev : mlHeroContinuation15ev.tp;
			const unsigned lanes = sampleResult.firstPathVertex ? mlHeroLaneCount15ev : mlHeroContinuation15ev.count;
			AddSMS15rnFilmSample(device, scene, bsdf, pathInfo.volume, eyeRay.time,
				sampler.GetSample(sampleOffset + 1u), sampler.GetSample(sampleOffset + 2u),
				sampler.GetSample(sampleOffset + 3u), sampler.GetSample(sampleOffset + 4u),
				sampler.GetSample(sampleOffset + 5u), throughput, lanes, sampleResult, nullptr,
				true, false, receiverDepth, mlDispersionSnapshotTaken, smsVertexBudget,
				false, false, smsVertexBudget, true, false, false, false, false, nullptr,
				mlHeroSMSStartAttempts15tj, nullptr, false, false, false, floorAudit,
				floorAudit->FloorKey(floorPoint, bsdf.hitPoint.intoObject));
		}
		const DirectLightResult directLightResult = DirectLightSampling(
				device, scene,
				eyeRay.time,
				sampler.GetSample(sampleOffset + 1),
				lightU0,
				lightU1,
				sampler.GetSample(sampleOffset + 4),
				sampler.GetSample(sampleOffset + 5),
				pathInfo, 
				pathThroughput, bsdf, &sampleResult, true,
				mlHeroLaneThroughput15ev, mlHeroLaneCount15ev, mlHeroPacketTransportValid15ev,
				(sampleResult.firstPathVertex && bsdf.GetMaterialType() == MATTE &&
					!bsdf.hitPoint.throughShadowTransparency) ? &eyeRay : nullptr,
				mlDispersionSnapshotTaken, meshFilmReceiver, smsMetalPrevious, smsMetalReceiverPdf,
				proposal);

        if (localPlan && directLightResult != NOT_VISIBLE)
            guidingBackend->ObserveDirect(guidingKey,directLightResult == SHADOWED);

        if (localPlan && localPlan->attempt > 0.f) {
            const float gate = localPlan->attempt;
            const float trainingFraction = localPlan->trainingFraction;
            manifoldTrainingScale = 1.f - trainingFraction;
            const auto trainMNEEDirection = [&]() {
                if (lightU0 >= gate)
                    return;
                const auto &sphere = *analyticSphereLights.front();
                const unsigned vertexBudget = SMS15sfAvailableInterfaces(SMS15tjUsePathDepth,
                    maxPathDepth.depth,maxPathDepth.specularDepth);
                if (vertexBudget < 2u)
                    return;
                Ray seed;
                float directPdfW = 0.f;
                SphereLight::DirectSample endpoint;
                // Condition on the gate and remap to a uniform endpoint sample.
                const Spectrum emission = sphere.IlluminateWithEndpoint(bsdf,eyeRay.time,
                    lightU0 / gate,lightU1,seed,directPdfW,&endpoint);
                if (emission.Black() || !(endpoint.pdfA > 0. && endpoint.pdfA <= std::numeric_limits<float>::max()))
                    return;
                mnee15rb::ActiveResult result;
                // This scene has exactly one light. Only its deterministic
                // transmission root is proposed by this training strategy.
                const bool solved = mnee15rb::Run(device,scene,pathInfo.volume,bsdf,sphere,
                    seed,endpoint.point,endpoint.normal,endpoint.cosine,static_cast<float>(endpoint.pdfA),
                    true,GetMLHeroWaveLengthAt(0u),0.f,directPdfW,1.f,emission,0u,
                    &result,nullptr,nullptr,vertexBudget,sms15sj::PrepareVertex);
                if (solved && result.geometricTransfer && result.solvedEmissionCos > 0.f &&
                        result.geometryFactor > 0.f) {
                    const double pdf = gate * mnee15rb::ACTIVE_SELECTION_PROBABILITY *
                        static_cast<double>(result.lightPdfA) / result.geometryFactor;
                    Spectrum estimate;
                    unsigned tintedInterfaces = 0;
                    if (pdf > 0. && pdf <= std::numeric_limits<float>::max() && static_cast<float>(pdf) > 0.f &&
                            EvaluateMNEE15rbSpectralFilm(result,bsdf,pathInfo,true,mlDispersionSnapshotTaken,
                                pathThroughput,emission,estimate,tintedInterfaces,false) == MNEE_SPECTRAL_APPLIED) {
                        const float weight = estimate.Y() * (trainingFraction / gate);
                        if (weight > 0.f && std::isfinite(weight)) {
                            const double pdfW = sphere.DirectPdfW(guidingPosition);
                            const double apparent = pdfW > 0. ? 1. / (2. * M_PI * pdfW) : 0.;
                            guidingBackend->ObserveMNEE(guidingKey,&result.receiverDirection,apparent);
                            guidingBackend->Train(guidingKey,guidingPosition,result.receiverDirection,
                                weight,static_cast<float>(pdf));
                            return;
                        }
                    }
                }
                guidingBackend->ObserveMNEE(guidingKey,nullptr);
            };
            // OpenPGL's active direction distribution is a thread-local copy.
            trainMNEEDirection();
        }

		if (smsReflectionPrimary)
			addSMSReflections(lightU0, lightU1);

		if (sampleResult.lastPathVertex)
			break;

		//------------------------------------------------------------------
		// Build the next vertex path ray
		//------------------------------------------------------------------

		Vector sampledDir;
		float cosSampledDir;
		Spectrum bsdfSample;
		float bsdfPdfW;
		float guidingDensityCorrection = 1.f;
		bool sampledGuide = false;
// 15fg BEGIN
    mlHeroPathNativeSample15fg=false;
// 15fg END
		BSDFEvent bsdfEvent;
		if (bsdf.IsShadowCatcher() && (directLightResult != SHADOWED)) {
			bsdfSample = bsdf.ShadowCatcherSample(&sampledDir, &bsdfPdfW, &cosSampledDir, &bsdfEvent);

			if (sampleResult.firstPathVertex) {
				// In this case I have also to set the value of the alpha channel to 0.0
				sampleResult.alpha = 0.f;
			}
		} else {
			const Spectrum &shadowTransparency = bsdf.GetPassThroughShadowTransparency();
			if (!sampleResult.firstPathVertex && !shadowTransparency.Black() && !pathInfo.IsSpecularPath()) {
				sampledDir = -bsdf.hitPoint.fixedDir;
				bsdfSample = shadowTransparency;
				bsdfPdfW = pathInfo.lastBSDFPdfW;
				cosSampledDir = -1.f;
				bsdfEvent = pathInfo.lastBSDFEvent;
			} else {
				float bsdfU0, bsdfU1;
				sampler.GetSample2D(sampleOffset + 6u, &bsdfU0, &bsdfU1);
				sampledGuide = proposal && bsdfU0 < proposal->fraction;
				if (sampledGuide) {
					sampledDir = proposal->Sample(bsdfU0 / proposal->fraction, bsdfU1);
					bsdfEvent = DIFFUSE | REFLECT;
					bsdfPdfW = 0.f;
					bsdfSample = bsdf.Evaluate(sampledDir, &bsdfEvent, &bsdfPdfW);
					cosSampledDir = AbsDot(sampledDir, bsdf.hitPoint.shadeN);
					if (!bsdfSample.Black()) {
						const float mixturePdf = proposal->Pdf(sampledDir, bsdfPdfW);
						guidingDensityCorrection = bsdfPdfW / mixturePdf;
						bsdfPdfW = mixturePdf;
						bsdfSample /= bsdfPdfW;
					}
					auto &stats = cpuPathGuiding->ThreadCounters();
					stats.guided.fetch_add(1, std::memory_order_relaxed);
					if (glossyGuideCandidate) {
						stats.glossyGuided.fetch_add(1, std::memory_order_relaxed);
						if (!bsdfSample.Black())
							stats.glossyGuidedValid.fetch_add(1, std::memory_order_relaxed);
					}
				} else {
					const float u = proposal ?
						(bsdfU0 - proposal->fraction) / (1.f - proposal->fraction) : bsdfU0;
					bsdfSample = bsdf.Sample(&sampledDir, u, bsdfU1, &bsdfPdfW, &cosSampledDir, &bsdfEvent);
					if (proposal && !bsdfSample.Black()) {
						if (glossyGuideCandidate) {
							auto &stats = cpuPathGuiding->ThreadCounters();
							// Compare Sample and Evaluate before applying the outer mixture.
							const auto sampleIndex = stats.glossyNativeSamples.fetch_add(1, std::memory_order_relaxed);
							if ((sampleIndex & 255u) == 0u) {
								BSDFEvent evalEvent = NONE;
								float evalPdf = 0.f;
								const Spectrum evaluated = bsdf.Evaluate(sampledDir, &evalEvent, &evalPdf);
								const Spectrum sampled = bsdfSample * bsdfPdfW;
								const Spectrum error = (sampled - evaluated).Abs();
								stats.glossyNativeChecks.fetch_add(1, std::memory_order_relaxed);
								if (evalEvent != bsdfEvent ||
										fabsf(evalPdf - bsdfPdfW) > 1e-4f * Max(evalPdf, bsdfPdfW) ||
										error.Max() > 1e-4f * Max(sampled.Max(), evaluated.Max()))
									{
                                    const auto index = stats.glossyNativeMismatches.fetch_add(1, std::memory_order_relaxed);
                                    if (index < 8u)
                                        SLG_LOG("CPU_PATH_GUIDING_GLOSSY2_AUDIT sampleEvent=" << static_cast<unsigned>(bsdfEvent) <<
                                            " evalEvent=" << static_cast<unsigned>(evalEvent) << " samplePDF=" << bsdfPdfW <<
                                            " evalPDF=" << evalPdf << " sampleF=" << sampled << " evalF=" << evaluated <<
                                            " cosSample=" << cosSampledDir <<
                                            " cosEval=" << AbsDot(sampledDir, bsdf.hitPoint.shadeN));
                                }
							}
						}
						const float mixturePdf = proposal->Pdf(sampledDir, bsdfPdfW);
						guidingDensityCorrection = bsdfPdfW / mixturePdf;
						bsdfSample *= guidingDensityCorrection;
						bsdfPdfW = mixturePdf;
					}
				}
				if (guideThisBounce && !bsdfSample.Black()) {
					guidingDirection = sampledDir;
					if (!floorOnly) {
                        if (localPlan) {
                            // The mixed continuation already carries its own PDF.
                            guidingTrainingPdf = bsdfPdfW;
                            trainGuiding = guidingTrainingPdf > 0.f && std::isfinite(guidingTrainingPdf);
                            trackManifoldTransmission = trainGuiding;
                            if (mlDispersionSnapshotTaken) {
                                mixedTrainingNeedsPrefixTransform = true;
                                for (u_int i = 0; i < sampleResult.radiance.Size(); ++i) {
                                    const Spectrum cie = i < mlHeroContinuation15ev.cieRadiance.size() ?
                                        mlHeroContinuation15ev.cieRadiance[i] : Spectrum();
                                    mixedTrainingPrefix += sampleResult.radiance[i] - mlRadianceBeforeDispersion[i] - cie;
                                }
                            }
                        } else {
                            guidingTrainingPdf = bsdfPdfW * guidingDensityCorrection;
                            trainGuiding = !guidingBackend || (!sampledGuide && guidingDensityCorrection > 0.f);
                            if (trainGuiding && guidingBackend)
                                guidingTrainingCorrection = 1.f / guidingDensityCorrection;
                        }
						trainGuidingGlossy2 = glossyGuideCandidate;
						radianceBeforeGuiding = sampleRadianceY();
					}
				}
				pathInfo.isPassThroughPath = false;
// 15fg BEGIN
                mlHeroPathNativeSample15fg=true;
// 15fg END

			}
		}

        if (trackManifoldTransmission && !sampleResult.firstPathVertex) {
            trackManifoldTransmission = bsdf.GetMaterialType() == GLASS && (bsdfEvent & SPECULAR);
            if (trackManifoldTransmission && (bsdfEvent & TRANSMIT))
                ++trackedTransmissions;
        }
		verify (!bsdfSample.IsNaN() && !bsdfSample.IsInf() && !bsdfSample.IsNeg());
		if (mlHeroEnabled)
			MLHeroPathContinuationStart15ev(bsdf, bsdfEvent, bsdfSample,
				mlHeroPacketTransportValid15ev, mlHeroLaneCount15ev,
				mlHeroLaneThroughput15ev, pathInfo.depth.depth + 1u);
		if (mlHeroMNEEDiagnostic15rb && cameraGlassPrefix && pathInfo.depth.depth == 0u &&
				bsdf.GetMaterialType() == GLASS && bsdfEvent == (SPECULAR | TRANSMIT) &&
				mlHeroContinuation15ev.active && mlHeroContinuation15ev.valid &&
				(
				// 15rf BEGIN dispersive camera Fresnel budget
				bsdf.HasMLHeroGlassDispersion() ?
					mnee15rfCameraTransmissionAudit.remaining.load(std::memory_order_relaxed) :
				// 15rf END dispersive camera Fresnel budget
					mnee15rbCameraTransmissionAudit.remaining.load(std::memory_order_relaxed)
				) > 0) {
			auditCameraTransmission = true;
			for (unsigned lane = 0; lane < mlHeroContinuation15ev.count; ++lane)
				cameraTransmissionInitial[lane] = mlHeroContinuation15ev.tp[lane].c[0];
		}
		const unsigned long long glassAuditId15ev = mlHeroEnabled ?
			MLHeroPathLogGlassSample15ev(pathInfo.depth.depth + 1u, bsdf, sampledDir,
				bsdfEvent, bsdfPdfW, bsdfSample, mlHeroPacketTransportValid15ev,
				mlDispersionSnapshotTaken, mlHeroLaneCount15ev) : 0ull;
		Spectrum glassTpBefore15ev[8];
		if (glassAuditId15ev != 0ull)
			for (u_int lane = 0; lane < mlHeroLaneCount15ev; ++lane)
				glassTpBefore15ev[lane] = mlHeroLaneThroughput15ev[lane];
		if (bsdfSample.Black()) {
			MLHeroPathLogGlassTransport15ev(glassAuditId15ev, "BLACK_SAMPLE",
				mlHeroPacketTransportValid15ev, mlDispersionSnapshotTaken, 1.f,
				mlHeroLaneCount15ev, glassTpBefore15ev, mlHeroLaneThroughput15ev);
			break;
		}

		const bool startsFloorPath = (auditFloor || measureFloor) && bsdfEvent == (DIFFUSE | REFLECT);
		if (startsFloorPath) {
			if (stackReplay)
				floorReplayDirection = sampledDir;
			if (stackTrace)
				stackTrace->floor = stackTrace->size;
			floorStarted = floorStarted || auditFloor;
			floorPathHasTrainingKey = auditFloor && guideThisBounce;
			floorPath.count = 0;
			floorPath.insidePane.reset();
			floorPath.active = true;
			floorPath.fromGuide = sampledGuide;
			floorPath.mixtureOverBsdf = guidingDensityCorrection > 0.f ?
				1.f / guidingDensityCorrection : 0.f;
			floorAudit->ThreadCounters().floor.fetch_add(1, std::memory_order_relaxed);
		} else if (floorPath.active) {
			const auto pane = floorAudit->PaneAt(eyeRayHit.meshIndex, eyeRayHit.triangleIndex);
			if (bsdf.GetMaterialType() == GLASS && bsdfEvent == (SPECULAR | TRANSMIT)) {
				const unsigned previousCount = floorPath.count;
				floorPath.Transmission(pane, bsdf.hitPoint.intoObject);
				if (floorPath.count != previousCount) {
					auto &stats = floorAudit->ThreadCounters();
					switch (floorPath.count) {
						case 1u: stats.pass1.fetch_add(1, std::memory_order_relaxed); break;
						case 8u: stats.pass8.fetch_add(1, std::memory_order_relaxed); break;
						case 16u: stats.pass16.fetch_add(1, std::memory_order_relaxed); break;
						case 24u: stats.pass24.fetch_add(1, std::memory_order_relaxed); break;
					}
				}
			} else if (bsdf.GetMaterialType() != GLASS || bsdfEvent != (SPECULAR | REFLECT) ||
					(floorPath.insidePane && floorPath.insidePane != pane))
				floorPath.active = false;
		}

		if (mlHeroEnabled)
			MLHeroPathLogMaterialAudit15ev(pathInfo.depth.depth + 1u, bsdf, bsdfEvent,
				bsdfSample, bsdfPdfW, cosSampledDir);

		// Snapshot before transport that requires the single-wavelength fallback.
		// 15ev: spectral Metal2 also sets the legacy color flag, but its
		// supported packet must stay active. Generic markers (e.g. spectral
		// volume absorption), single-lane rendering and already invalid packets
		// retain the existing legacy coloring behavior.
		if (mlHeroEnabled && !mlDispersionSnapshotTaken &&
				(GetMLHeroPacketFallbackUsed() ||
				 (!mlHeroPacketTransportValid15ev && GetMLDispersionUsed()))) {
			mlRadianceBeforeDispersion.resize(sampleResult.radiance.Size());
			for (u_int i = 0; i < sampleResult.radiance.Size(); ++i)
				mlRadianceBeforeDispersion[i] = sampleResult.radiance[i];

			mlDispersionSnapshotTaken = true;
		}

		// Dispersive Glass samples the actual ray with the HERO wavelength.
		// Companion wavelengths cannot share its transmission direction; even
		// reflection has wavelength-dependent Fresnel/branch probabilities.
		// Retire the packet for the rest of this path, including endpoints.
		// Keep the existing lane-0 RGB throughput and split-radiance estimator:
		// GetMLDispersionSampleColor already includes the HERO sampling weight.
		// There is no packet 1/N average here, so no extra N multiplier is needed.
		if (mlHeroEnabled && mlDispersionSnapshotTaken)
			mlHeroPacketTransportValid15ev = false;

		if (sampleResult.firstPathVertex)
			sampleResult.firstPathVertexEvent = bsdfEvent;

        if (!analyticSphereLights.empty()) {
            lastSphereReceiver = bsdf.hitPoint.p;
            sphereMISReceiver = SupportsSphereMIS(bsdf, mlHeroEnabled, sphereManifoldActive);
        }
		pathInfo.AddVertex(bsdf, bsdfEvent, bsdfPdfW, hybridBackForwardGlossinessThreshold);
		if (sms15sg::current) {
			const bool idealGlass = bsdf.GetMaterialType() == GLASS &&
				(bsdfEvent == (SPECULAR | REFLECT) || bsdfEvent == (SPECULAR | TRANSMIT));
			sms15sg::eyePathReflectedInGlass |= idealGlass && (bsdfEvent & REFLECT);
			sms15sg::eyePathOtherScattering |= !idealGlass;
			if (smsProfileReflectedReplay && sms15sg::eyePathEventCount + 1u < sms15sg::eyePathEvents.size()) {
				char symbol = 'O';
				if (idealGlass)
					symbol = (bsdfEvent & REFLECT) ? 'R' : 'T';
				else if (bsdf.GetMaterialType() == GLOSSY2)
					symbol = 'G';
				else if (bsdf.GetMaterialType() == METAL2)
					symbol = 'M';
				else if (bsdf.GetMaterialType() == MATTE)
					symbol = 'D';
				sms15sg::eyePathEvents[sms15sg::eyePathEventCount++] = symbol;
				sms15sg::eyePathEvents[sms15sg::eyePathEventCount] = 0;
			}
		}
		if(eyeHybridAudit15pv) {
			++mlHeroEyeHybrid15pv.storedPdfChecks;
			mlHeroEyeHybrid15pv.storedPdfMismatch+=
				!std::isfinite(bsdfPdfW)||bsdfPdfW!=pathInfo.lastBSDFPdfW;
		}

        // 15fz: retain camera eta history independently of diagnostic logging.
        const bool idealGlass15fz=bsdf.GetMaterialType()==GLASS && (bsdfEvent & SPECULAR);
        if((spectralRR15fz || eyeHybridAudit15pv) && (bsdfEvent & TRANSMIT)) {
            if(!idealGlass15fz || !mlHeroPathNativeSample15fg || !etaValid15fz)
                etaValid15fz=false;
            else {
                const u_int etaCount15fz=(mlHeroContinuation15ev.active && mlHeroContinuation15ev.collapsed) ||
                    bsdf.HasMLHeroGlassDispersion() ? 1u : mlHeroLaneCount15ev;
                double nextEta15fz[8];
                for(u_int i=0;i<8u;++i)nextEta15fz[i]=eta15fz[i];
                for(u_int i=0;i<etaCount15fz;++i) {
                    float nc=0,nt=0,ntLambda=0,fresnel=0,eta=0,eta2=0,transport=0,delta=0;
                    Spectrum debug;
                    if(!bsdf.EvaluateMLHeroGlassDebugAtWaveLength(sampledDir,bsdfEvent,bsdfPdfW,
                        GetMLHeroWaveLengthAt(i),&nc,&nt,&ntLambda,&fresnel,&eta,&eta2,&transport,&delta,&debug) ||
                        !MLHeroPathEtaAdvance15fz(nextEta15fz[i],eta2,&nextEta15fz[i]))etaValid15fz=false;
                }
                if(etaValid15fz)for(u_int i=0;i<8u;++i)eta15fz[i]=nextEta15fz[i];
            }
        }
        const bool materialScope15fz=bsdf.GetMaterialType()==MATTE ||
            bsdf.GetMaterialType()==METAL2 || bsdf.GetMaterialType()==GLOSSY2;
        const bool nativeRR15fz=pathInfo.UseRR(rrDepth);
        bool glassRR15fz=spectralRR15fz &&
            ((!hybridBackForwardEnable && mlHeroRRGlassEtaExperiment) || hybridEyeGlassRR15qk) &&
            idealGlass15fz && pathInfo.depth.depth>=rrDepth;
		// 15sx BEGIN maintain unit survival for the shared native and SMS light chain
		if (glassRR15fz && smsNative && mlHeroPathNativeSample15fg && bsdfEvent == (SPECULAR | TRANSMIT) &&
				smsNative->vertexCount < smsNative->combinedVertexBudget &&
				((smsNative->combinedEligible && smsHasMeshLights) ||
					smsNative->environmentLightTypes) &&
				SMS15ruSupportedGlass(static_cast<const GlassMaterial &>(bsdf.GetSceneObject().GetMaterial()),
					bsdf.hitPoint))
			glassRR15fz = false;
		// 15sx END maintain unit survival for the shared native and SMS light chain
        const bool materialRR15fz=spectralRR15fz && !hybridBackForwardEnable &&
            nativeRR15fz && mlHeroRRMaterialExperiment && materialScope15fz;
        const bool deferRR15fz=spectralRR15fz && mlHeroPathNativeSample15fg &&
            (glassRR15fz || materialRR15fz);

		// Russian Roulette

    if (mlHeroState15fh.enabled) MLHeroRRAudit15fk(6,pathInfo.depth.GetRRDepth(),bsdf.GetMaterialType(),bsdfEvent,bsdfSample,bsdfPdfW,0.f,rrImportanceCap,RenderEngine::RussianRouletteProb(bsdfSample,rrImportanceCap),pathInfo.UseRR(rrDepth),pathInfo.UseRR(rrDepth),true);
		float rrProb = 1.f;
		if (nativeRR15fz && !deferRR15fz) {
			 rrProb = RenderEngine::RussianRouletteProb(bsdfSample, rrImportanceCap);
			if (rrProb < sampler.GetSample(sampleOffset + 8)) {
				MLHeroPathLogGlassTransport15ev(glassAuditId15ev, "RR_TERMINATED",
					mlHeroPacketTransportValid15ev, mlDispersionSnapshotTaken, rrProb,
					mlHeroLaneCount15ev, glassTpBefore15ev, mlHeroLaneThroughput15ev);
				break;
			}

			// Increase path contribution
			bsdfSample /= rrProb;
		}

		if (mlHeroEnabled && (bsdf.GetMaterialType() == GLOSSY2))
			MLHeroPathLogGlossy2Decomposition15ev(pathInfo.depth.depth, bsdf, sampledDir, bsdfPdfW,
				bsdfEvent, bsdfSample * rrProb, rrProb);

		// 15rg BEGIN primary Matte throughput before bounce
		const bool auditPrimaryMatte = mlHeroMNEEDiagnostic15rb && meshFilmReceiver && meshFilmPrimary &&
			!MLHeroPathIsScalarSpectrum15ev(bsdfSample, 0.f);
		const float primaryMatteBefore = auditPrimaryMatte ? mlHeroLaneThroughput15ev[0].c[0] : 0.f;
		// 15rg END primary Matte throughput before bounce
		const bool auditMatte = mlHeroMNEEDiagnostic15rb && meshFilmReceiver && meshFilmThroughGlass &&
			!MLHeroPathIsScalarSpectrum15ev(bsdfSample, 0.f);
		std::array<float, 8> matteThroughputBefore;
		if (auditMatte)
			for (unsigned lane = 0; lane < mlHeroContinuation15ev.count; ++lane)
				matteThroughputBefore[lane] = mlHeroContinuation15ev.tp[lane].c[0];
		MLHeroPathContinuationBounce15ev(bsdf, sampledDir, bsdfEvent, bsdfPdfW,
			bsdfSample * rrProb, rrProb, pathInfo.depth.depth);

		const char *glassMode15ev = mlDispersionSnapshotTaken ?
			"DISPERSION_HERO_LANE0" : "PACKET_ALREADY_INVALID";
		const bool glossy2Audit15ev = mlHeroEnabled && (bsdf.GetMaterialType() == GLOSSY2);
		const bool glossy2ValidBefore15ev = mlHeroPacketTransportValid15ev;
		Spectrum glossy2TpBefore15ev[8];
		bool glossy2HelperOK15ev[8] = {};
		float glossy2AppliedFactor15ev[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
		const char *glossy2Mode15ev = "PACKET_ALREADY_INVALID";
		if (glossy2Audit15ev)
			for (u_int lane = 0; lane < mlHeroLaneCount15ev; ++lane)
				glossy2TpBefore15ev[lane] = mlHeroLaneThroughput15ev[lane];

		const bool metal2Audit15ev = mlHeroEnabled && (bsdf.GetMaterialType() == METAL2);
		const bool metal2ValidBefore15ev = mlHeroPacketTransportValid15ev;
		Spectrum metal2TpBefore15ev[8];
		bool metal2LaneOK15ev[8] = {};
		float metal2LaneValue15ev[8] = {};
		const char *metal2Mode15ev = "PACKET_ALREADY_INVALID";
		if (metal2Audit15ev)
			for (u_int lane = 0; lane < mlHeroLaneCount15ev; ++lane)
				metal2TpBefore15ev[lane] = mlHeroLaneThroughput15ev[lane];

		if (mlHeroPacketTransportValid15ev) {
			const bool scalar15ev = MLHeroPathIsScalarSpectrum15ev(bsdfSample);
			const bool matte15ev = (bsdf.GetMaterialType() == MATTE) &&
				(bsdfEvent & DIFFUSE) && (bsdfEvent & REFLECT) && !(bsdfEvent & SPECULAR);
			const bool glossy215ev = (bsdf.GetMaterialType() == GLOSSY2) &&
				(bsdfEvent & REFLECT) && !(bsdfEvent & SPECULAR);
			const char *mode15ev = "UNSUPPORTED";

// 15fg BEGIN
            const bool translucent15fg=bsdf.GetMaterialType()==MATTETRANSLUCENT && mlHeroPathNativeSample15fg;
            if(translucent15fg) {
                float factors15fg[8]={};
                const bool ok15fg=MLHeroPathTranslucentLanes15fg(bsdf,sampledDir,bsdfEvent,true,
                    mlHeroLaneCount15ev,rrProb,mlHeroGenericReflectanceCompensation,0u,factors15fg);
                if(ok15fg) {
                    for(u_int lane=0u;lane<mlHeroLaneCount15ev;++lane)
                        mlHeroLaneThroughput15ev[lane]*=Spectrum(factors15fg[lane]);
                    mode15ev="MATTETRANSLUCENT_NATIVE_SPECTRAL";
                    MLHeroPathTranslucentApplied15fg(0u,bsdfEvent,mlHeroLaneThroughput15ev,mlHeroLaneCount15ev,true);
                } else {
                    mlHeroPacketTransportValid15ev=false;
                    mlHeroPathUnsupportedBounceCount15ev.fetch_add(1ull,std::memory_order_relaxed);
                    mode15ev="MATTETRANSLUCENT_HELPER_REJECT";
                }
            } else
// 15fg END
			if (matte15ev) {
				const Spectrum kd15ev = bsdf.Albedo().Clamp(0.f, 1.f);
				float probe15ev = 0.f;
				float fitError15ev = 0.f;
				const bool fit15ev = MLHeroPathMatteLaneMultiplier15ev(kd15ev, bsdfSample,
					GetMLHeroWaveLengthAt(0), &probe15ev, &fitError15ev);
				if (fit15ev) {
					for (u_int lane15ev = 0; lane15ev < mlHeroLaneCount15ev; ++lane15ev) {
						float laneMultiplier15ev = 0.f;
						MLHeroPathMatteLaneMultiplier15ev(kd15ev, bsdfSample,
							GetMLHeroWaveLengthAt(lane15ev), &laneMultiplier15ev);
						mlHeroLaneThroughput15ev[lane15ev] *= Spectrum(laneMultiplier15ev);
					}
					if (scalar15ev) {
						mlHeroPathScalarBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
						mode15ev = "MATTE_SCALAR";
					} else {
						mlHeroPathSpectralReflectBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
						mode15ev = "MATTE_KD_SPECTRAL";
					}
				} else {
					mlHeroPacketTransportValid15ev = false;
					mlHeroPathUnsupportedBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
					mode15ev = "MATTE_FIT_FAIL";
				}
			} else if (glossy215ev) {
				// Path CPU applies Russian-Roulette survival by dividing bsdfSample.
				// The Glossy2 component helper reconstructs the physical pre-RR BSDF,
				// so undo RR for the decomposition and reapply it to every lane once.
				const Spectrum glossy2Physical15ev = bsdfSample * rrProb;
				float probe15ev = 0.f;
				float fitError15ev = 0.f;
				const bool fit15ev = MLHeroPathGlossy2LaneMultiplier15ev(bsdf, sampledDir, bsdfPdfW,
					bsdfEvent, glossy2Physical15ev, GetMLHeroWaveLengthAt(0), &probe15ev, &fitError15ev);
				if (fit15ev) {
					const float invRR15ev = 1.f / rrProb;
					for (u_int lane15ev = 0; lane15ev < mlHeroLaneCount15ev; ++lane15ev) {
						float laneMultiplier15ev = 0.f;
						glossy2HelperOK15ev[lane15ev] = MLHeroPathGlossy2LaneMultiplier15ev(bsdf, sampledDir, bsdfPdfW, bsdfEvent,
							glossy2Physical15ev, GetMLHeroWaveLengthAt(lane15ev), &laneMultiplier15ev);
						glossy2AppliedFactor15ev[lane15ev] = laneMultiplier15ev * invRR15ev;
						mlHeroLaneThroughput15ev[lane15ev] *= Spectrum(glossy2AppliedFactor15ev[lane15ev]);
					}
					mlHeroPathSpectralReflectBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
					mode15ev = "GLOSSY2_KD_SPECTRAL";
				} else {
					mlHeroPacketTransportValid15ev = false;
					mlHeroPathUnsupportedBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
					mode15ev = "GLOSSY2_SPLIT_REJECT";
				}
			} else if (metal2Audit15ev) {
				const bool metal2Fit15ev = MLHeroPathMetal2Lanes15ev(bsdf, sampledDir, true,
					mlHeroLaneCount15ev, rrProb, metal2LaneOK15ev, metal2LaneValue15ev);
				if (metal2Fit15ev) {
					for (u_int lane = 0; lane < mlHeroLaneCount15ev; ++lane)
						mlHeroLaneThroughput15ev[lane] *= Spectrum(metal2LaneValue15ev[lane]);
					mlHeroPathSpectralReflectBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
					mode15ev = "METAL2_SPECTRAL";
				} else {
					mlHeroPacketTransportValid15ev = false;
					mlHeroPathUnsupportedBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
					mode15ev = "METAL2_HELPER_REJECT";
				}
			} else if (scalar15ev) {
				const float m15ev = (bsdfSample.c[0] + bsdfSample.c[1] + bsdfSample.c[2]) / 3.f;
				if (glossy2Audit15ev)
					for (u_int lane = 0; lane < mlHeroLaneCount15ev; ++lane)
						glossy2AppliedFactor15ev[lane] = m15ev;
				for (u_int lane15ev = 0; lane15ev < mlHeroLaneCount15ev; ++lane15ev)
					mlHeroLaneThroughput15ev[lane15ev] *= Spectrum(m15ev);
				mlHeroPathScalarBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
				mode15ev = "SCALAR";
			} else {
				mlHeroPacketTransportValid15ev = false;
				mlHeroPathUnsupportedBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
			}

			glassMode15ev = mode15ev;
			glossy2Mode15ev = mode15ev;
			metal2Mode15ev = mode15ev;
			mlHeroPathCompanionBounceCount15ev.fetch_add(1ull, std::memory_order_relaxed);
			MLHeroPathLogBounce15ev(pathInfo.depth.depth, bsdfEvent, bsdf.GetMaterialType(),
				mode15ev, mlHeroPacketTransportValid15ev, mlHeroLaneCount15ev, mlHeroLaneThroughput15ev);
		}

        // 15fz: the existing transport above ran with rrProb=1 on deferred bounces.
        // Select from ACTUAL post-material spectral lanes, then divide each live
        // representation and the classic multiplier exactly once. PATH collapse
        // uses count=1 without BIDIR's xN, so there is no /configuredN here.
        if(eyeHybridAudit15pv && idealGlass15fz) {
            const bool continuation=mlHeroContinuation15ev.active;
            const bool valid=continuation?mlHeroContinuation15ev.valid:mlHeroPacketTransportValid15ev;
            const Spectrum *post=continuation?mlHeroContinuation15ev.tp:mlHeroLaneThroughput15ev;
            const u_int count=continuation?mlHeroContinuation15ev.count:mlHeroLaneCount15ev;
            MLHeroEyeHybridCandidate15pv(pathInfo.depth.depth,rrDepth,
                (bsdfEvent & TRANSMIT)!=0,nativeRR15fz,mlHeroPathNativeSample15fg,etaValid15fz,valid,
                continuation&&mlHeroContinuation15ev.collapsed,post,count,eta15fz,rrImportanceCap);
        }
        if(deferRR15fz) {
            const bool useContinuation15fz=mlHeroContinuation15ev.active;
            const bool valid15fz=etaValid15fz && (useContinuation15fz ?
                mlHeroContinuation15ev.valid : mlHeroPacketTransportValid15ev);
            const Spectrum *post15fz=useContinuation15fz ?
                mlHeroContinuation15ev.tp : mlHeroLaneThroughput15ev;
            const u_int count15fz=useContinuation15fz ?
                mlHeroContinuation15ev.count : mlHeroLaneCount15ev;
            double beta15fz=0.;
            bool candidateValid15fz=valid15fz && count15fz>0u && count15fz<=8u;
            for(u_int i=0;candidateValid15fz && i<count15fz;++i) {
                const Spectrum &v=post15fz[i];
                double b=0.;
                candidateValid15fz=MLHeroPathRRScalar15fz(v.c[0],v.c[1],v.c[2],eta15fz[i],&b);
                beta15fz=std::max(beta15fz,b);
            }
            const float baseline15fz=nativeRR15fz ?
                RenderEngine::RussianRouletteProb(bsdfSample,rrImportanceCap) : 1.f;
            bool selected15fz=false;
            rrProb=MLHeroPathRRSelect15fz(baseline15fz,candidateValid15fz,beta15fz,
                rrImportanceCap,&selected15fz);
            const float random15fz=sampler.GetSample(sampleOffset+8);
            const bool killed15fz=rrProb<=0.f || rrProb<random15fz;
            if(mlHeroDiagnostics15fg) {
                const unsigned kind15fz=glassRR15fz?0u:(bsdf.GetMaterialType()==MATTE?1u:
                    (bsdf.GetMaterialType()==METAL2?2u:3u));
                MLHeroPathRRRecord15fz(kind15fz,selected15fz,baseline15fz,rrProb,random15fz,killed15fz);
                if(mlHeroPathRRStats15fz.details++<24u) {
                    std::lock_guard<std::mutex> lock(mlHeroPathDebugMutex15ev);
                    FILE *f=MLHeroPathOpenLog15gj("a");
                    if(f) {
                        fprintf(f,"phase15fz PATH_RR_DECISION material=%u depth=%u nativeRR=%u glassRR=%u selected=%u validEta=%u continuation=%u activeLanes=%u beta=%.17g baselineQ=%.9g liveQ=%.9g random=%.9g killed=%u currentRRExcluded=1 compensationOnce=1\n",
                            (u_int)bsdf.GetMaterialType(),pathInfo.depth.depth,nativeRR15fz?1u:0u,
                            glassRR15fz?1u:0u,selected15fz?1u:0u,etaValid15fz?1u:0u,
                            useContinuation15fz?1u:0u,count15fz,beta15fz,baseline15fz,rrProb,random15fz,killed15fz?1u:0u);
                        fclose(f);
                    }
                }
            }
            if(killed15fz)break;
            bsdfSample/=rrProb;
            if(mlHeroPacketTransportValid15ev)
                for(u_int i=0;i<mlHeroLaneCount15ev;++i)mlHeroLaneThroughput15ev[i]/=rrProb;
            if(mlHeroContinuation15ev.active && mlHeroContinuation15ev.valid)
                for(u_int i=0;i<mlHeroContinuation15ev.count;++i)mlHeroContinuation15ev.tp[i]/=rrProb;
            for(u_int i=0;i<mlHeroLaneCount15ev;++i) {
                glossy2AppliedFactor15ev[i]/=rrProb;
                metal2LaneValue15ev[i]/=rrProb;
            }
        }

		if (metal2Audit15ev)
			MLHeroPathLogMetal2Audit15ev("BOUNCE", bsdf, true,
				metal2ValidBefore15ev, mlHeroPacketTransportValid15ev,
				metal2ValidBefore15ev, metal2ValidBefore15ev && mlHeroPacketTransportValid15ev,
				metal2Mode15ev, rrProb, mlHeroLaneCount15ev, metal2LaneOK15ev,
				metal2LaneValue15ev, metal2TpBefore15ev, mlHeroLaneThroughput15ev);

		if (glossy2Audit15ev)
			MLHeroPathLogGlossy2Transport15ev(pathInfo.depth.depth, bsdfEvent,
				glossy2ValidBefore15ev, mlHeroPacketTransportValid15ev, glossy2Mode15ev,
				rrProb, mlHeroLaneCount15ev, glossy2HelperOK15ev,
				glossy2AppliedFactor15ev, glossy2TpBefore15ev, mlHeroLaneThroughput15ev);

		MLHeroPathLogGlassTransport15ev(glassAuditId15ev, glassMode15ev,
			mlHeroPacketTransportValid15ev, mlDispersionSnapshotTaken, rrProb,
			mlHeroLaneCount15ev, glassTpBefore15ev, mlHeroLaneThroughput15ev);

		if(eyeHybridAudit15pv) {
			// Shadow/pass-through sampling carries a different PDF history; mark it unavailable.
			mlHeroHybridPrevious15pw.available=mlHeroPathNativeSample15fg &&
				std::isfinite(bsdfPdfW) && bsdfPdfW>=0.f && std::isfinite(rrProb) && rrProb>0.f && rrProb<=1.f;
			mlHeroHybridPrevious15pw.nativeRR=nativeRR15fz;
			mlHeroHybridPrevious15pw.rawPdf=bsdfPdfW;
			mlHeroHybridPrevious15pw.q=rrProb;
			mlHeroHybridPrevious15pw.depth=pathInfo.depth.depth;
			mlHeroHybridPrevious15pw.material=static_cast<unsigned>(bsdf.GetMaterialType());
		}
		pathThroughput *= bsdfSample;
		verify (!pathThroughput.IsNaN() && !pathThroughput.IsInf());

		if (stackTrace && (startsFloorPath || bsdf.GetMaterialType() == GLASS)) {
			auto &trace = *stackTrace;
			if (trace.size == trace.steps.size())
				trace.truncated = true;
			else {
				if (bsdf.GetMaterialType() == GLASS)
					traceGlass.emplace_back(trace.size, bsdf);
				auto &step = trace.steps[trace.size++];
				step = {};
				step.depth = pathInfo.depth.depth;
				step.mesh = eyeRayHit.meshIndex;
				step.event = bsdfEvent;
				step.entering = bsdf.hitPoint.intoObject;
				step.eventPdf = bsdfPdfW;
				step.rr = rrProb;
				step.cosine = AbsDot(bsdf.hitPoint.fixedDir, bsdf.hitPoint.shadeN);
				if (startsFloorPath) {
					step.mixPdf = bsdfPdfW;
					step.rawBsdf = bsdfPdfW * guidingDensityCorrection;
					step.guidePdf = proposal ? proposal->Pdf(sampledDir, 0.f) / proposal->fraction : 0.f;
				}
				step.position[0] = bsdf.hitPoint.p.x;
				step.position[1] = bsdf.hitPoint.p.y;
				step.position[2] = bsdf.hitPoint.p.z;
				step.direction[0] = sampledDir.x;
				step.direction[1] = sampledDir.y;
				step.direction[2] = sampledDir.z;
				for (unsigned i = 0; i < 3; ++i)
					step.classic[i] = pathThroughput.c[i];
				const auto &continuation = mlHeroContinuation15ev;
				const bool useContinuation = continuation.active && continuation.valid;
				step.laneCount = useContinuation ? continuation.count :
					(mlHeroPacketTransportValid15ev ? mlHeroLaneCount15ev : 0u);
				const auto *lane = useContinuation ? continuation.tp : mlHeroLaneThroughput15ev;
				for (unsigned i = 0; i < step.laneCount; ++i) {
					step.lane[i] = lane[i].c[0];
					step.wavelengths[i] = GetMLHeroWaveLengthAt(i);
				}
			}
		}

		if (smsMetalPrimary && mlHeroPacketTransportValid15ev && rrProb == 1.f &&
				mlHeroPathNativeSample15fg && bsdfEvent == (DIFFUSE | REFLECT) && bsdfPdfW > 0.f) {
			smsMetalReceiver.emplace(bsdf);
			smsMetalReceiverPdf = bsdfPdfW;
		}
		const unsigned meshDepth = pathInfo.depth.depth;
        // 15th BEGIN keep only T-R-T on a single glass mesh.
        if (smsSideReceiver && smsHasMeshLights && !smsSphereOnly &&
                mlHeroPathNativeSample15fg && bsdfEvent == (DIFFUSE | REFLECT)) {
            smsSideNative = SMSGlassSideNative15th{eyeRay, eyeRayHit, bsdf.hitPoint.passThroughEvent,
                receiverDepth, smsReceiverLanes};
        } else if (smsSideNative) {
            const unsigned i = smsSideNative->count;
            const auto expected = i == 1u ? (SPECULAR | REFLECT) : (SPECULAR | TRANSMIT);
            if (i >= 3u || meshDepth != smsSideNative->depth + i + 2u || !mlHeroPathNativeSample15fg ||
                    bsdf.GetMaterialType() != GLASS || bsdfEvent != expected ||
                    (i && eyeRayHit.meshIndex != smsSideNative->meshIndex)) {
                smsSideNative.reset();
            } else {
                smsSideNative->meshIndex = eyeRayHit.meshIndex;
                smsSideNative->points[i] = bsdf.hitPoint.p;
                ++smsSideNative->count;
            }
        }
        // 15th END
		// 15rs BEGIN validate the camera-side transmission actually sampled by PATH
		if (smsCameraPrefix) {
			const bool entering = meshDepth % 2u != 0u;
			// 15sx: the shared camera prefix already carries its RR compensation.
			smsCameraPrefix = meshDepth <= causticChainLimit && cleanSMSIntersection &&
				mlHeroPathNativeSample15fg && bsdf.GetMaterialType() == GLASS &&
				bsdfEvent == (SPECULAR | TRANSMIT) && bsdf.hitPoint.intoObject == entering &&
				(entering || (eyeRayHit.meshIndex == smsCameraMesh &&
					Dot(bsdf.hitPoint.geometryN, smsCameraEntryNormal) <= -1.f + 1e-5f)) &&
				SMS15ruSupportedGlass(static_cast<const GlassMaterial &>(bsdf.GetSceneObject().GetMaterial()),
					bsdf.hitPoint);
			if (smsCameraPrefix && entering) {
				smsCameraMesh = eyeRayHit.meshIndex;
				smsCameraEntryNormal = bsdf.hitPoint.geometryN;
			}
		}
		// 15rs END validate the camera-side transmission actually sampled by PATH
		if (trackGlossyGlassEye && cleanSMSIntersection && mlHeroPathNativeSample15fg) {
			if (meshDepth == 1u)
				firstGlossyReflection = SMS15seGlossy2Receiver(bsdf) &&
					(bsdfEvent == (GLOSSY | REFLECT) || bsdfEvent == (DIFFUSE | REFLECT));
			else if (meshDepth == 2u)
				exteriorGlassReflection = firstGlossyReflection && bsdf.hitPoint.intoObject &&
					bsdf.GetMaterialType() == GLASS && bsdfEvent == (SPECULAR | REFLECT) &&
					SMS15ruGlassRejection(static_cast<const GlassMaterial &>(bsdf.GetSceneObject().GetMaterial()),
						bsdf.hitPoint, true) == sms15sg::GlassRejection::None;
		}
		// 15sn BEGIN keep sampled ideal-glass reflection and transmission for sphere lighting
		smsSphereCameraPrefix = smsSphereCameraPrefix && meshDepth <= SMS15tjUsePathDepth &&
			cleanSMSIntersection && mlHeroPathNativeSample15fg && bsdf.GetMaterialType() == GLASS &&
			(bsdfEvent == (SPECULAR | TRANSMIT) || bsdfEvent == (SPECULAR | REFLECT));
		if (smsSphereCameraPrefix && bsdfEvent == (SPECULAR | REFLECT))
			smsSphereCameraReflected = true;
		// 15sn END keep sampled ideal-glass reflection and transmission for sphere lighting
		// 15rp BEGIN capture actual sampled native PDFs
		const bool smsNativeReceiver = smsCombined && !smsSphereOnly && smsReceiver &&
			(smsShortMesh ? smsVertexBudget >= 2u : smsFixedEight);
		const unsigned environmentReceiverLightTypes =
			(smsGlossyEnvironment || (!smsSphereOnly && smsReceiver && smsVertexBudget >= 2u)) ?
			directionalLightTypes : 0u;
		const bool smsReceiverBounce = bsdfEvent == (DIFFUSE | REFLECT) && MNEE15rbMeshFilmMatte(bsdf);
		const bool smsGlossyBounce = bsdfEvent == (GLOSSY | REFLECT) &&
			(smsGlossyEnvironment || (smsReceiver && bsdf.GetMaterialType() == METAL2));
		if ((smsNativeReceiver || environmentReceiverLightTypes || (auditSMSNative && meshDepth == 1u)) &&
				cleanSMSIntersection && rrProb == 1.f && mlHeroPathNativeSample15fg &&
				bsdfPdfW > 0.f && (smsReceiverBounce || smsGlossyBounce)) {
			smsNative.emplace();
			smsNative->combinedEligible = smsNativeReceiver;
			smsNative->environmentLightTypes = environmentReceiverLightTypes;
			smsNative->combinedVertexBudget = smsVertexBudget;
			smsNative->vertexBudget = auditSMSNative && meshDepth == 1u ? Max(8u, smsVertexBudget) : smsVertexBudget;
			smsNative->receiverDepth = receiverDepth;
			smsNative->receiverLanes = smsReceiverLanes;
			smsNative->receiverAfterDispersion = mlDispersionSnapshotTaken;
			smsNative->receiverRay = eyeRay;
			smsNative->receiverHit = eyeRayHit;
			smsNative->receiverPoint = bsdf.hitPoint.p;
			smsNative->passThrough = bsdf.hitPoint.passThroughEvent;
			smsNative->receiverPdfW = bsdfPdfW;
			smsNative->receiverHeroThroughput = smsReceiverHeroThroughput;
		} else if (smsNative) {
			const unsigned lightDepth = meshDepth - smsNative->receiverDepth;
			if (lightDepth < 2u || lightDepth > smsNative->vertexBudget + 1u || rrProb != 1.f ||
					!mlHeroPathNativeSample15fg || bsdf.GetMaterialType() != GLASS ||
					bsdfEvent != (SPECULAR | TRANSMIT) || !(bsdfPdfW > 0.f) ||
					!SMS15ruSupportedGlass(static_cast<const GlassMaterial &>(bsdf.GetSceneObject().GetMaterial()),
						bsdf.hitPoint))
				smsNative.reset();
			else {
				auto &vertex = smsNative->vertices.emplace_back();
				if (!mnee15rb::SetupVertex(bsdf, eyeRayHit.meshIndex, GetMLHeroWaveLengthAt(0u), &vertex))
					smsNative.reset();
				else {
					smsNative->vertexCount = lightDepth - 1u;
					smsNative->glassMass *= bsdfPdfW;
				}
			}
		}
		// 15rp END capture actual sampled native PDFs
		if (cameraGlassPrefix && meshDepth <= 2u) {
			const bool entering = meshDepth == 1u;
			const auto &hitPoint = bsdf.hitPoint;
			cameraGlassPrefix = mlHeroPathNativeSample15fg && rrProb == 1.f &&
				bsdf.GetMaterialType() == GLASS && bsdfEvent == (SPECULAR | TRANSMIT) &&
				hitPoint.intoObject == entering &&
				(entering || (eyeRayHit.meshIndex == cameraGlassMesh &&
					Dot(hitPoint.geometryN, cameraGlassEntryNormal) <= -1.f + 1e-5f)) &&
				MNEE15rbMeshFilmGlass(static_cast<const GlassMaterial &>(bsdf.GetSceneObject().GetMaterial()),
					hitPoint, true);
			if (cameraGlassPrefix && auditCameraTransmission) {
				const auto &glass = static_cast<const GlassMaterial &>(bsdf.GetSceneObject().GetMaterial());
				cameraTransmissionReference *= MNEE15rbCameraInterfaceTransmission(glass, hitPoint);
				// Undo the two sampled transmission probabilities before comparing physical throughput.
				cameraTransmissionEventMass *= bsdfPdfW;
			}
			if (cameraGlassPrefix && entering) {
				cameraGlassMesh = eyeRayHit.meshIndex;
				cameraGlassEntryNormal = hitPoint.geometryN;
			}
		}
		if (cleanNativeMeshSegment && (meshDepth == 1u || (meshDepth == 3u && meshFilmReceiver)) &&
				mlHeroPathNativeSample15fg && bsdf.GetMaterialType() == MATTE &&
				!bsdf.IsShadowCatcher() && bsdfEvent == (DIFFUSE | REFLECT)) {
			nativeMeshPrefix.valid = true;
			nativeMeshPrefix.filmEligible = meshFilmReceiver;
			nativeMeshPrefix.receiverDepth = meshDepth - 1u;
			nativeMeshPrefix.cameraHeroOnly = meshFilmThroughGlass && cameraHeroOnly;
			nativeMeshPrefix.lightDispersive = false;
			nativeMeshPrefix.receiverRay = eyeRay;
			nativeMeshPrefix.receiverHit = eyeRayHit;
			nativeMeshPrefix.receiver = bsdf.hitPoint.p;
			nativeMeshPrefix.receiverSamplingNormal =
				bsdf.hitPoint.intoObject ? bsdf.hitPoint.shadeN : -bsdf.hitPoint.shadeN;
			nativeMeshPrefix.receiverPdfW = bsdfPdfW;
			nativeMeshPrefix.receiverRR = rrProb;
			nativeMeshPrefix.receiverPassThrough = bsdf.hitPoint.passThroughEvent;
			nativeMeshPrefix.receiverMatteLaneCount = 0;
			// 15rg BEGIN primary Matte throughput after bounce
			if (auditPrimaryMatte && mlHeroPacketTransportValid15ev) {
				const float after = mlHeroLaneThroughput15ev[0].c[0];
				if (primaryMatteBefore > 0.f && std::isfinite(primaryMatteBefore) &&
						after >= 0.f && std::isfinite(after)) {
					nativeMeshPrefix.receiverMatteFactors[0] = static_cast<double>(after) / primaryMatteBefore * rrProb;
					nativeMeshPrefix.receiverMatteLaneCount = 1u;
				}
			}
			// 15rg END primary Matte throughput after bounce
			if (auditMatte && mlHeroContinuation15ev.valid) {
				// Compare the native continuation multiplier with Eval / PdfW.
				// Both exclude RR, glass transport, light radiance and MIS.
				for (unsigned lane = 0; lane < mlHeroContinuation15ev.count; ++lane) {
					const float before = matteThroughputBefore[lane];
					const float after = mlHeroContinuation15ev.tp[lane].c[0];
					if (!(before > 0.f && std::isfinite(before) && after >= 0.f && std::isfinite(after))) {
						nativeMeshPrefix.receiverMatteLaneCount = 0;
						break;
					}
					nativeMeshPrefix.receiverMatteFactors[lane] = static_cast<double>(after) / before * rrProb;
					++nativeMeshPrefix.receiverMatteLaneCount;
				}
			}
		} else if (nativeMeshPrefix.valid) {
			const unsigned depth = meshDepth - nativeMeshPrefix.receiverDepth;
			nativeMeshPrefix.valid = depth >= 2u && depth <= 3u && mlHeroPathNativeSample15fg &&
				bsdf.GetMaterialType() == GLASS && bsdfEvent == (SPECULAR | TRANSMIT) &&
				bsdf.hitPoint.intoObject == (depth == 2u) &&
				(depth == 2u || eyeRayHit.meshIndex == nativeMeshPrefix.glass[0].hit.meshIndex);
			if (nativeMeshPrefix.valid) {
				nativeMeshPrefix.lightDispersive |= bsdf.HasMLHeroGlassDispersion();
				nativeMeshPrefix.glass[depth - 2u] = {
					eyeRay, eyeRayHit, bsdf.hitPoint.geometryN, bsdf.hitPoint.passThroughEvent, bsdfPdfW, rrProb};
			}
		}

		// This is valid for irradiance AOV only if it is not a SPECULAR material and
		// first path vertex. Set or update sampleResult.irradiancePathThroughput
		if (sampleResult.firstPathVertex) {
			if (!(bsdf.GetEventTypes() & SPECULAR))
				sampleResult.irradiancePathThroughput = INV_PI * AbsDot(bsdf.hitPoint.shadeN, sampledDir) *
					guidingDensityCorrection / rrProb;
			else
				sampleResult.irradiancePathThroughput = Spectrum();
		} else
			sampleResult.irradiancePathThroughput *= bsdfSample;

		if (smsCombined && device && cleanSMSIntersection && (bsdfEvent & SPECULAR) &&
				bsdf.GetMaterialType() == GLASS && bsdf.hitPoint.mesh->GetBevelRadius() == 0.f &&
				SMS15ruSupportedGlass(static_cast<const GlassMaterial &>(bsdf.GetSceneObject().GetMaterial()),
					bsdf.hitPoint)) {
			continuationGlassMesh = eyeRayHit.meshIndex;
			eyeRay.Update(bsdf.hitPoint.p, sampledDir);
			eyeRay.mint = 0.f;
		} else
			eyeRay.Update(bsdf.GetRayOrigin(sampledDir), sampledDir);
	}

	// ML HERO split-radiance (packet reconstruction is disabled after dispersion):
	// final = before + legacy_after * HERO_RGB + CIE_after
	// Applied CIE endpoints are kept out of the legacy HERO color operation.
	if (mlHeroEnabled && mlDispersionSnapshotTaken) {
		const Spectrum mlDispersionColor = GetMLDispersionSampleColor();

		for (u_int i = 0; i < sampleResult.radiance.Size(); ++i) {
			const Spectrum cie15ev = (i < mlHeroContinuation15ev.cieRadiance.size()) ?
                mlHeroContinuation15ev.cieRadiance[i] : Spectrum();
            const Spectrum total = sampleResult.radiance[i];
            const Spectrum finalRgb = MLHeroPathContinuationSplit15ev(
                mlRadianceBeforeDispersion[i], total, cie15ev, mlDispersionColor);
            sampleResult.radiance[i] = finalRgb;
            for (auto *probe : mnee15rbCurrentSplitProbes)
                if (probe && probe->lightGroup == i)
                    FinishMNEE15rbSplitProbe(*probe, mlRadianceBeforeDispersion[i], total,
                        cie15ev, mlDispersionColor, finalRgb);
		}
	}

	// Commit training only after this path has used its immutable proposal.
    if (trainGuiding && !sampleResult.isHoldout) {
        float contribution = sampleRadianceY() - radianceBeforeGuiding;
        if (mixedTrainingNeedsPrefixTransform) {
            const Spectrum correction = mixedTrainingPrefix * (GetMLDispersionSampleColor() - Spectrum(1.f));
            contribution -= correction.Y();
        }
        if (guidingBackend) {
            if (sphereTrainingLuminance > 0.f && std::isfinite(sphereTrainingLuminance))
                guidingBackend->ObserveTransmission(guidingKey,sphereTrainingLuminance);
            guidingBackend->Train(guidingKey,guidingPosition,guidingDirection,
                contribution * guidingTrainingCorrection * manifoldTrainingScale,guidingTrainingPdf);
        } else
            cpuPathGuiding->Train(guidingKey, guidingDirection, contribution, true, trainGuidingGlossy2);
    }

	MLHeroPathContinuationLog15ev("END", pathInfo.depth.depth, "EYE_PATH_COMPLETE",
        (BSDFEvent)0, 1.f, 0.f, Spectrum(), Spectrum());
	 mlHeroContinuation15ev.active = false;
// 15fg BEGIN
    if(mlHeroDiagnostics15fg && mlHeroEnabled) {
        mlHero15fgEyeResults.fetch_add(1ull,std::memory_order_relaxed);
        bool finite15fg=true;
        for(u_int group=0u;group<sampleResult.radiance.Size();++group)
            finite15fg=finite15fg && !sampleResult.radiance[group].IsNaN() && !sampleResult.radiance[group].IsInf();
        if(!finite15fg) mlHero15fgEyeNonfinite.fetch_add(1ull,std::memory_order_relaxed);
    }
// 15fg END


	sampleResult.rayCount += (float)(device->GetTotalRaysCount() - deviceRayCount);

	if (sampleResult.isHoldout) {
		sampleResult.radiance.Clear();
		sampleResult.albedo = Spectrum();
	}

	if (measureStack && floorAudit->InPeakROI(sampleResult.pixelX, sampleResult.pixelY)) {
		float stackY = 0.f;
		for (const auto &hit : stackContributions)
			stackY += hit.rgb.Y();
		floorAudit->RecordEyePeak(sampleResult.pixelX, sampleResult.pixelY, sampleRadianceY(), stackY);
	}

	if (!sampleResult.isHoldout && !stackContributions.empty()) {
		if (mlDispersionSnapshotTaken)
			floorAudit->transformedContributions.fetch_add(stackContributions.size(), std::memory_order_relaxed);
		else
			for (const auto &hit : stackContributions)
				floorAudit->RecordContribution(sampleResult.pixelX, sampleResult.pixelY, hit.guided, hit.rgb);
	}

	if (photonGICache && (photonGICache->GetDebugType() == PhotonGIDebugType::PGIC_DEBUG_SHOWINDIRECTPATHMIX) &&
			!photonGIShowIndirectPathMixUsed)
		sampleResult.radiance[0] = Spectrum(1.f, 0.f, 0.f);
}

//------------------------------------------------------------------------------
// RenderEyeSample
//------------------------------------------------------------------------------

void PathTracer::RenderEyeSample(
	IntersectionDevice *device,
	SceneConstRef scene, FilmConstRef film,
	Sampler& sampler,
	vector<SampleResult> &sampleResults
) const {
	ResetEyeSampleResults(sampleResults);
	::SetMLHeroEnabled(mlHeroEnabled);
	mlHeroRoughGlassFresnelImportance = mlHeroRoughGlassFresnelImportanceConfig;
	mlHeroPathGlassFresnelTest = mlHeroGlassFresnelImportanceActive;
	const unsigned long long mlHeroPathSampleOrdinal15ev =
		mlHeroPathEyeSamples15ev.fetch_add(1ull, std::memory_order_relaxed) + 1ull;

	static thread_local u_int mlQuarterStep15ev = 0u;
	static thread_local float mlQuarterGroupPhase15ev = 0.f;
	static thread_local bool mlQuarterGroupValid15ev = false;
	std::optional<cpupathguiding::StackReplayState> stackReplay;
	if (const auto *audit = cpuPathGuidingFloorAudit.get(); audit && (audit->CaptureReplay() || audit->replayInput)) {
		auto &randomSampler = static_cast<RandomSampler &>(sampler);
		if (audit->replayInput && !audit->replayClaimed.exchange(true, std::memory_order_relaxed)) {
			const auto &input = *audit->replayInput;
			randomSampler.RestoreReplay(input.sampler);
			mlQuarterStep15ev = input.quarterStep;
			mlQuarterGroupPhase15ev = input.quarterPhase;
			mlQuarterGroupValid15ev = input.quarterValid;
		}
		if (audit->CaptureReplay())
			stackReplay = cpupathguiding::StackReplayState{randomSampler.SaveReplay(), mlQuarterStep15ev, mlQuarterGroupPhase15ev,
				mlQuarterGroupValid15ev, mlHeroPathSampleOrdinal15ev};
	}

	EyePathInfo pathInfo;
	Ray eyeRay;
	GenerateEyeRay(scene.GetCamera(), film, eyeRay, pathInfo.volume, sampler, sampleResults[0]);

	// ML HERO phase 15ev - CPU PATH parallel packet-throughput stage.
	//
	// Supported scalar and reflective bounces propagate a wavelength packet.
	// Valid direct-light/emission endpoints use CIE reconstruction; unsupported
	// transport retains the legacy fallback. Metal2 does not itself retire the
	// packet merely because its lane-0 Fresnel sets legacy spectral bookkeeping.
	SetMLHeroWavelengthCount(mlHeroEnabled ? (u_int)mlHeroWavelengthCount : 1u);

	if (mlHeroEnabled) {
		const u_int mlStrataCount = 16u;
		const float mlFilmSampleX = sampler.GetSample(0);
		const float mlFilmSampleY = sampler.GetSample(1);

		const u_int mlPixelX = Floor2UInt(mlFilmSampleX);
		const u_int mlPixelY = Floor2UInt(mlFilmSampleY);
		const float mlSubPixelX = mlFilmSampleX - mlPixelX;
		const float mlSubPixelY = mlFilmSampleY - mlPixelY;

		const u_int mlBaseStratum = Min(Floor2UInt(mlSubPixelX * mlStrataCount), mlStrataCount - 1u);
		const u_int mlPixelHash = (mlPixelX * 73856093u) ^ (mlPixelY * 19349663u);
		const u_int mlStratum = (mlBaseStratum + (mlPixelHash % mlStrataCount)) % mlStrataCount;
		const float mlSpectralU = (mlStratum + Clamp(mlSubPixelY, 0.f, 0.99999994f)) / mlStrataCount;

		// Quarter Phase Cycling, kept independent of packet lane count exactly as
		// in BIDIR. A thread-local four-sample group is sufficient here because
		// each PATH render thread owns its sampler sequence.

		float mlPacketU0 = mlSpectralU;
		const bool mlQuarterActive15ev = mlHeroQuarterCycling &&
				(mlHeroSamplingMode == 1) && (mlHeroWavelengthCount >= 2);
		const u_int mlQuarter15ev = mlQuarterStep15ev & 3u;

		if (mlQuarterActive15ev) {
			const float laneCount = (float)mlHeroWavelengthCount;
			const float phaseRange = 1.f / laneCount;
			const u_int stratumIndex = Min((u_int)Floor2Int(mlSpectralU * laneCount), (u_int)mlHeroWavelengthCount - 1u);
			const float stratum = (float)stratumIndex * phaseRange;
			const float localPhase = mlSpectralU - stratum;

			if (!mlQuarterGroupValid15ev || (mlQuarter15ev == 0u)) {
				mlQuarterGroupPhase15ev = localPhase;
				mlQuarterGroupValid15ev = true;
			}

			float packetPhase = mlQuarterGroupPhase15ev + (float)mlQuarter15ev * phaseRange * .25f;
			while (packetPhase >= phaseRange)
				packetPhase -= phaseRange;
			mlPacketU0 = Clamp(stratum + packetPhase, 0.f, 0.99999994f);
		} else
			mlQuarterGroupValid15ev = false;

		for (u_int lane = 0; lane < (u_int)mlHeroWavelengthCount; ++lane) {
			float mlU = mlPacketU0 + (float)lane / (float)mlHeroWavelengthCount;
			mlU -= Floor2Int(mlU);
			mlU = Clamp(mlU, 0.f, 0.99999994f);

			float mlSampleWeight = 1.f;
			float mlWaveLength;
			if (mlHeroSamplingMode == 3)
				mlWaveLength = MLHeroSampling3Sample(mlU, &mlSampleWeight);
			else if (mlHeroSamplingMode == 2)
				mlWaveLength = MLHeroSampling2Sample(mlU, &mlSampleWeight);
			else
				mlWaveLength = Lerp(mlU, 380.f, 780.f);

			if (lane == 0u)
				::SetMLDispersionWaveLength(mlWaveLength, mlSampleWeight);
			else
				SetMLHeroWaveLengthAt(lane, mlWaveLength, mlSampleWeight);
		}
		SetMLHeroActiveLane(0u);
		mlHeroPathPacketSamples15ev.fetch_add(1ull, std::memory_order_relaxed);
		if (mlQuarterActive15ev)
			mlHeroPathQuarterSamples15ev.fetch_add(1ull, std::memory_order_relaxed);
		MLHeroPathLogPacket15ev(mlHeroPathSampleOrdinal15ev, mlHeroSamplingMode,
			mlHeroWavelengthCount, mlQuarterActive15ev, mlQuarter15ev, mlSpectralU, mlPacketU0);
		++mlQuarterStep15ev;
	}

// 15fh BEGIN diagnostic-only
    MLHeroCycle15fh();
    MLHeroBegin15fh(sampleResults[0].filmX,sampleResults[0].filmY,film.GetWidth(),film.GetHeight());
// 15fh END
	SampleResult &sample = sampleResults[0];
	std::optional<SMSFilm15tf> isolated;
	if (mlHeroSMSFilm15rn && !hybridBackForwardEnable && !photonGICache)
		isolated.emplace(sample.radiance.Size());
	RenderEyePath(device, scene, sampler, pathInfo, eyeRay, Spectrum(1.f), sampleResults,
		isolated ? &*isolated : nullptr, stackReplay ? &*stackReplay : nullptr);
	MLHeroFinish15fh(sample);
	mlHeroPathGlassFresnelTest = false;
	if (isolated) {
		isolated->Publish(sample);
		if (sample.isHoldout)
			sample.radiance.Clear();
		else if (mlHeroMNEEDiagnostic15rb && isolated->contributions)
			smsIsolatedContributions15tf.fetch_add(isolated->contributions, std::memory_order_relaxed);
	}


}

//------------------------------------------------------------------------------
// RenderLightSample methods
//------------------------------------------------------------------------------

SampleResult &PathTracer::AddLightSampleResult(vector<SampleResult> &sampleResults,
		FilmConstRef film) {
	const u_int size = sampleResults.size();
	sampleResults.resize(size + 1);

	SampleResult &sampleResult = sampleResults[size];
	sampleResult.Init(&lightSampleResultsChannels, film.GetRadianceGroupCount());

	return sampleResult;
}

void PathTracer::ConnectToEye(IntersectionDevice *device,
		SceneConstRef scene,
		FilmConstRef film, const float time,
		const float u0, const float u1, const float u2,
		const LightSource &light, const BSDF &bsdf, 
		const Spectrum &flux, const LightPathInfo &pathInfo,
		vector<SampleResult> &sampleResults) const {
	// I don't connect camera invisible objects with the eye
	if (bsdf.IsCameraInvisible() || bsdf.IsDelta())
		return;

	// Test if the point-camera connection is valid
	float filmX, filmY;
	bool sampleSuccess;
	Ray eyeRay;
	Vector eyeDir;
	float eyeDistance = 0;
	Point lensPoint = pathInfo.lensPoint;
    if (scene.GetCamera().GetType() == Camera::ORTHOGRAPHIC){
		// Orthographic camera needs to be handled separately,
		// lensPoint can not be used as a target here
		Point p = bsdf.hitPoint.p;
		eyeDir = scene.GetCamera().GetDir();
		// calculate distance from vertex to camera plane
		const float D = -eyeDir.x*lensPoint.x - eyeDir.y*lensPoint.y - eyeDir.z*lensPoint.z;
		eyeDistance = eyeDir.x*p.x + eyeDir.y*p.y + eyeDir.z*p.z + D;
		eyeDistance = fabsf(eyeDistance);
		eyeRay = Ray(bsdf.hitPoint.p, eyeDir,
			0.f,
			eyeDistance,
			time);
		// Do not clamp the ray here because of the check inside ProjectToImage
		sampleSuccess = scene.GetCamera().ProjectToImage(&eyeRay, &filmX, &filmY);
	} else {
		eyeDir = Vector(bsdf.hitPoint.p - lensPoint);
		eyeDistance = eyeDir.Length();
		eyeDir /= eyeDistance;
		eyeRay = Ray(lensPoint, eyeDir,
			0.f,
			eyeDistance,
			time);
		// Do not clamp the ray here because of the check inside GetSamplePosition
		sampleSuccess = scene.GetCamera().GetSamplePosition(&eyeRay, &filmX, &filmY);
	}

	if (!sampleSuccess)
		return;

	// Test if the bsdf evaluates to black
	BSDFEvent event;
	const Spectrum bsdfEval = bsdf.Evaluate(-eyeDir, &event);

	if (bsdfEval.Black())
		return;

	// Trace a shadow ray
	scene.GetCamera().ClampRay(&eyeRay); // Clamp the ray here (see comment above)
	// I have to flip the direction of the traced ray because
	// the information inside PathVolumeInfo are about the path from
	// the light toward the camera (i.e. ray.o would be in the wrong
	// place).
	Ray traceRay(bsdf.GetRayOrigin(-eyeRay.d), -eyeRay.d,
			eyeDistance - eyeRay.maxt,
			eyeDistance - eyeRay.mint,
			time);
	traceRay.UpdateMinMaxWithEpsilon();

	RayHit traceRayHit;
	BSDF bsdfConn;
	Spectrum connectionThroughput;
	PathVolumeInfo volInfo = pathInfo.volume; // I need to use a copy here
	const bool shadowIntersection = scene.Intersect(device, LIGHT_RAY | CAMERA_RAY, &volInfo, u0, &traceRay, &traceRayHit, &bsdfConn,
			&connectionThroughput);

	if (shadowIntersection)
		return;

	float fluxToRadianceFactor;
	scene.GetCamera().GetPDF(eyeRay, eyeDistance, filmX, filmY, nullptr, &fluxToRadianceFactor);

	SampleResult &sampleResult = AddLightSampleResult(sampleResults, film);
	sampleResult.filmX = filmX;
	sampleResult.filmY = filmY;

	sampleResult.pixelX = Floor2UInt(filmX);
	sampleResult.pixelY = Floor2UInt(filmY);

#if !defined(NDEBUG)
	const u_int *subRegion = film.GetSubRegion();
#endif
	assert (sampleResult.pixelX >= subRegion[0]);
	assert (sampleResult.pixelX <= subRegion[1]);
	assert (sampleResult.pixelY >= subRegion[2]);
	assert (sampleResult.pixelY <= subRegion[3]);

	sampleResult.isCaustic = pathInfo.IsCausticPath(event, bsdf.GetGlossiness(), hybridBackForwardGlossinessThreshold);

	// Add radiance from the light source
	sampleResult.radiance[light.GetID()] = connectionThroughput * flux * fluxToRadianceFactor * bsdfEval;
}

//------------------------------------------------------------------------------
// RenderLightSample
//------------------------------------------------------------------------------

void PathTracer::RenderLightSample(IntersectionDevice *device,
		SceneConstRef scene, FilmConstRef film,
		Sampler& sampler, vector<SampleResult> &sampleResults,
		const ConnectToEyeCallBackType &ConnectToEyeCallBack) const {
	sampleResults.clear();
	::SetMLHeroEnabled(mlHeroEnabled);
	mlHeroRoughGlassFresnelImportance = mlHeroRoughGlassFresnelImportanceConfig;
	MLHeroLightBegin15pq();
	MLHeroPathLightRRBegin15pt();

	// ML CPU PATH HERO for the optional CPU light-tracing path. Keep this
	// state independent from the eye path and reuse the first light BSDF-X
	// sample as wavelength source (same no-extra-dimension strategy).
	if (mlHeroEnabled) {
		const float mlLightU = sampler.GetSample(lightSampleBootSize + 4);
		if (mlHeroSamplingMode == 3) {
			float mlSampleWeight;
			const float mlWaveLength = MLHeroSampling3Sample(mlLightU, &mlSampleWeight);
			::SetMLDispersionWaveLength(mlWaveLength, mlSampleWeight);
		} else if (mlHeroSamplingMode == 2) {
			float mlSampleWeight;
			const float mlWaveLength = MLHeroSampling2Sample(mlLightU, &mlSampleWeight);
			::SetMLDispersionWaveLength(mlWaveLength, mlSampleWeight);
		} else
			::SetMLDispersionWaveLength(Lerp(mlLightU, 380.f, 780.f));
	}

	Spectrum lightPathFlux;
	// 15pt diagnostic-only relative transport: unit start, deliberately
	// independent from light emission and light selection/emission PDFs.
	Spectrum relativeRRThroughput15pt(1.f);
	bool relativeRRValid15pt=true;

	const float timeSample = sampler.GetSample(8);
	const float time = scene.GetCamera().GenerateRayTime(timeSample);

	// Select one light source
	float lightPickPdf = 0.f;
	auto light = scene.GetLightSources().GetEmitLightStrategy().
			SampleLights(scene, sampler.GetSample(0), &lightPickPdf);
	MLHeroLightSelection15pq(bool(light), lightPickPdf);

	if (light) {
		// Initialize the light path
		Ray nextEventRay;
		float lightEmitPdfW = 0.f;
		float lightPosU0, lightPosU1, lightDirU0, lightDirU1;
		sampler.GetSample2D(1u, &lightPosU0, &lightPosU1);
		sampler.GetSample2D(3u, &lightDirU0, &lightDirU1);
		lightPathFlux = light->Emit(scene,
				time, lightPosU0, lightPosU1,
				lightDirU0, lightDirU1, sampler.GetSample(5),
				nextEventRay, lightEmitPdfW);
		MLHeroLightEmission15pq(lightPathFlux, lightEmitPdfW);

		const float launchPdf = lightEmitPdfW * lightPickPdf;
		if (lightPathFlux.Black() || lightPathFlux.IsNaN() || lightPathFlux.IsInf() ||
				!(lightEmitPdfW > 0.f) || !(lightPickPdf > 0.f) ||
				!(launchPdf > 0.f) || !std::isfinite(launchPdf)) {
			MLHeroLightFinish15pq(sampleResults);
			return;
		}

		lightPathFlux /= launchPdf;
		if (lightPathFlux.IsNaN() || lightPathFlux.IsInf()) {
			MLHeroLightFinish15pq(sampleResults);
			return;
		}

		LightPathInfo pathInfo;
		bool trackGlassPrefix = mlHeroMNEEDiagnostic15rb && hybridBackForwardEnable &&
			!ConnectToEyeCallBack && light->GetType() == TYPE_SPHERE;
		unsigned glassTransmissions = 0;

		/*
		// Sample a point on the camera lens
		if (!scene.GetCamera().SampleLens(time, sampler.GetSample(6), sampler.GetSample(7),
				&pathInfo.lensPoint))
			return;
		*/

		//----------------------------------------------------------------------
		// Trace the light path
		//----------------------------------------------------------------------

		while (pathInfo.depth.depth < maxPathDepth.depth) {
			const u_int sampleOffset = lightSampleBootSize +  pathInfo.depth.depth * lightSampleStepSize;

			RayHit nextEventRayHit;
			BSDF bsdf;
			Spectrum connectionThroughput;
			const bool hit = scene.Intersect(device, LIGHT_RAY | INDIRECT_RAY, &pathInfo.volume, sampler.GetSample(sampleOffset),
					&nextEventRay, &nextEventRayHit, &bsdf,
					&connectionThroughput);
			MLHeroLightVertex15pq(pathInfo.depth.depth, hit);
			if (!hit) {
				// Ray lost in space...
				break;
			}

			// Check if it is something with a not black shadow transparency
			// and stop if it has. Direct light sampling will take care of
			// this kind of paths.
			if (!bsdf.GetPassThroughShadowTransparency().Black() & !bsdf.GetPassThroughShadowTransparencyOverride()) {
				MLHeroLightTransparencyStop15pq();
				break;
			}

			// Something was hit

			lightPathFlux *= connectionThroughput;
			MLHeroPathLightRRAdvance15pt(relativeRRThroughput15pt,
				relativeRRValid15pt,connectionThroughput,true);

			//--------------------------------------------------------------
			// Try to connect the light path vertex with the eye
			//--------------------------------------------------------------

			float lensU0, lensU1;
			sampler.GetSample2D(6u, &lensU0, &lensU1);
			scene.GetCamera().SampleLens(time, lensU0, lensU1, &pathInfo.lensPoint);

			const u_int sampleResultCountBefore = sampleResults.size();
			if (ConnectToEyeCallBack){
				ConnectToEyeCallBack(pathInfo, bsdf, light->GetID(), lightPathFlux, sampleResults);
			} else {
				float connectU0, connectU1;
				sampler.GetSample2D(sampleOffset + 1u, &connectU0, &connectU1);
				ConnectToEye(device, scene, film,
						nextEventRay.time,
						connectU0, connectU1,
						sampler.GetSample(sampleOffset + 3),
						*light, bsdf, lightPathFlux, pathInfo, sampleResults);
			}
			MLHeroLightConnect15pq(pathInfo.depth.depth, sampleResultCountBefore, sampleResults.size());
			if (trackGlassPrefix)
				RecordMNEE15rbLightCoverage(glassTransmissions, bsdf,
					sampleResults.size() > sampleResultCountBefore);

			if (pathInfo.depth.depth == maxPathDepth.depth - 1) {
				MLHeroLightDepthStop15pq();
				break;
			}

			//--------------------------------------------------------------
			// Build the next vertex path ray
			//--------------------------------------------------------------

			float bsdfPdf = 0.f;
			Vector sampledDir;
			BSDFEvent bsdfEvent;
			float cosSampleDir;
			float bsdfU0, bsdfU1;
			sampler.GetSample2D(sampleOffset + 4u, &bsdfU0, &bsdfU1);
			Spectrum bsdfSample = bsdf.Sample(&sampledDir,
						bsdfU0, bsdfU1,
					&bsdfPdf, &cosSampleDir, &bsdfEvent);
			MLHeroLightBSDF15pq(bsdfPdf, bsdfSample.Black());
			if (bsdfSample.Black())
				break;

			// 15ps: observe the exact light-side Glass transport convention.
			// BSDF::Sample() has already applied the IMPORTANCE/adjoint wrapper.
			// The radiance eta history below is counterfactual only and is never
			// used for a survival decision or throughput update.
			const bool transmit15ps=(bsdfEvent & TRANSMIT)!=0;
			const bool idealGlass15ps=bsdf.GetMaterialType()==GLASS &&
				(bsdfEvent & SPECULAR)!=0;
			// Classify only the sampled BSDF vertices. This is coverage
			// evidence, not an equivalence test of the two estimators.
			if (trackGlassPrefix) {
				trackGlassPrefix = !bsdf.IsVolume() && idealGlass15ps && transmit15ps &&
					!(bsdfEvent & REFLECT) && glassTransmissions < mnee15rb::MAX_VERTICES;
				if (trackGlassPrefix)
					++glassTransmissions;
			}
			bool etaHelperValid15ps=false;
			double eta2_15ps=1.;
			if(transmit15ps&&idealGlass15ps) {
				float nc=0.f,nt=0.f,ntLambda=0.f,fresnel=0.f,eta=0.f,eta2=0.f;
				float transport=0.f,directionDelta=0.f;
				Spectrum debug;
				etaHelperValid15ps=bsdf.EvaluateMLHeroGlassDebugAtWaveLength(
					sampledDir,bsdfEvent,bsdfPdf,GetMLHeroWaveLengthAt(0),
					&nc,&nt,&ntLambda,&fresnel,&eta,&eta2,&transport,
					&directionDelta,&debug);
				eta2_15ps=eta2;
			}
			bool adjointValid15ps=true;
			if(transmit15ps) {
				const double fixedNG=AbsDot(bsdf.hitPoint.fixedDir,bsdf.hitPoint.geometryN);
				const double sampledNG=AbsDot(sampledDir,bsdf.hitPoint.geometryN);
				adjointValid15ps=bsdf.hitPoint.fromLight&&std::isfinite(fixedNG)&&
					std::isfinite(sampledNG)&&fixedNG>1e-20&&sampledNG>=0.;
			}
			MLHeroPathLightRREta15pt(transmit15ps,idealGlass15ps,
				bsdf.hitPoint.fromLight,etaHelperValid15ps,eta2_15ps,
				adjointValid15ps);


			pathInfo.AddVertex(bsdf, bsdfEvent, hybridBackForwardGlossinessThreshold);

			// If it isn't anymore a (nearly) specular path, I can stop
			if (hybridBackForwardEnable && !pathInfo.IsSpecularPath() &&
					// This condition is added to "stabilize" Metropolis sampler
					// used in light tracing part of hybrid rendering. In this case
					// I render also some not-caustic sample to make an "easy"
					// computation of the avg. image luminance.
					(pathInfo.depth.diffuseDepth + pathInfo.depth.glossyDepth > 1)) {
				MLHeroLightNonSpecularStop15pq();
				break;
			}

			// Russian Roulette. Native behavior remains the exact fallback and is
			// completely untouched while the explicit light-tracing switch is off.
			const bool rrActive15ps=pathInfo.UseRR(rrDepth);
			const float rrProb15ps=RenderEngine::RussianRouletteProb(bsdfSample,rrImportanceCap);
			float rrRandom15ps=-1.f;
			bool survivedRR15ps=true;
			if(rrActive15ps) {
				rrRandom15ps=sampler.GetSample(sampleOffset+6);
				survivedRR15ps=rrProb15ps>=rrRandom15ps;
			}
			unsigned materialKind15ps=5u;
			switch(bsdf.GetMaterialType()) {
				case GLASS: materialKind15ps=0u;break;
				case ROUGHGLASS: materialKind15ps=1u;break;
				case MATTE: materialKind15ps=2u;break;
				case METAL2: materialKind15ps=3u;break;
				case GLOSSY2: materialKind15ps=4u;break;
				default:break;
			}
			const bool requested15ps=materialKind15ps<=1u?
				mlHeroRRGlassEtaExperiment:
				(materialKind15ps<=4u?mlHeroRRMaterialExperiment:false);
			MLHeroPathLightRRRecord15pt(materialKind15ps,pathInfo.depth.depth,
				requested15ps,rrActive15ps,rrProb15ps,rrRandom15ps,
				rrActive15ps&&!survivedRR15ps,lightPathFlux,
				relativeRRThroughput15pt,relativeRRValid15pt,bsdfSample,
				rrImportanceCap);

			const bool glassLightEligible15pu=mlHeroRRGlassLightTracingEnable&&
				hybridBackForwardEnable&&mlHeroEnabled&&mlHeroWavelengthCount>1&&
				materialKind15ps<=1u&&
				pathInfo.depth.depth>=mlHeroRRGlassLightTracingDepth;
			float glassLightQ15pu=1.f;
			double glassLightBeta15pu=0.;
			const bool glassLightValid15pu=glassLightEligible15pu&&
				MLHeroPathLightRRCandidate15pu(relativeRRThroughput15pt,
					relativeRRValid15pt,bsdfSample,mlHeroRRGlassLightTracingCap,
					&glassLightQ15pu,&glassLightBeta15pu);

			const bool selectedRRActive15pu=glassLightValid15pu||rrActive15ps;
			const float selectedRRQ15pu=glassLightValid15pu?
				glassLightQ15pu:rrProb15ps;
			float selectedRRRandom15pu=rrRandom15ps;
			if(glassLightValid15pu&&selectedRRRandom15pu<0.f)
				selectedRRRandom15pu=sampler.GetSample(sampleOffset+6);
			const bool selectedRRSurvived15pu=!selectedRRActive15pu||
				selectedRRQ15pu>=selectedRRRandom15pu;

			MLHeroPathLightRRRecord15pu(materialKind15ps,pathInfo.depth.depth,
				glassLightEligible15pu,glassLightValid15pu,glassLightQ15pu,
				glassLightBeta15pu,!selectedRRSurvived15pu,rrActive15ps,
				rrProb15ps,rrRandom15ps,rrActive15ps&&!survivedRR15ps,
				mlHeroRRGlassLightTracingCap);
			if(selectedRRActive15pu) {
				MLHeroLightRR15pq(selectedRRQ15pu,selectedRRSurvived15pu);
				if(!selectedRRSurvived15pu)break;
				bsdfSample/=selectedRRQ15pu;
			}

			MLHeroPathLightRRAdvance15pt(relativeRRThroughput15pt,
				relativeRRValid15pt,bsdfSample,false);
			lightPathFlux *= bsdfSample;
			verify (!lightPathFlux.IsNaN() && !lightPathFlux.IsInf());

			nextEventRay.Update(bsdf.GetRayOrigin(sampledDir), sampledDir);
		}
	}

	// ML HERO harmonized baseline: apply wavelength-to-RGB exactly once
	// to all SampleResults generated by this single light path.
	if (mlHeroEnabled) {
		const Spectrum mlDispersionColor = GetMLDispersionSampleColor();
		for (u_int i = 0; i < sampleResults.size(); ++i) {
			SampleResult &mlLightSampleResult = sampleResults[i];
			for (u_int j = 0; j < mlLightSampleResult.radiance.Size(); ++j)
				mlLightSampleResult.radiance[j] *= mlDispersionColor;
		}
	}
	MLHeroLightFinish15pq(sampleResults);
}

//------------------------------------------------------------------------------
// RenderSample
//------------------------------------------------------------------------------

bool PathTracer::HasToRenderEyeSample(PathTracerThreadState &state) const {
	// Check if I have to trace an eye or light path
	if (hybridBackForwardEnable) {
		const double ratio = state.eyeSampleCount / state.lightSampleCount;
		if ((hybridBackForwardPartition == 1.f) ||
				(ratio < hybridBackForwardPartition)) {
			// Trace an eye path
			state.eyeSampleCount += 1.0;
			return true;
		} else {
			// Trace a light path
			state.lightSampleCount += 1.0;
			return false;
		}
	} else {
		state.eyeSampleCount += 1.0;
		return true;
	}
}

void PathTracer::ApplyVarianceClamp(const PathTracerThreadState &state,
		vector<SampleResult> &sampleResults) const {
	// Variance clamping
	if (state.varianceClamping->hasClamping()) {
		for(u_int i = 0; i < sampleResults.size(); ++i) {
			SampleResult &sampleResult = sampleResults[i];

			// I clamp only eye paths samples (variance clamping would cut
			// SDS path values due to high scale of PSR samples)
			if (sampleResult.HasChannel(Film::RADIANCE_PER_PIXEL_NORMALIZED))
				state.varianceClamping->Clamp(state.GetFilm(), sampleResult);
		}
	}
}

void PathTracer::RenderSample(PathTracerThreadState &state) const {

	auto Render = [&]() {

		// Check if I have to trace an eye or light path
		if (HasToRenderEyeSample(state)) {
			// Trace an eye path
			auto& sampler = state.GetEyeSampler();
			auto& sampleResults = state.GetEyeSampleResults();
			RenderEyeSample(
				state.device,
				state.scene,
				state.GetFilm(),
				sampler,
				sampleResults
			);
			return std::make_tuple(std::ref(sampler), std::ref(sampleResults));
		} else {
			// Otherwise trace a light path
			auto& sampler = state.GetLightSampler();
			auto& sampleResults = state.GetLightSampleResults();
			RenderLightSample(
				state.device,
				state.scene,
				state.GetFilm(),
				sampler,
				sampleResults
			);
			return std::make_tuple(std::ref(sampler), std::ref(sampleResults));
		}
	};  // lambda

	// Render sample
	auto [sampler, sampleResults] = Render();
	assert(&sampleResults == &state.GetEyeSampleResults() || &sampleResults == &state.GetLightSampleResults());

	// Apply variance clamping
	ApplyVarianceClamp(state, sampleResults);

	sampler.NextSample(sampleResults);
}

//------------------------------------------------------------------------------
// ParseOptions
//------------------------------------------------------------------------------

static bool MNEEEyeRequested(const Properties &cfg, const Properties &defaults) {
    constexpr auto eye = "path.mlhero.mnee.eye.enable";
    constexpr auto diagnostic = "path.mlhero.mnee.diagnostic15rb.enable";
    // An explicit Eye setting takes precedence. Old configs that only
    // disabled the combined property retain the same disabled film sampler.
    return cfg.Get(defaults.Get(eye)).Get<bool>() &&
        (cfg.IsDefined(eye) || cfg.Get(defaults.Get(diagnostic)).Get<bool>());
}

void PathTracer::ParseOptions(
	luxrays::PropertiesConstRef cfg,
	const luxrays::Properties &defaultProps
) {
	// Path depth settings
	maxPathDepth.depth = Max(0, cfg.Get(defaultProps.Get("path.pathdepth.total")).Get<int>());
	maxPathDepth.diffuseDepth = Max(0, cfg.Get(defaultProps.Get("path.pathdepth.diffuse")).Get<int>());
	maxPathDepth.glossyDepth = Max(0, cfg.Get(defaultProps.Get("path.pathdepth.glossy")).Get<int>());
	maxPathDepth.specularDepth = Max(0, cfg.Get(defaultProps.Get("path.pathdepth.specular")).Get<int>());

	// For compatibility with the past
	if (cfg.IsDefined("path.maxdepth") &&
			!cfg.IsDefined("path.pathdepth.total") &&
			!cfg.IsDefined("path.pathdepth.diffuse") &&
			!cfg.IsDefined("path.pathdepth.glossy") &&
			!cfg.IsDefined("path.pathdepth.specular")) {
		const u_int maxDepth = Max(0, cfg.Get("path.maxdepth").Get<int>());
		maxPathDepth.depth = maxDepth;
		maxPathDepth.diffuseDepth = maxDepth;
		maxPathDepth.glossyDepth = maxDepth;
		maxPathDepth.specularDepth = maxDepth;
	}

	// ML HERO global spectral mode
	mlHeroGlassFresnelImportanceRequested = cfg.Get(defaultProps.Get("path.mlhero.glass.fresnelimportance")).Get<bool>();
	mlHeroRoughGlassFresnelImportanceConfig = cfg.Get(defaultProps.Get("path.mlhero.roughglass.fresnelimportance")).Get<bool>();
	mlHeroEnabled = cfg.Get(defaultProps.Get("path.mlhero.enable")).Get<bool>();
	mlHeroSamplingMode = Clamp(cfg.Get(defaultProps.Get("path.mlhero.samplingmode")).Get<int>(), 1, 3);
	mlHeroWavelengthCount = Clamp(cfg.Get(defaultProps.Get("path.mlhero.wavelengthcount")).Get<int>(), 1, 8);
	mlHeroQuarterCycling = cfg.Get(defaultProps.Get("path.mlhero.quartercycling")).Get<bool>();
    mlHeroRRGlassEtaExperiment=cfg.Get(defaultProps.Get("path.mlhero.rr.glassetaexperiment")).Get<bool>();
    mlHeroRRMaterialExperiment=cfg.Get(defaultProps.Get("path.mlhero.rr.materialexperiment")).Get<bool>();
    mlHeroHybridMISRawExperiment15px=cfg.Get(defaultProps.Get("path.mlhero.hybridmis.rawexperiment")).Get<bool>();
	const auto engineType = cfg.Get(Property("renderengine.type")("PATHCPU")).Get<string>();
	mlHeroRRCPUPath15fz = engineType == "PATHCPU";
	const auto samplerType = cfg.Get(Property("sampler.type")("SOBOL")).Get<string>();
	cpuPathGuidingConfigured = cfg.Get(defaultProps.Get("path.guiding.enable")).Get<bool>();
	cpuPathGuidingRequested = cpuPathGuidingConfigured && mlHeroRRCPUPath15fz && samplerType != "METROPOLIS";
	cpuPathGuidingGlossy2 = mlHeroRRCPUPath15fz &&
		cfg.Get(defaultProps.Get("path.guiding.glossy2.enable")).Get<bool>();
	const float glossyProbability = cfg.Get(defaultProps.Get("path.guiding.glossy2.probability")).Get<float>();
	if (!std::isfinite(glossyProbability))
		throw std::runtime_error("Glossy2 guide probability must be finite");
	cpuPathGuidingGlossy2Probability = std::clamp(glossyProbability, 0.f, 1.f);
	cpuPathGuidingMethod = cfg.Get(defaultProps.Get("path.guiding.method")).Get<string>();
    if (cpuPathGuidingMethod != "HERO_FIXED" && cpuPathGuidingMethod != "HERO_SPATIAL" &&
            cpuPathGuidingMethod != "OPENPGL")
        throw std::runtime_error("Unknown CPU path guiding method: " + cpuPathGuidingMethod);
	cpuPathGuidingFloorAudit.reset();
	const auto floorName = cfg.Get(defaultProps.Get("path.guiding.diagnostic.floor")).Get<string>();
	if (mlHeroRRCPUPath15fz && !floorName.empty()) {
		const auto lightName = cfg.Get(defaultProps.Get("path.guiding.diagnostic.emitter")).Get<string>();
		const auto bounds = cfg.Get(defaultProps.Get("path.guiding.diagnostic.bounds"));
		const auto panes = cfg.Get(defaultProps.Get("path.guiding.diagnostic.panes")).Get<unsigned>();
		const bool floorOnly = cfg.Get(defaultProps.Get("path.guiding.diagnostic.flooronly")).Get<bool>();
		const auto capturePath = cfg.Get(defaultProps.Get("path.guiding.diagnostic.smscapture")).Get<string>();
		const auto frozenPath = cfg.Get(defaultProps.Get("path.guiding.diagnostic.smsfrozen")).Get<string>();
		const auto contributionsPath = cfg.Get(defaultProps.Get("path.guiding.diagnostic.contributions")).Get<string>();
		const auto tracePixel = cfg.Get(defaultProps.Get("path.guiding.diagnostic.tracepixel"));
		const auto replayThreshold = cfg.Get(defaultProps.Get("path.guiding.diagnostic.replaythreshold")).Get<float>();
		const auto replayText = cfg.Get(defaultProps.Get("path.guiding.diagnostic.replaysample")).Get<string>();
		const auto peaks = cfg.Get(defaultProps.Get("path.guiding.diagnostic.peaksroi"));
		if ((replayThreshold >= 0.f || !replayText.empty()) &&
				(samplerType != "RANDOM" || frozenPath.empty() || contributionsPath.empty() ||
					!floorOnly || !cpuPathGuidingRequested))
			throw std::runtime_error("Stack replay requires RANDOM CPU PATH, a frozen guide and a contribution log");
		if ((!capturePath.empty() && (!frozenPath.empty() || cpuPathGuidingRequested)) ||
				(!frozenPath.empty() && (!floorOnly || !cpuPathGuidingRequested)) ||
				((!capturePath.empty() || !frozenPath.empty()) &&
					(!mlHeroEnabled || cfg.Get(defaultProps.Get("path.mlhero.sms.mis.enable")).Get<bool>() ||
					cfg.Get(defaultProps.Get("path.mlhero.sms.film.enable")).Get<bool>() ||
					MNEEEyeRequested(cfg, defaultProps))))
			throw std::runtime_error("SMS floor pretraining requires separate capture and render sessions with SMS film and MNEE disabled");
		const float minX = bounds.Get<float>(0), maxX = bounds.Get<float>(1);
		const float minY = bounds.Get<float>(2), maxY = bounds.Get<float>(3);
		if (lightName.empty() || !(minX < maxX && minY < maxY) || !panes ||
				panes > cpupathguiding::maxDiagnosticPanes)
			throw std::runtime_error("Invalid CPU path guiding floor diagnostic configuration");
		cpuPathGuidingFloorAudit.reset(new cpupathguiding::FloorAudit{
			floorName, lightName, minX, maxX, minY, maxY, panes, floorOnly, capturePath, frozenPath, contributionsPath, tracePixel.Get<int>(0), tracePixel.Get<int>(1),
			replayThreshold, replayText, {peaks.Get<unsigned>(0), peaks.Get<unsigned>(1),
				peaks.Get<unsigned>(2), peaks.Get<unsigned>(3)}});
	}
	// 15sw BEGIN support the CPU realtime eye integrator
	const bool cpuCaustics = mlHeroRRCPUPath15fz || engineType == "RTPATHCPU";
	// 15sw END support the CPU realtime eye integrator
    mlHeroRRGlassLightTracingEnable=cfg.Get(defaultProps.Get("path.mlhero.rr.glass.lighttracing.enable")).Get<bool>();
    mlHeroRRGlassLightTracingDepth=(u_int)Max(1,
        cfg.Get(defaultProps.Get("path.mlhero.rr.glass.lighttracing.depth")).Get<int>());
    mlHeroRRGlassLightTracingCap=Clamp(
        cfg.Get(defaultProps.Get("path.mlhero.rr.glass.lighttracing.cap")).Get<double>(),
        .000001,1.0);


// 15fg BEGIN
    mlHeroGenericReflectanceCompensation=cfg.Get(defaultProps.Get("path.mlhero.genericreflectancecompensation")).Get<bool>();
    const bool diagnosticsEnabled = cfg.Get(defaultProps.Get("path.mlhero.diagnostics")).Get<bool>();
    mlHeroDiagnostics15fg=diagnosticsEnabled &&
        cfg.Get(defaultProps.Get("path.mlhero.currentdiagnostics")).Get<bool>();
    mlHeroPathHeavyDiagnostics15gf.store(diagnosticsEnabled &&
        cfg.Get(defaultProps.Get("path.mlhero.heavydiagnostics")).Get<bool>(), std::memory_order_relaxed);
	mlHeroMNEEAvailable15rb = mlHeroEnabled && cpuCaustics;
	mlHeroMNEEDiagnostic15rb = diagnosticsEnabled && mlHeroRRCPUPath15fz &&
		mlHeroMNEEAvailable15rb && cfg.Get(defaultProps.Get("path.mlhero.mnee.diagnostic15rb.enable")).Get<bool>();
	mlHeroMNEEHybridAudit15rb = cfg.Get(
		defaultProps.Get("path.mlhero.mnee.hybridaudit.enable")).Get<bool>();
	mlHeroMNEEEye15rb = MNEEEyeRequested(cfg, defaultProps);
	if (mlHeroRRCPUPath15fz && mlHeroEnabled)
		SLG_LOG("CPU_PATH_MNEE_OPTIONS eye=" << mlHeroMNEEEye15rb <<
			" available=" << mlHeroMNEEAvailable15rb << " diagnostics=" << mlHeroMNEEDiagnostic15rb);
	smsGlossyGlassEye = cpuCaustics && cfg.Get(defaultProps.Get("path.mlhero.sms.glossyglasseye.enable")).Get<bool>();
	smsSphereFaceFallback = cpuCaustics && cfg.Get(defaultProps.Get("path.mlhero.sms.spherefacefallback.enable")).Get<bool>();
	mlHeroSMSStartAttempts15tj = Max(1, cfg.Get(defaultProps.Get("path.mlhero.sms.startattempts")).Get<int>());
	mlHeroMNEEMaxChain15sf = Max(1, cfg.Get(defaultProps.Get("path.mlhero.mnee.maxchainlength")).Get<int>());
	// 15ri BEGIN exact-length SMS probe configuration
	const int smsChainLength = cfg.Get(defaultProps.Get(
		"path.mlhero.sms.diagnostic.chainlength")).Get<int>();
	mlHeroSMSChainLength15ri = smsChainLength == -1 ? sms15ri::ReadChainLength() :
		static_cast<unsigned>(Max(0, smsChainLength));
	// 15ri END exact-length SMS probe configuration
	const char *meshFilmOverride = std::getenv("MLHERO_MESH_MIS_EXPERIMENT");
	mlHeroMNEEMeshFilm15rb = mlHeroRRCPUPath15fz && mlHeroMNEEAvailable15rb && mlHeroMNEEEye15rb && mlHeroMNEEMaxChain15sf >= 2u &&
		((meshFilmOverride && std::string_view(meshFilmOverride) == "1") ||
			cfg.Get(defaultProps.Get("path.mlhero.mnee.meshmis.enable")).Get<bool>());
// 15fg END
	MLHeroPathResetDiagnostics15ev(mlHeroEnabled, mlHeroSamplingMode, mlHeroWavelengthCount, mlHeroQuarterCycling,
        mlHeroGenericReflectanceCompensation,mlHeroDiagnostics15fg,
        cfg.Get(defaultProps.Get("path.hybridbackforward.enable")).Get<bool>());

	// Russian Roulette settings
	rrDepth = (u_int)Max(1, cfg.Get(defaultProps.Get("path.russianroulette.depth")).Get<int>());
	rrImportanceCap = Clamp(cfg.Get(defaultProps.Get("path.russianroulette.cap")).Get<double>(), 0.0, 1.0);
	// 15tf BEGIN select the SMS estimators independently of film isolation
	const bool reflectionSMSDepth = rrDepth > 1u &&
		maxPathDepth.depth > 2u && maxPathDepth.diffuseDepth > 1u &&
		(maxPathDepth.glossyDepth > 1u || maxPathDepth.specularDepth > 1u);
	mlHeroSMSFilm15rn = mlHeroEnabled && mlHeroRRCPUPath15fz &&
		cfg.Get(defaultProps.Get("path.mlhero.sms.film.enable")).Get<bool>();
	const bool smsRequested = mlHeroSMSFilm15rn || cfg.Get(defaultProps.Get("path.mlhero.sms.mis.enable")).Get<bool>();
	// 15tf END select the SMS estimators independently of film isolation
	// 15rq BEGIN supported combined rendering configuration
	mlHeroSMSCombined15rq = smsRequested && cpuCaustics && mlHeroEnabled && rrDepth > 1u &&
		maxPathDepth.diffuseDepth > 1u && sms15ri::InDepthBudget(2u, maxPathDepth.depth, maxPathDepth.specularDepth);
	smsLongRetryWarmup = mlHeroSMSCombined15rq &&
		cfg.Get(defaultProps.Get("path.mlhero.sms.longretrywarmup.enable")).Get<bool>();
	// 15te BEGIN opt-in first-stage guiding for the CPU PATH sphere proposal
	const char *guidingOverride = std::getenv("MLHERO_SMS_GUIDING");
	const auto &guidingDefault = defaultProps.Get("path.mlhero.sms.guiding.enable");
	const bool guidingRequested = cfg.IsDefined(guidingDefault.GetName()) ?
		cfg.Get(guidingDefault).Get<bool>() : guidingOverride && std::string_view(guidingOverride) == "1";
	mlHeroSMSGuiding15te = mlHeroSMSCombined15rq && mlHeroRRCPUPath15fz && guidingRequested;
	const char *parallelTT = std::getenv("MLHERO_SMS_PARALLEL_TT");
	mlHeroSMSParallelTT15to = mlHeroSMSCombined15rq && mlHeroRRCPUPath15fz &&
		parallelTT && std::string_view(parallelTT) == "1";
	// 15te END opt-in first-stage guiding for the CPU PATH sphere proposal
	// A single glossy reflector uses the total, diffuse and glossy depth budget.
	mlHeroSMSReflection15td = smsRequested && cpuCaustics && mlHeroEnabled && reflectionSMSDepth;
	// 15rq END supported combined rendering configuration

	// Clamping settings
	// clamping.radiance.maxvalue is the old radiance clamping, now converted in variance clamping
	sqrtVarianceClampMaxValue = cfg.Get(Property("path.clamping.radiance.maxvalue")(0.0)).Get<double>();
	if (cfg.IsDefined("path.clamping.variance.maxvalue"))
		sqrtVarianceClampMaxValue = cfg.Get(defaultProps.Get("path.clamping.variance.maxvalue")).Get<double>();
	sqrtVarianceClampMaxValue = Max(0.f, sqrtVarianceClampMaxValue);

	forceBlackBackground = cfg.Get(defaultProps.Get("path.forceblackbackground.enable")).Get<bool>();
	
	hybridBackForwardEnable = cfg.Get(defaultProps.Get("path.hybridbackforward.enable")).Get<bool>();
	// hybridBackForwardGlossinessThreshold is used by LIGHTCPU when PSR is enabled
	// so I have always to set the value
	hybridBackForwardGlossinessThreshold = .05f;
	if (hybridBackForwardEnable) {
		hybridBackForwardPartition = Clamp(cfg.Get(defaultProps.Get("path.hybridbackforward.partition")).Get<double>(), 0.0, 1.0);
		hybridBackForwardGlossinessThreshold = Clamp(cfg.Get(defaultProps.Get("path.hybridbackforward.glossinessthreshold")).Get<double>(), 0.0, 1.0);
	}

	// Albedo AOV settings
	albedoSpecularSetting = String2AlbedoSpecularSetting(cfg.Get(defaultProps.Get("path.albedospecular.type")).Get<string>());
	albedoSpecularGlossinessThreshold = Max(cfg.Get(defaultProps.Get("path.albedospecular.glossinessthreshold")).Get<double>(), 0.0);

	// Update eye sample size
	eyeSampleBootSize = 5;
	eyeSampleStepSize = 9;
	eyeSampleSize = 
		eyeSampleBootSize + // To generate eye ray
		(maxPathDepth.depth + 1) * eyeSampleStepSize; // For each path vertex
	
	// Update light sample size
	lightSampleBootSize = 9;
	lightSampleStepSize = 7;
	lightSampleSize = 
		lightSampleBootSize + // To generate eye ray
		maxPathDepth.depth * lightSampleStepSize; // For each path vertex
}

//------------------------------------------------------------------------------
// Static methods used by RenderEngineRegistry
//------------------------------------------------------------------------------

PropertiesUPtr PathTracer::ToProperties(const Properties &cfg) {
	auto props_ptr = std::make_unique<Properties>();
	auto& props = *props_ptr;

	if (cfg.IsDefined("path.maxdepth") &&
			!cfg.IsDefined("path.pathdepth.total") &&
			!cfg.IsDefined("path.pathdepth.diffuse") &&
			!cfg.IsDefined("path.pathdepth.glossy") &&
			!cfg.IsDefined("path.pathdepth.specular")) {
		const u_int maxDepth = Max(0, cfg.Get("path.maxdepth").Get<int>());
		props << 
				Property("path.pathdepth.total")(maxDepth) <<
				Property("path.pathdepth.diffuse")(maxDepth) <<
				Property("path.pathdepth.glossy")(maxDepth) <<
				Property("path.pathdepth.specular")(maxDepth);
	} else {
		props <<
				cfg.Get(GetDefaultProps()->Get("path.pathdepth.total")) <<
				cfg.Get(GetDefaultProps()->Get("path.pathdepth.diffuse")) <<
				cfg.Get(GetDefaultProps()->Get("path.pathdepth.glossy")) <<
				cfg.Get(GetDefaultProps()->Get("path.pathdepth.specular"));
	}

	props <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.glass.fresnelimportance")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.roughglass.fresnelimportance")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.samplingmode")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.wavelengthcount")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.quartercycling")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.rr.glassetaexperiment")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.rr.materialexperiment")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.hybridmis.rawexperiment")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.rr.glass.lighttracing.enable")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.rr.glass.lighttracing.depth")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.rr.glass.lighttracing.cap")) <<
// 15fg BEGIN
            cfg.Get(GetDefaultProps()->Get("path.mlhero.genericreflectancecompensation")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.diagnostics")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.currentdiagnostics")) <<
            cfg.Get(GetDefaultProps()->Get("path.mlhero.heavydiagnostics")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.mnee.diagnostic15rb.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.mnee.hybridaudit.enable")) <<
			Property("path.mlhero.mnee.eye.enable")(MNEEEyeRequested(cfg, *GetDefaultProps())) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.mnee.meshmis.enable")) <<
			// 15ri BEGIN serializable SMS probe setting
			cfg.Get(GetDefaultProps()->Get("path.mlhero.sms.diagnostic.chainlength")) <<
			// 15ri END serializable SMS probe setting
			cfg.Get(GetDefaultProps()->Get("path.mlhero.sms.film.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.sms.mis.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.glossy2.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.glossy2.probability")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.method")) <<
			GetDefaultProps()->Get("path.guiding.openpgl.available") <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.flooronly")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.smsfrozen")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.contributions")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.tracepixel")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.peaksroi")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.replaysample")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.replaythreshold")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.smscapture")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.panes")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.bounds")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.emitter")) <<
			cfg.Get(GetDefaultProps()->Get("path.guiding.diagnostic.floor")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.sms.guiding.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.sms.glossyglasseye.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.sms.spherefacefallback.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.sms.longretrywarmup.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.sms.startattempts")) <<
			cfg.Get(GetDefaultProps()->Get("path.mlhero.mnee.maxchainlength")) <<
// 15fg END

			cfg.Get(GetDefaultProps()->Get("path.hybridbackforward.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.hybridbackforward.partition")) <<
			cfg.Get(GetDefaultProps()->Get("path.hybridbackforward.glossinessthreshold")) <<
			cfg.Get(GetDefaultProps()->Get("path.russianroulette.depth")) <<
			cfg.Get(GetDefaultProps()->Get("path.russianroulette.cap")) <<
			cfg.Get(GetDefaultProps()->Get("path.clamping.variance.maxvalue")) <<
			cfg.Get(GetDefaultProps()->Get("path.forceblackbackground.enable")) <<
			cfg.Get(GetDefaultProps()->Get("path.albedospecular.type")) <<
			cfg.Get(GetDefaultProps()->Get("path.albedospecular.glossinessthreshold")) <<
			*Sampler::ToProperties(cfg);

	return props_ptr;
}

PropertiesUPtr PathTracer::GetDefaultProps() {
	auto props = std::make_unique<Properties>();
	*props <<
			Property("path.mlhero.enable")(false) <<
		Property("path.mlhero.glass.fresnelimportance")(false) <<
		Property("path.mlhero.roughglass.fresnelimportance")(false) <<
			Property("path.mlhero.samplingmode")(1) <<
			Property("path.mlhero.wavelengthcount")(1) <<
			Property("path.mlhero.quartercycling")(true) <<
            Property("path.mlhero.rr.glassetaexperiment")(false) <<
            Property("path.mlhero.rr.materialexperiment")(false) <<
            Property("path.mlhero.hybridmis.rawexperiment")(false) <<
            Property("path.mlhero.rr.glass.lighttracing.enable")(false) <<
            Property("path.mlhero.rr.glass.lighttracing.depth")(8) <<
            Property("path.mlhero.rr.glass.lighttracing.cap")(.5f) <<
// 15fg BEGIN
            Property("path.mlhero.genericreflectancecompensation")(true) <<
            Property("path.mlhero.diagnostics")(false) <<
            Property("path.mlhero.currentdiagnostics")(true) <<
            Property("path.mlhero.heavydiagnostics")(false) <<
			Property("path.mlhero.mnee.diagnostic15rb.enable")(true) <<
			Property("path.mlhero.mnee.hybridaudit.enable")(false) <<
			Property("path.mlhero.mnee.eye.enable")(true) <<
			Property("path.mlhero.mnee.meshmis.enable")(false) <<
			// 15ri BEGIN default SMS probe setting
			Property("path.mlhero.sms.diagnostic.chainlength")(-1) <<
			// 15ri END default SMS probe setting
			Property("path.mlhero.sms.film.enable")(false) <<
			Property("path.mlhero.sms.mis.enable")(false) <<
			Property("path.guiding.enable")(false) <<
			Property("path.guiding.glossy2.enable")(false) <<
			Property("path.guiding.glossy2.probability")(cpupathguiding::defaultGuideFraction) <<
			Property("path.guiding.method")("HERO_FIXED") <<
#ifdef HERO_TEST_OPENPGL
            Property("path.guiding.openpgl.available")(true) <<
#else
            Property("path.guiding.openpgl.available")(false) <<
#endif
			Property("path.guiding.diagnostic.flooronly")(false) <<
			Property("path.guiding.diagnostic.smsfrozen")("") <<
			Property("path.guiding.diagnostic.contributions")("") <<
			Property("path.guiding.diagnostic.tracepixel")(-1)(-1) <<
			Property("path.guiding.diagnostic.peaksroi")(0u)(0u)(0u)(0u) <<
			Property("path.guiding.diagnostic.replaysample")("") <<
			Property("path.guiding.diagnostic.replaythreshold")(-1.f) <<
			Property("path.guiding.diagnostic.smscapture")("") <<
			Property("path.guiding.diagnostic.panes")(24u) <<
			Property("path.guiding.diagnostic.bounds")(0.f)(0.f)(0.f)(0.f) <<
			Property("path.guiding.diagnostic.emitter")("") <<
			Property("path.guiding.diagnostic.floor")("") <<
			Property("path.mlhero.sms.guiding.enable")(false) <<
			Property("path.mlhero.sms.glossyglasseye.enable")(false) <<
			Property("path.mlhero.sms.spherefacefallback.enable")(false) <<
			Property("path.mlhero.sms.longretrywarmup.enable")(false) <<
			Property("path.mlhero.sms.startattempts")(1) <<
			Property("path.mlhero.mnee.maxchainlength")(6) <<
// 15fg END

			Property("path.hybridbackforward.enable")(false) <<
			Property("path.hybridbackforward.partition")(0.8) <<
			Property("path.hybridbackforward.glossinessthreshold")(.05f) <<
			Property("path.pathdepth.total")(6) <<
			Property("path.pathdepth.diffuse")(4) <<
			Property("path.pathdepth.glossy")(4) <<
			Property("path.pathdepth.specular")(6) <<
			Property("path.russianroulette.depth")(3) <<
			Property("path.russianroulette.cap")(.5f) <<
			Property("path.clamping.variance.maxvalue")(0.f) <<
			Property("path.forceblackbackground.enable")(false) <<
			Property("path.albedospecular.type")("REFLECT_TRANSMIT") <<
			Property("path.albedospecular.glossinessthreshold")(.05f);

	return props;
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
