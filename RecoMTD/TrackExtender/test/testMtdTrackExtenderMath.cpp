// Unit test: compare the simple helix math (MtdTrackExtenderMath.h) with the legacy
// AnalyticalPropagator, which is the geometric part of PropagatorWithMaterialForMTD used by the
// legacy hit matching (no material effects exist on MTD surfaces).
//
// For random track states near the tracker outer surface and random MTD-like planes
// (BTL-like tilted planes at R ~ 116 cm, ETL-like planes at |z| ~ 300 cm) it compares:
//   path length, local x/y of the crossing, and the 2x2 local position error.
// Exit code 0 if all agree within tolerances.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>

#include "DataFormats/GeometrySurface/interface/Plane.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "TrackingTools/AnalyticalJacobians/interface/JacobianCurvilinearToLocal.h"
#include "TrackingTools/GeomPropagators/interface/AnalyticalPropagator.h"
#include "TrackingTools/TrajectoryParametrization/interface/CurvilinearTrajectoryError.h"
#include "TrackingTools/TrajectoryParametrization/interface/GlobalTrajectoryParameters.h"
#include "TrackingTools/TrajectoryState/interface/FreeTrajectoryState.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"

#include "RecoMTD/TrackExtender/plugins/alpaka/MtdTrackExtenderMath.h"

namespace {
  class UniformField : public MagneticField {
  public:
    explicit UniformField(float bz) : bz_(bz) { setNominalValue(); }
    GlobalVector inTesla(const GlobalPoint&) const override { return GlobalVector(0, 0, bz_); }
    bool isDefined(const GlobalPoint&) const override { return true; }
    int nominalValue() const { return kNominalValue; }

  private:
    static constexpr int kNominalValue = 38;  // 3.8 T
    float bz_;
  };

  constexpr float kBz = 3.8112f;                   // T
  constexpr int kNumTrials = 20000;                // random states and planes, half BTL-like, half ETL-like
  constexpr double kMaxPathDifference = 1e-3;      // cm
  constexpr double kMaxPositionDifference = 1e-3;  // cm
  constexpr double kMaxRelativeErrorDifference = 1e-3;
  constexpr int kMaxPrintedMismatches = 10;
  constexpr int kMaxFractionOnlyOneFound = 1000;  // at most one crossing in 1000 found by only one of the two
}  // namespace

int main() {
  using namespace mtdtrackextender;
  UniformField field(kBz);
  AnalyticalPropagator propagator(&field, anyDirection, kMaxTurnAngle);

  std::mt19937 generator(12345);
  std::uniform_real_distribution<double> uniform(0., 1.);
  auto uniformIn = [&](double low, double high) { return low + (high - low) * uniform(generator); };

  int numTried = 0, numBoth = 0, numOnlyOne = 0, numBad = 0;
  double maxDPath = 0, maxDPos = 0, maxRelErr = 0;
  for (int itrial = 0; itrial < kNumTrials; ++itrial) {
    bool const barrel = itrial % 2 == 0;
    // ---- random state at the tracker outer surface
    double const pt = std::exp(uniformIn(std::log(0.6), std::log(20.)));
    double const charge = uniform(generator) < 0.5 ? -1. : 1.;
    double phi = uniformIn(-M_PI, M_PI);
    double eta, x, y, z;
    if (barrel) {
      eta = uniformIn(-1.4, 1.4);
      double const radius = uniformIn(100., 110.);
      x = radius * std::cos(phi + uniformIn(-0.2, 0.2));
      y = radius * std::sin(phi + uniformIn(-0.2, 0.2));
      z = radius * std::sinh(eta);
    } else {
      eta = (uniform(generator) < 0.5 ? -1 : 1) * uniformIn(1.7, 2.9);
      double const zStart = (eta > 0 ? 1 : -1) * uniformIn(270., 285.);
      double const radius = std::abs(zStart / std::sinh(eta));
      x = radius * std::cos(phi);
      y = radius * std::sin(phi);
      z = zStart;
    }
    double const pz = pt * std::sinh(eta);
    GlobalPoint const globalPosition(x, y, z);
    GlobalVector const globalMomentum(pt * std::cos(phi), pt * std::sin(phi), pz);
    GlobalTrajectoryParameters const parameters(globalPosition, globalMomentum, static_cast<int>(charge), &field);
    // random positive-definite curvilinear covariance (typical outer-state errors)
    AlgebraicSymMatrix55 covariance;
    std::array<double, kNumTrackParameters> const sigmas = {0.02 / globalMomentum.mag(), 2e-3, 2e-3, 0.05, 0.08};
    for (int i = 0; i < kNumTrackParameters; ++i)
      covariance(i, i) = sigmas[i] * sigmas[i];
    covariance(1, 4) = 0.3 * sigmas[1] * sigmas[4];
    covariance(2, 3) = -0.4 * sigmas[2] * sigmas[3];
    covariance(0, 2) = 0.2 * sigmas[0] * sigmas[2];
    FreeTrajectoryState const freeState(parameters, CurvilinearTrajectoryError(covariance));

    // ---- random plane
    GlobalPoint planePosition;
    GlobalVector planeAxisX, planeAxisY;
    if (barrel) {
      double const radius = uniformIn(114.5, 117.);
      double const planePhi = std::atan2(y, x) + uniformIn(-0.05, 0.05);
      double const tilt = uniformIn(-0.3, 0.3);  // rotation of the module around z
      GlobalVector const radial(std::cos(planePhi + tilt), std::sin(planePhi + tilt), 0.);
      planePosition = GlobalPoint(
          radius * std::cos(planePhi), radius * std::sin(planePhi), z * radius / std::hypot(x, y) + uniformIn(-5, 5));
      planeAxisX = GlobalVector(-radial.y(), radial.x(), 0.);
      planeAxisY = GlobalVector(0, 0, 1);
    } else {
      double const planeZ = (z > 0 ? 1 : -1) * uniformIn(298., 304.);
      planePosition = GlobalPoint(x * planeZ / z + uniformIn(-3, 3), y * planeZ / z + uniformIn(-3, 3), planeZ);
      double const angle = uniformIn(-M_PI, M_PI);
      planeAxisX = GlobalVector(std::cos(angle), std::sin(angle), 0.);
      planeAxisY = GlobalVector(-std::sin(angle), std::cos(angle), 0.);
    }
    Surface::RotationType const rotation(planeAxisX.basicVector(), planeAxisY.basicVector());
    auto plane = Plane::build(planePosition, rotation);

    // ---- legacy
    ++numTried;
    Propagator const& basePropagator = propagator;
    auto const legacy = basePropagator.propagateWithPath(freeState, *plane);
    bool const okLegacy = legacy.first.isValid();

    // ---- new
    float const momentum = globalMomentum.mag();  // GlobalVector components and magnitude are floats
    State const state{{x, y, z},
                      {globalMomentum.x() / momentum, globalMomentum.y() / momentum, globalMomentum.z() / momentum},
                      momentum,
                      charge,
                      kBz};
    std::array<float, kNumTrackParameters*(kNumTrackParameters + 1) / 2> cov15;
    int element = 0;
    for (int i = 0; i < kNumTrackParameters; ++i)
      for (int j = 0; j <= i; ++j)
        cov15[element++] = covariance(i, j);
    Vector3 const position{planePosition.x(), planePosition.y(), planePosition.z()};
    Vector3 const axisX{rotation.xx(), rotation.xy(), rotation.xz()},
        axisY{rotation.yx(), rotation.yy(), rotation.yz()}, normal{rotation.zx(), rotation.zy(), rotation.zz()};
    double localX, localY, cxx, cxy, cyy, path;
    bool const okNew =
        localPositionAndError(state, cov15.data(), position, normal, axisX, axisY, localX, localY, cxx, cxy, cyy, path);

    if (okLegacy != okNew) {
      ++numOnlyOne;
      continue;
    }
    if (!okLegacy)
      continue;
    ++numBoth;
    auto const& legacyState = legacy.first;
    double const dPath = std::abs(path - legacy.second);
    double const dPos = std::hypot(localX - legacyState.localPosition().x(), localY - legacyState.localPosition().y());
    auto const legacyError = legacyState.localError().positionError();
    double const relativeError =
        std::max({std::abs(cxx - legacyError.xx()) / legacyError.xx(),
                  std::abs(cyy - legacyError.yy()) / legacyError.yy(),
                  std::abs(cxy - legacyError.xy()) / std::sqrt(legacyError.xx() * legacyError.yy())});
    maxDPath = std::max(maxDPath, dPath);
    maxDPos = std::max(maxDPos, dPos);
    maxRelErr = std::max(maxRelErr, relativeError);
    if (dPath > kMaxPathDifference || dPos > kMaxPositionDifference || relativeError > kMaxRelativeErrorDifference) {
      if (numBad < kMaxPrintedMismatches)
        std::printf(
            "MISMATCH %s pt=%.2f q=%+.0f path %.5f vs %.5f  pos (%.5f,%.5f) vs (%.5f,%.5f)  "
            "err xx %.4g vs %.4g yy %.4g vs %.4g xy %.4g vs %.4g\n",
            barrel ? "BTL" : "ETL",
            pt,
            charge,
            path,
            legacy.second,
            localX,
            localY,
            legacyState.localPosition().x(),
            legacyState.localPosition().y(),
            cxx,
            legacyError.xx(),
            cyy,
            legacyError.yy(),
            cxy,
            legacyError.xy());
      ++numBad;
    }
  }
  std::printf("tried %d, both found %d, only one found %d, mismatches %d\n", numTried, numBoth, numOnlyOne, numBad);
  std::printf(
      "max |d path| %.2e cm, max |d pos| %.2e cm, max rel. error difference %.2e\n", maxDPath, maxDPos, maxRelErr);
  bool const pass = numBad == 0 && numOnlyOne <= numTried / kMaxFractionOnlyOneFound;
  std::printf("%s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
