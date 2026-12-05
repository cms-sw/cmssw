#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderMath_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderMath_h

// Physics math for the MTD track extension, shared by the host and the device code.
// Plain functions, no CMSSW or Alpaka types except the ALPAKA_FN_HOST_ACC qualifier. The functions are inline
// although some contain loops: they are called in the kernels, so they must be visible in the device code.
//
// Units: cm, GeV, Tesla, ns.
//
// What is here:
//   * Helix: a charged track in a uniform field Bz (the field at the starting point, like the
//     legacy AnalyticalPropagator). Position and direction after a path length.
//   * Crossing of the helix with a plane (any orientation; covers tilted modules) or with a cylinder.
//   * The 2x2 error of the track position on a plane: each of the 5 track parameters is moved a
//     little, the track is propagated again, and the differences give the Jacobian (numerical Jacobian).
//   * The tracker path length estimate without a Trajectory (the legacy module uses the refitted Trajectory).
//   * Time of flight for pi/K/p and the legacy time chi2 rule (including the "heavy" choice).

#include <array>
#include <cmath>

#include <alpaka/core/Common.hpp>

namespace mtdtrackextender {

  constexpr double kBFieldToCurvature = 0.00299792458;  // GeV / (T cm)
  constexpr float kSpeedOfLight = 29.9792458f;          // cm/ns
  constexpr float kInverseSpeedOfLight = 1.f / kSpeedOfLight;
  constexpr float kMassPion = 0.13957018f;  // GeV
  constexpr float kMassKaon = 0.493677f;
  constexpr float kMassProton = 0.9382720813f;

  // numerical settings of the propagation
  constexpr double kSmallTurnAngle = 1e-4;            // below this turn angle the helix uses its series expansion
  constexpr double kMinDirectionProjection = 1e-9;    // a track this parallel to a surface does not cross it
  constexpr double kMinTransverseDirection2 = 1e-12;  // a track this parallel to the z axis does not cross a cylinder
  constexpr int kMaxNewtonIterations = 20;
  constexpr double kNewtonTolerance = 1e-6;       // cm
  constexpr double kMaxTurnAngle = 1.6;           // rad, larger turns before a crossing are rejected
  constexpr double kJacobianStepFraction = 1e-3;  // step of a track parameter, as a fraction of its error
  constexpr double kJacobianMinStep = 1e-9;       // step of a track parameter with no error
  constexpr double kNoChi2 = 1e30;                // chi2 of a hit when the error matrix is not positive

  // legacy time compatibility (TrackExtenderWithMTD computeTrackTofPidInfo, MTDHitMatchingInfo)
  constexpr double kHeavyProbabilityCut = 0.75;  // the kaon or proton hypothesis is used above this probability
  constexpr float kTimeChi2Threshold = 10.f;     // weight of the time chi2 in the hit ordering: low below this value
  constexpr float kTimeChi2WeightLow = 3.f;
  constexpr float kTimeChi2WeightHigh = 8.f;

  // tracker path: tracks with an average |cos(theta)| above this value are treated as forward tracks
  constexpr double kForwardCosTheta = 0.5;

  // number of curvilinear track parameters
  constexpr int kNumTrackParameters = 5;
  using TrackParameters = std::array<double, kNumTrackParameters>;

  // ---------------------------------------------------------------- small vector helpers
  struct Vector3 {
    double x, y, z;
  };
  ALPAKA_FN_HOST_ACC inline Vector3 add(Vector3 first, Vector3 second) {
    return {first.x + second.x, first.y + second.y, first.z + second.z};
  }
  ALPAKA_FN_HOST_ACC inline Vector3 sub(Vector3 first, Vector3 second) {
    return {first.x - second.x, first.y - second.y, first.z - second.z};
  }
  ALPAKA_FN_HOST_ACC inline Vector3 mul(Vector3 vector, double scale) {
    return {vector.x * scale, vector.y * scale, vector.z * scale};
  }
  ALPAKA_FN_HOST_ACC inline double dot(Vector3 first, Vector3 second) {
    return first.x * second.x + first.y * second.y + first.z * second.z;
  }

  // ---------------------------------------------------------------- the track state
  // Position, unit direction, |p|, charge and the field Bz used for the helix.
  struct State {
    Vector3 position;
    Vector3 direction;  // unit vector along the momentum
    double momentum;
    double charge;
    double bz;
  };

  // Turning rate of the transverse direction per unit path length (rad/cm).
  ALPAKA_FN_HOST_ACC inline double turningRate(State const& state) {
    return -state.charge * kBFieldToCurvature * state.bz / state.momentum;
  }

  // Position and direction after a path length along the helix (the path length may be negative).
  ALPAKA_FN_HOST_ACC inline void moveAlong(State const& state,
                                           double pathLength,
                                           Vector3& position,
                                           Vector3& direction) {
    double const rate = turningRate(state);
    double const angle = rate * pathLength;
    double const tx = state.direction.x, ty = state.direction.y, tz = state.direction.z;
    // sin(angle)/rate and (1-cos(angle))/rate, with the series expansion for small angles to avoid 0/0
    double sinOverRate, oneMinusCosOverRate;
    if (std::abs(angle) < kSmallTurnAngle) {
      sinOverRate = pathLength * (1. - angle * angle / 6.);
      oneMinusCosOverRate = pathLength * angle * (0.5 - angle * angle / 24.);
    } else {
      sinOverRate = std::sin(angle) / rate;
      oneMinusCosOverRate = (1. - std::cos(angle)) / rate;
    }
    double const sinAngle = std::sin(angle);
    double const cosAngle = std::cos(angle);
    position.x = state.position.x + tx * sinOverRate - ty * oneMinusCosOverRate;
    position.y = state.position.y + ty * sinOverRate + tx * oneMinusCosOverRate;
    position.z = state.position.z + tz * pathLength;
    direction.x = tx * cosAngle - ty * sinAngle;
    direction.y = ty * cosAngle + tx * sinAngle;
    direction.z = tz;
  }

  // ---------------------------------------------------------------- crossing with a plane
  // Plane: a point on it and its unit normal. Returns false if no crossing was found.
  // Starts from the straight-line solution and refines with Newton steps (the nearest crossing,
  // in either direction, like the legacy "anyDirection" propagator). Rejects turns above maxTurnAngle.
  ALPAKA_FN_HOST_ACC inline bool crossPlane(State const& state,
                                            Vector3 planePosition,
                                            Vector3 normal,
                                            double& pathLength,
                                            double maxTurnAngle = kMaxTurnAngle) {
    double const projection = dot(normal, state.direction);
    if (std::abs(projection) < kMinDirectionProjection)
      return false;
    pathLength = -dot(normal, sub(state.position, planePosition)) / projection;
    Vector3 position, direction;
    for (int iteration = 0; iteration < kMaxNewtonIterations; ++iteration) {
      moveAlong(state, pathLength, position, direction);
      double const distance = dot(normal, sub(position, planePosition));
      double const derivative = dot(normal, direction);
      if (std::abs(derivative) < kMinDirectionProjection)
        return false;
      double const step = distance / derivative;
      pathLength -= step;
      if (std::abs(step) < kNewtonTolerance)
        return std::abs(turningRate(state) * pathLength) <= maxTurnAngle;
    }
    return false;
  }

  // Crossing with a cylinder of the given radius around the z axis (BTL), forward or backward,
  // nearest to the start. Used only to centre the hit search window.
  ALPAKA_FN_HOST_ACC inline bool crossCylinder(State const& state,
                                               double radius,
                                               double& pathLength,
                                               double maxTurnAngle = kMaxTurnAngle) {
    // straight-line start: |position + pathLength * direction|_T = radius
    double const quadratic = state.direction.x * state.direction.x + state.direction.y * state.direction.y;
    if (quadratic < kMinTransverseDirection2)
      return false;
    double const linear = 2. * (state.position.x * state.direction.x + state.position.y * state.direction.y);
    double const constant = state.position.x * state.position.x + state.position.y * state.position.y - radius * radius;
    double const discriminant = linear * linear - 4. * quadratic * constant;
    if (discriminant < 0.)
      return false;
    double const root1 = (-linear + std::sqrt(discriminant)) / (2. * quadratic);
    double const root2 = (-linear - std::sqrt(discriminant)) / (2. * quadratic);
    pathLength = std::abs(root1) < std::abs(root2) ? root1 : root2;
    Vector3 position, direction;
    for (int iteration = 0; iteration < kMaxNewtonIterations; ++iteration) {
      moveAlong(state, pathLength, position, direction);
      double const distance = position.x * position.x + position.y * position.y - radius * radius;
      double const derivative = 2. * (position.x * direction.x + position.y * direction.y);
      if (std::abs(derivative) < kMinDirectionProjection)
        return false;
      double const step = distance / derivative;
      pathLength -= step;
      if (std::abs(step) < kNewtonTolerance)
        return std::abs(turningRate(state) * pathLength) <= maxTurnAngle;
    }
    return false;
  }

  // ---------------------------------------------------------------- track errors on a plane
  // Curvilinear parameters (CMSSW convention): (q/p, lambda, phi, xT, yT), with the position offset
  // xT * U + yT * V, U = (-sin phi, cos phi, 0), V = T x U.
  // cov15 = the 5x5 symmetric curvilinear covariance, lower triangle row by row:
  // (00, 10, 11, 20, 21, 22, 30, 31, 32, 33, 40, 41, 42, 43, 44).
  ALPAKA_FN_HOST_ACC inline double covarianceElement(float const* cov15, int row, int column) {
    int const lower = row < column ? column : row;
    int const upper = row < column ? row : column;
    return cov15[lower * (lower + 1) / 2 + upper];
  }

  // Build a state from curvilinear parameter offsets around a reference state.
  ALPAKA_FN_HOST_ACC inline State shifted(State const& reference, TrackParameters const& offsets) {
    double const qop0 = reference.charge / reference.momentum;
    double const lambda0 = std::asin(reference.direction.z);
    double const phi0 = std::atan2(reference.direction.y, reference.direction.x);
    double const qop = qop0 + offsets[0];
    double const lambda = lambda0 + offsets[1];
    double const phi = phi0 + offsets[2];
    State state = reference;
    state.momentum = std::abs(reference.charge / qop);
    state.direction = {std::cos(lambda) * std::cos(phi), std::cos(lambda) * std::sin(phi), std::sin(lambda)};
    // frame of the reference state
    double const sinPhi = std::sin(phi0), cosPhi = std::cos(phi0), sinLambda = std::sin(lambda0),
                 cosLambda = std::cos(lambda0);
    Vector3 const axisU{-sinPhi, cosPhi, 0.};
    Vector3 const axisV{-sinLambda * cosPhi, -sinLambda * sinPhi, cosLambda};  // T x U
    state.position = add(reference.position, add(mul(axisU, offsets[3]), mul(axisV, offsets[4])));
    return state;
  }

  // Derivatives (2x5) of the local (x, y) crossing point on a plane with respect to the 5 curvilinear track
  // parameters, by central differences (each parameter moved by kJacobianStepFraction of its error).
  ALPAKA_FN_HOST_ACC inline bool jacobianOnPlane(State const& state,
                                                 float const* cov15,
                                                 Vector3 planePosition,
                                                 Vector3 normal,
                                                 Vector3 axisX,
                                                 Vector3 axisY,
                                                 TrackParameters& jacobianX,
                                                 TrackParameters& jacobianY) {
    Vector3 position, direction;
    for (int i = 0; i < kNumTrackParameters; ++i) {
      double const sigma = std::sqrt(covarianceElement(cov15, i, i));
      double const step = sigma > 0. ? kJacobianStepFraction * sigma : kJacobianMinStep;
      TrackParameters offsets = {0., 0., 0., 0., 0.};
      double pathLength;
      offsets[i] = step;
      State const statePlus = shifted(state, offsets);
      if (!crossPlane(statePlus, planePosition, normal, pathLength))
        return false;
      moveAlong(statePlus, pathLength, position, direction);
      double const xPlus = dot(sub(position, planePosition), axisX), yPlus = dot(sub(position, planePosition), axisY);
      offsets[i] = -step;
      State const stateMinus = shifted(state, offsets);
      if (!crossPlane(stateMinus, planePosition, normal, pathLength))
        return false;
      moveAlong(stateMinus, pathLength, position, direction);
      double const xMinus = dot(sub(position, planePosition), axisX), yMinus = dot(sub(position, planePosition), axisY);
      jacobianX[i] = (xPlus - xMinus) / (2. * step);
      jacobianY[i] = (yPlus - yMinus) / (2. * step);
    }
    return true;
  }

  // 2x2 error J C J^T.
  ALPAKA_FN_HOST_ACC inline void errorFromJacobian(float const* cov15,
                                                   TrackParameters const& jacobianX,
                                                   TrackParameters const& jacobianY,
                                                   double& cxx,
                                                   double& cxy,
                                                   double& cyy) {
    cxx = cxy = cyy = 0.;
    for (int i = 0; i < kNumTrackParameters; ++i)
      for (int j = 0; j < kNumTrackParameters; ++j) {
        double const element = covarianceElement(cov15, i, j);
        cxx += jacobianX[i] * element * jacobianX[j];
        cxy += jacobianX[i] * element * jacobianY[j];
        cyy += jacobianY[i] * element * jacobianY[j];
      }
  }

  // Track position on a plane in the plane's local (x, y) coordinates, and its 2x2 error.
  // axisX, axisY = the plane's local x and y axes (unit vectors). Returns false if the crossing fails.
  ALPAKA_FN_HOST_ACC inline bool localPositionAndError(State const& state,
                                                       float const* cov15,
                                                       Vector3 planePosition,
                                                       Vector3 normal,
                                                       Vector3 axisX,
                                                       Vector3 axisY,
                                                       double& localX,
                                                       double& localY,
                                                       double& cxx,
                                                       double& cxy,
                                                       double& cyy,
                                                       double& path) {
    double pathLength;
    if (!crossPlane(state, planePosition, normal, pathLength))
      return false;
    Vector3 position, direction;
    moveAlong(state, pathLength, position, direction);
    localX = dot(sub(position, planePosition), axisX);
    localY = dot(sub(position, planePosition), axisY);
    path = pathLength;
    TrackParameters jacobianX, jacobianY;
    if (!jacobianOnPlane(state, cov15, planePosition, normal, axisX, axisY, jacobianX, jacobianY))
      return false;
    errorFromJacobian(cov15, jacobianX, jacobianY, cxx, cxy, cyy);
    return true;
  }

  // Legacy Chi2MeasurementEstimator for a 2D hit: r^T (V_hit + C_track)^-1 r.
  ALPAKA_FN_HOST_ACC inline double chi2Local(double dx, double dy, double cxx, double cxy, double cyy) {
    double const determinant = cxx * cyy - cxy * cxy;
    if (!(determinant > 0.))
      return kNoChi2;
    return (dx * dx * cyy - 2. * dx * dy * cxy + dy * dy * cxx) / determinant;
  }

  // ---------------------------------------------------------------- tracker path (no Trajectory)
  // Path length from the point of closest approach to the outermost tracker state.
  // Central tracks: transverse helix arc between the two points, with the average pt and angle.
  // Forward tracks: delta z over the average |cos(theta)|. Compared with the path along the Trajectory:
  // the same in BTL, about 1 ps worse in ETL.
  ALPAKA_FN_HOST_ACC inline double trackerPath(double x0,
                                               double y0,
                                               double z0,
                                               double ptPca,
                                               double cosThetaPca,  // signed pz/p at the PCA
                                               Vector3 outerPosition,
                                               Vector3 outerMomentum,
                                               double bz) {
    double const pOut = std::sqrt(dot(outerMomentum, outerMomentum));
    double const ptOut = std::sqrt(outerMomentum.x * outerMomentum.x + outerMomentum.y * outerMomentum.y);
    double const cosThetaAverage = 0.5 * (std::abs(cosThetaPca) + std::abs(outerMomentum.z) / pOut);
    if (cosThetaAverage >= kForwardCosTheta)
      return std::abs(outerPosition.z - z0) / cosThetaAverage;
    double const ptAverage = 0.5 * (ptPca + ptOut);
    double const radius = ptAverage / (kBFieldToCurvature * std::abs(bz));
    double const chord =
        std::sqrt((outerPosition.x - x0) * (outerPosition.x - x0) + (outerPosition.y - y0) * (outerPosition.y - y0));
    double const ratio = chord / (2. * radius);
    double const transverseArc = 2. * radius * std::asin(ratio < 1. ? ratio : 1.);
    double const sinThetaAverage = std::sqrt(1. - cosThetaAverage * cosThetaAverage);
    return transverseArc / sinThetaAverage;
  }

  // ---------------------------------------------------------------- time of flight
  ALPAKA_FN_HOST_ACC inline float betaOf(float p2, float mass) {
    float const gammasq = 1.f + p2 / (mass * mass);
    return std::sqrt(1.f - 1.f / gammasq);
  }

  // Inputs for the TOF of one track: the tracker part uses two momenta (PCA and outer) with
  // weight kTofWeightPca on the PCA one (calibrated on the legacy segment sum); the gap from the
  // outer tracker state to the MTD hit uses the outer momentum.
  struct TofInput {
    float trackerPath;  // cm
    float gapPath;      // cm
    float p2Pca, p2Out;
    float sigmaPPca;  // GeV, error of |p| at the PCA
  };
  constexpr float kTofWeightPca = 0.37f;

  ALPAKA_FN_HOST_ACC inline float tofFor(TofInput const& input, float mass) {
    float const betaPca = betaOf(input.p2Pca, mass), betaOut = betaOf(input.p2Out, mass);
    return input.trackerPath * kInverseSpeedOfLight * (kTofWeightPca / betaPca + (1.f - kTofWeightPca) / betaOut) +
           input.gapPath * kInverseSpeedOfLight / betaOut;
  }

  // Error of the TOF from the momentum error (fully correlated along the track, legacy kCost).
  ALPAKA_FN_HOST_ACC inline float sigmaTofFor(TofInput const& input, float mass) {
    float const p2 = input.p2Pca;
    return (input.trackerPath + input.gapPath) * kInverseSpeedOfLight * input.sigmaPPca * mass * mass /
           (p2 * std::sqrt(p2 + mass * mass));
  }

  // Legacy time chi2 used to rank candidate hits (computeTrackTofPidInfo with addPIDError=false):
  // pion hypothesis, unless the hit is much more compatible with a kaon or proton ("heavy").
  // timeErrorVertex = beam spot time spread (0.2 ns). Computed in double so exp() cannot underflow to NaN.
  ALPAKA_FN_HOST_ACC inline float timeChi2(TofInput const& input,
                                           float timeHit,
                                           float timeErrorHit,
                                           float timeErrorVertex) {
    double const base =
        static_cast<double>(timeErrorHit) * timeErrorHit + static_cast<double>(timeErrorVertex) * timeErrorVertex;
    constexpr int kNumHypotheses = 3;
    std::array<double, kNumHypotheses> chi2;
    std::array<float, kNumHypotheses> const masses = {kMassPion, kMassKaon, kMassProton};
    for (int i = 0; i < kNumHypotheses; ++i) {
      double const deltaT = static_cast<double>(timeHit) - tofFor(input, masses[i]);
      double const sigmaTof = sigmaTofFor(input, masses[i]);
      chi2[i] = deltaT * deltaT / (base + sigmaTof * sigmaTof);
    }
    // probabilities relative to the smallest chi2 (same ratios as the legacy, no underflow)
    double const chi2Min = std::fmin(chi2[0], std::fmin(chi2[1], chi2[2]));
    double const relativePion = std::exp(-0.5 * (chi2[0] - chi2Min));
    double const relativeKaon = std::exp(-0.5 * (chi2[1] - chi2Min));
    double const relativeProton = std::exp(-0.5 * (chi2[2] - chi2Min));
    double const probHeavy = 1. - relativePion / (relativePion + relativeKaon + relativeProton);
    if (probHeavy > kHeavyProbabilityCut)
      return static_cast<float>(chi2[1] < chi2[2] ? chi2[1] : chi2[2]);
    return static_cast<float>(chi2[0]);
  }

  // Legacy ordering of two candidate hits (MTDHitMatchingInfo::operator<).
  ALPAKA_FN_HOST_ACC inline bool betterHit(float estimator1, float timeChi21, float estimator2, float timeChi22) {
    if (timeChi21 < kTimeChi2Threshold && timeChi22 < kTimeChi2Threshold)
      return estimator1 + kTimeChi2WeightLow * timeChi21 < estimator2 + kTimeChi2WeightLow * timeChi22;
    return estimator1 + kTimeChi2WeightHigh * timeChi21 < estimator2 + kTimeChi2WeightHigh * timeChi22;
  }

}  // namespace mtdtrackextender

#endif
