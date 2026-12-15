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
//   * The tracker path length: helix steps between the hit states of the track fit (the legacy module steps along
//     the stored Trajectory with the propagator), and the end-point estimate used when the hit states are missing.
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

  // mass hypotheses of the time of flight
  enum MassHypothesis : int { kPionHypothesis = 0, kKaonHypothesis = 1, kProtonHypothesis = 2 };
  constexpr int kNumMassHypotheses = 3;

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
  // tracker path: below this field (T) a step between two hit states is a straight line
  constexpr double kMinFieldForHelix = 1e-3;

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
  ALPAKA_FN_HOST_ACC inline Vector3 cross(Vector3 first, Vector3 second) {
    return {first.y * second.z - first.z * second.y,
            first.z * second.x - first.x * second.z,
            first.x * second.y - first.y * second.x};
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

  // The z error of a state at a point, as the legacy uses it in BarrelDetLayer::compatible: czz of the cartesian
  // position error of the state, i.e. the error transverse to the track (in the plane perpendicular to the
  // direction at that point, the curvilinear frame) projected on z. It has no component along the track, so for an
  // inclined track it is smaller than the error of the crossing point of a surface. Returns false if the crossing of
  // the transverse plane fails.
  ALPAKA_FN_HOST_ACC inline bool transverseZError(
      State const& state, float const* cov15, Vector3 position, Vector3 direction, double& sigmaZ) {
    double const transverse = std::sqrt(direction.x * direction.x + direction.y * direction.y);
    if (!(transverse > 0.))
      return false;
    Vector3 const axisU{-direction.y / transverse, direction.x / transverse, 0.};
    Vector3 const axisV{-direction.z * axisU.y, direction.z * axisU.x, direction.x * axisU.y - direction.y * axisU.x};
    TrackParameters jacobianU, jacobianV;
    if (!jacobianOnPlane(state, cov15, position, direction, axisU, axisV, jacobianU, jacobianV))
      return false;
    double cuu, cuv, cvv;
    errorFromJacobian(cov15, jacobianU, jacobianV, cuu, cuv, cvv);
    sigmaZ = std::abs(axisV.z) * std::sqrt(cvv);
    return true;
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

  // Unit direction of the track at a signed path from the state, in a plane's local (x, y) axes.
  ALPAKA_FN_HOST_ACC inline void localDirection(
      State const& state, double path, Vector3 axisX, Vector3 axisY, double& directionX, double& directionY) {
    Vector3 position, direction;
    moveAlong(state, path, position, direction);
    directionX = dot(direction, axisX);
    directionY = dot(direction, axisY);
  }

  // Path from the outer state to the hit plane after the update with the hit, as the legacy final path (the refit
  // with the MTD hit ends at the updated state): the crossing moves on the plane by K r, with r = hit - crossing and
  // K = C_track (C_track + V_hit)^-1, and the path to it changes by the in-plane direction times that shift (first
  // order, the outer state position fixed). The shift matters where the track runs along the plane: BTL at large
  // |eta|, where the crossing z error is several mm and the BTL hit measures z to about a mm.
  ALPAKA_FN_HOST_ACC inline double updatedPath(double path,
                                               double directionX,
                                               double directionY,
                                               double dx,
                                               double dy,
                                               double trackXX,
                                               double trackXY,
                                               double trackYY,
                                               double sumXX,
                                               double sumXY,
                                               double sumYY) {
    double const determinant = sumXX * sumYY - sumXY * sumXY;
    if (!(determinant > 0.))
      return path;
    // (C_track + V_hit)^-1 r
    double const weightedX = (sumYY * dx - sumXY * dy) / determinant;
    double const weightedY = (sumXX * dy - sumXY * dx) / determinant;
    double const shiftX = trackXX * weightedX + trackXY * weightedY;
    double const shiftY = trackXY * weightedX + trackYY * weightedY;
    return path + directionX * shiftX + directionY * shiftY;
  }

  // Error of the updated path above: the crossing after the update has the covariance P = C - C (C + V)^-1 C
  // = C (C + V)^-1 V on the plane, and the path changes by the in-plane direction d times a shift of the
  // crossing, so sigma(path)^2 = d^T P d (first order, the outer state position fixed as for the path itself).
  ALPAKA_FN_HOST_ACC inline double updatedPathError(double directionX,
                                                    double directionY,
                                                    double trackXX,
                                                    double trackXY,
                                                    double trackYY,
                                                    double sumXX,
                                                    double sumXY,
                                                    double sumYY) {
    double const determinant = sumXX * sumYY - sumXY * sumXY;
    if (!(determinant > 0.))
      return 0.;
    // C d and (C + V)^-1 C d
    double const cdX = trackXX * directionX + trackXY * directionY;
    double const cdY = trackXY * directionX + trackYY * directionY;
    double const weightedX = (sumYY * cdX - sumXY * cdY) / determinant;
    double const weightedY = (sumXX * cdY - sumXY * cdX) / determinant;
    // d^T C d - (C d)^T (C + V)^-1 (C d)
    double const variance = directionX * cdX + directionY * cdY - (cdX * weightedX + cdY * weightedY);
    return variance > 0. ? std::sqrt(variance) : 0.;
  }

  // Legacy Chi2MeasurementEstimator for a 2D hit: r^T (V_hit + C_track)^-1 r.
  ALPAKA_FN_HOST_ACC inline double chi2Local(double dx, double dy, double cxx, double cxy, double cyy) {
    double const determinant = cxx * cyy - cxy * cxy;
    if (!(determinant > 0.))
      return kNoChi2;
    return (dx * dx * cyy - 2. * dx * dy * cxy + dy * dy * cxx) / determinant;
  }

  // ---------------------------------------------------------------- tracker path
  // Length of the helix between two states of a track (consecutive hit states of the fit) in the field bz: the
  // transverse arc from the chord and the average transverse momentum of the two states, combined with the
  // longitudinal step (constant pitch in a uniform field). The steps between hits are well below half a turn.
  ALPAKA_FN_HOST_ACC inline double helixStepLength(Vector3 from, Vector3 to, double ptFrom, double ptTo, double bz) {
    double const dx = to.x - from.x, dy = to.y - from.y, dz = to.z - from.z;
    double const chord = std::sqrt(dx * dx + dy * dy);
    double transverse = chord;
    double const absBz = std::abs(bz);
    if (absBz > kMinFieldForHelix) {
      double const radius = 0.5 * (ptFrom + ptTo) / (kBFieldToCurvature * absBz);
      double const ratio = chord / (2. * radius);
      transverse = 2. * radius * std::asin(ratio < 1. ? ratio : 1.);
    }
    return std::sqrt(transverse * transverse + dz * dz);
  }

  // End-point estimate, used only when the hit states of the fit are not available.
  // Path length from the point of closest approach to the outermost tracker state.
  // Central tracks: transverse helix arc between the two points, with the average pt and angle.
  // Forward tracks: delta z over the average |cos(theta)|. The legacy module sums the path along the
  // Trajectory instead.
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
  ALPAKA_FN_HOST_ACC inline float massOf(int hypothesis) {
    return hypothesis == kPionHypothesis ? kMassPion : (hypothesis == kKaonHypothesis ? kMassKaon : kMassProton);
  }

  ALPAKA_FN_HOST_ACC inline float betaOf(float p2, float mass) {
    float const gammasq = 1.f + p2 / (mass * mass);
    return std::sqrt(1.f - 1.f / gammasq);
  }

  ALPAKA_FN_HOST_ACC inline double inverseBetaOf(double p2, double mass) { return std::sqrt(1. + mass * mass / p2); }

  // End-point estimate of the tracker part of the TOF, used only when the hit states of the fit are not available:
  // the average of 1/beta at the PCA and outer momenta (weight kTofWeightPca on the PCA one).
  constexpr float kTofWeightPca = 0.5f;
  ALPAKA_FN_HOST_ACC inline float endPointTrackerTof(float trackerPath, float p2Pca, float p2Out, float mass) {
    return trackerPath * kInverseSpeedOfLight *
           (kTofWeightPca / betaOf(p2Pca, mass) + (1.f - kTofWeightPca) / betaOf(p2Out, mass));
  }

  // Inputs for the TOF of one track. The tracker part (PCA -> outermost hit) comes with the track, one value per
  // mass hypothesis, summed over the steps between the hit states of the fit. The gap from the outermost tracker
  // state to the MTD hit uses the outer momentum.
  struct TofInput {
    float trackerPath;                                 // cm
    float gapPath;                                     // cm
    std::array<float, kNumMassHypotheses> trackerTof;  // ns, tracker part of the TOF per mass hypothesis
    float p2Pca, p2Out;
    float sigmaPPca;     // GeV, error of |p| at the PCA
    float sigmaGapPath;  // cm, error of the gap path (0: momentum error only, as the legacy)
  };

  ALPAKA_FN_HOST_ACC inline float tofFor(TofInput const& input, int hypothesis) {
    return input.trackerTof[hypothesis] +
           input.gapPath * kInverseSpeedOfLight / betaOf(input.p2Out, massOf(hypothesis));
  }

  // Error of the TOF from the momentum error (fully correlated along the track, legacy kCost), and in quadrature
  // the error of the gap path at the outer velocity when sigmaGapPath is set.
  ALPAKA_FN_HOST_ACC inline float sigmaTofFor(TofInput const& input, int hypothesis) {
    float const mass = massOf(hypothesis);
    float const p2 = input.p2Pca;
    float const fromMomentum = (input.trackerPath + input.gapPath) * kInverseSpeedOfLight * input.sigmaPPca * mass *
                               mass / (p2 * std::sqrt(p2 + mass * mass));
    if (!(input.sigmaGapPath > 0.f))
      return fromMomentum;
    float const fromPath = input.sigmaGapPath * kInverseSpeedOfLight / betaOf(input.p2Out, mass);
    return std::sqrt(fromMomentum * fromMomentum + fromPath * fromPath);
  }

  // Legacy time chi2 used to rank candidate hits (computeTrackTofPidInfo with addPIDError=false):
  // pion hypothesis, unless the hit is much more compatible with a kaon or proton ("heavy").
  // timeErrorVertex = beam spot time spread (0.2 ns). Computed in double so exp() cannot underflow to NaN.
  ALPAKA_FN_HOST_ACC inline float timeChi2(TofInput const& input,
                                           float timeHit,
                                           float timeErrorHit,
                                           float timeErrorVertex) {
    // the whole computation in double (the probabilities below need it); the inputs are converted once
    double const hitTime = timeHit;
    double const hitTimeError = timeErrorHit;
    double const vertexTimeError = timeErrorVertex;
    double const base = hitTimeError * hitTimeError + vertexTimeError * vertexTimeError;
    std::array<double, kNumMassHypotheses> chi2;
    for (int i = 0; i < kNumMassHypotheses; ++i) {
      double const tof = tofFor(input, i);
      double const sigmaTof = sigmaTofFor(input, i);
      double const deltaT = hitTime - tof;
      chi2[i] = deltaT * deltaT / (base + sigmaTof * sigmaTof);
    }
    // probabilities relative to the smallest chi2 (same ratios as the legacy, no underflow)
    double const chi2Min = std::fmin(chi2[kPionHypothesis], std::fmin(chi2[kKaonHypothesis], chi2[kProtonHypothesis]));
    double const relativePion = std::exp(-0.5 * (chi2[kPionHypothesis] - chi2Min));
    double const relativeKaon = std::exp(-0.5 * (chi2[kKaonHypothesis] - chi2Min));
    double const relativeProton = std::exp(-0.5 * (chi2[kProtonHypothesis] - chi2Min));
    double const probHeavy = 1. - relativePion / (relativePion + relativeKaon + relativeProton);
    if (probHeavy > kHeavyProbabilityCut)
      return static_cast<float>(chi2[kKaonHypothesis] < chi2[kProtonHypothesis] ? chi2[kKaonHypothesis]
                                                                                : chi2[kProtonHypothesis]);
    return static_cast<float>(chi2[kPionHypothesis]);
  }

  // Legacy ordering of two candidate hits (MTDHitMatchingInfo::operator<).
  ALPAKA_FN_HOST_ACC inline bool betterHit(float estimator1, float timeChi21, float estimator2, float timeChi22) {
    if (timeChi21 < kTimeChi2Threshold && timeChi22 < kTimeChi2Threshold)
      return estimator1 + kTimeChi2WeightLow * timeChi21 < estimator2 + kTimeChi2WeightLow * timeChi22;
    return estimator1 + kTimeChi2WeightHigh * timeChi21 < estimator2 + kTimeChi2WeightHigh * timeChi22;
  }

}  // namespace mtdtrackextender

#endif
