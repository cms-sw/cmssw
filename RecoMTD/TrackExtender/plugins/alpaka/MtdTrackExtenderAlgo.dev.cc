#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "MtdTrackExtenderAlgo.h"
#include "MtdTrackExtenderCellGrid.h"
#include "MtdTrackExtenderMath.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender {
  using namespace cms::alpakatools;
  using namespace ::mtdtrackextender;

  namespace {
    // legacy BTL navigation (BarrelDetLayer, MTDTrayBarrelLayer, GeneralBinFinderInPhi)
    constexpr double kBarrelCompatibleNumSigma = 3.;   // z tolerance of BarrelDetLayer::compatible, in sigma(z)
    constexpr double kNeighbourRodNumSigma = 3.;       // the next rod is tried within this many sigma of the edge
    constexpr double kOverlapHalfWidthFraction = 0.9;  // rod half-width used when the rods overlap in phi
    constexpr double kPhiBorderTolerance = 1e-6;       // rad
    // ETL hit search
    constexpr double kEtlWindowMargin = 1.;     // cm, added to the search window
    constexpr double kEtlMinPlaneOffset = 0.5;  // cm, minimum distance of the two reference planes from the disc
    constexpr double kParallelNormalZ = 0.999;  // a module plane this parallel to the disc uses the interpolation
    constexpr double kMinDirectionZ = 1e-3;     // minimum |dz/ds| in the window opening
    constexpr double kLooseSigma2Factor = 4.;   // the first module selection uses twice the reference sigma
    constexpr int kNumReferencePlanes = 2;
    // the number of ETL discs per side
    constexpr int kNumDiscsPerSide = 2;
    constexpr int kFirstNegativeEtlLayer = 1;
    // values of the results without a match (as the legacy TrackExtenderWithMTD)
    constexpr int32_t kNoMatch = -1;
    constexpr float kNoValue = -1.f;
    // threads per block of the kernels
    constexpr uint32_t kThreadsPerBlock = 64;

    ALPAKA_FN_ACC inline State outerState(MtdTrackInSoA::ConstView::const_element track) {
      double const px = track.outPx(), py = track.outPy(), pz = track.outPz();
      double const momentum = std::sqrt(px * px + py * py + pz * pz);
      return State{{track.outX(), track.outY(), track.outZ()},
                   {px / momentum, py / momentum, pz / momentum},
                   momentum,
                   track.charge(),
                   track.bz()};
    }

    ALPAKA_FN_ACC inline float trackerPathOf(MtdTrackInSoA::ConstView::const_element track) {
      return static_cast<float>(trackerPath(track.x0(),
                                            track.y0(),
                                            track.z0(),
                                            track.ptPca(),
                                            track.cosThetaPca(),
                                            Vector3{track.outX(), track.outY(), track.outZ()},
                                            Vector3{track.outPx(), track.outPy(), track.outPz()},
                                            track.bz()));
    }

    ALPAKA_FN_ACC inline TofInput tofInputOf(MtdTrackInSoA::ConstView::const_element track, float gap) {
      float const p2Out = track.outPx() * track.outPx() + track.outPy() * track.outPy() + track.outPz() * track.outPz();
      return TofInput{trackerPathOf(track), gap, track.pPca() * track.pPca(), p2Out, track.sigmaPPca()};
    }
  }  // namespace

  // ------------------------------------------------------------------ kernel 1
  class MatchHitsKernel {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  MtdTrackInSoA::ConstView tracks,
                                  MtdHitInSoA::ConstView hits,
                                  MtdCellSoA::ConstView cells,
                                  MtdPlaneSoA::ConstView rods,
                                  MtdPlaneSoA::ConstView modules,
                                  MtdRecordSoA::View records,
                                  MatchParams params) const {
      int32_t const numRecords = tracks.metadata().size() * kNumLayers;
      for (int32_t irecord : uniform_elements(acc, numRecords)) {
        int32_t const itrack = irecord / kNumLayers;
        int const layer = irecord % kNumLayers;
        records[irecord].hit() = kNoMatch;
        records[irecord].estimator() = kNoValue;
        records[irecord].timeChi2() = kNoValue;
        records[irecord].path() = 0.f;

        auto const track = tracks[itrack];
        if (!track.valid())
          continue;
        // ETL: only the two discs on the same side as the outer state (legacy rule)
        if (layer > 0 && (layer >= kFirstPositiveEtlLayer) != (track.outZ() > 0.f))
          continue;

        State const state = outerState(track);
        std::array<float, kNumCovarianceElements> covariance;
        for (int k = 0; k < kNumCovarianceElements; ++k)
          covariance[k] = track.outCov()(k);
        float const* const cov15 = covariance.data();

        // ---- candidate evaluation, common to BTL and ETL: keep the best hit by the legacy ordering
        TofInput tofInput = tofInputOf(track, 0.f);
        int32_t bestHit = kNoMatch;
        float bestEstimator = 0.f, bestTimeChi2 = 0.f, bestPath = 0.f;
        auto evaluateHit =
            [&](int32_t ihit, double trackX, double trackY, double txx, double txy, double tyy, double pathLength) {
              auto const hit = hits[ihit];
              float const estimator = static_cast<float>(
                  chi2Local(hit.lx() - trackX, hit.ly() - trackY, txx + hit.exx(), txy + hit.exy(), tyy + hit.eyy()));
              if (!(estimator <= params.estimatorMaxChi2))
                return;
              tofInput.gapPath = static_cast<float>(std::abs(pathLength));
              float const hitTimeChi2 = timeChi2(tofInput, hit.time(), hit.timeError(), params.bsTimeSpread);
              if (bestHit < 0 || betterHit(estimator, hitTimeChi2, bestEstimator, bestTimeChi2)) {
                bestHit = ihit;
                bestEstimator = estimator;
                bestTimeChi2 = hitTimeChi2;
                bestPath = static_cast<float>(pathLength);
              }
            };
        double const nSigma = params.nSigmaWindow;  // 10, the legacy estimator's nSigma

        if (layer == 0) {
          // ================= BTL: the legacy navigation (MTDTrayBarrelLayer + MTDDetTray) =================
          // 1) BarrelDetLayer::compatible: cross the layer cylinder; z inside the half-length, or inside
          //    half-length + half-thickness * |dz|/dperp + 3 sigma(z)
          double cylinderPath;
          if (!crossCylinder(state, params.layerRef[0], cylinderPath))
            continue;
          Vector3 crossingPosition, crossingDirection;
          moveAlong(state, cylinderPath, crossingPosition, crossingDirection);
          if (std::abs(crossingPosition.z) >= params.btlHalfLength) {
            double const radius =
                std::sqrt(crossingPosition.x * crossingPosition.x + crossingPosition.y * crossingPosition.y);
            Vector3 const normal{crossingPosition.x / radius, crossingPosition.y / radius, 0.};
            double localX, localY, cxx, cxy, cyy, path;
            if (!localPositionAndError(state,
                                       cov15,
                                       crossingPosition,
                                       normal,
                                       Vector3{-normal.y, normal.x, 0.},
                                       Vector3{0., 0., 1.},
                                       localX,
                                       localY,
                                       cxx,
                                       cxy,
                                       cyy,
                                       path))
              continue;
            double const dperp =
                std::sqrt(crossingDirection.x * crossingDirection.x + crossingDirection.y * crossingDirection.y);
            double const dz = params.btlHalfLength + params.btlHalfThickness * std::abs(crossingDirection.z) / dperp +
                              kBarrelCompatibleNumSigma * std::sqrt(cyy);
            if (std::abs(crossingPosition.z) >= dz)
              continue;
          }
          // a module is "compatible" if the crossing is inside its bounds widened by nSigma track sigmas;
          // then all its hits are candidates. Returns the local x and errors of the crossing.
          auto visitModule = [&](int32_t imodule, double& outX, double& outSigmaX, double& outSigmaY) -> bool {
            auto const module = modules[imodule];
            Vector3 const planePosition{module.px(), module.py(), module.pz()};
            Vector3 const normal{module.nX(), module.nY(), module.nZ()};
            Vector3 const axisX{module.axX(), module.axY(), module.axZ()};
            Vector3 const axisY{module.ayX(), module.ayY(), module.ayZ()};
            double trackX, trackY, txx, txy, tyy, pathLength;
            if (!localPositionAndError(
                    state, cov15, planePosition, normal, axisX, axisY, trackX, trackY, txx, txy, tyy, pathLength))
              return false;
            bool const inside = (std::abs(trackX) < module.halfX() && std::abs(trackY) < module.halfY()) ||
                                (std::abs(trackX) < module.halfX() + nSigma * std::sqrt(txx) &&
                                 std::abs(trackY) < module.halfY() + nSigma * std::sqrt(tyy));
            if (!inside)
              return false;
            outX = trackX;
            outSigmaX = std::sqrt(txx);
            outSigmaY = std::sqrt(tyy);
            for (int32_t ihit = cells[imodule].start(); ihit < cells[imodule + 1].start(); ++ihit)
              evaluateHit(ihit, trackX, trackY, txx, txy, tyy, pathLength);
            return true;
          };
          // MTDDetTray::compatibleDets: rod plane within bounds (nSigma), closest module in z, then the
          // neighbours on each side while within reach and compatible
          auto visitRod = [&](int32_t irod, double& firstX, double& firstSigmaX) -> bool {
            auto const rod = rods[irod];
            Vector3 const planePosition{rod.px(), rod.py(), rod.pz()};
            Vector3 const normal{rod.nX(), rod.nY(), rod.nZ()};
            Vector3 const axisX{rod.axX(), rod.axY(), rod.axZ()};
            Vector3 const axisY{rod.ayX(), rod.ayY(), rod.ayZ()};
            double rodX, rodY, rxx, rxy, ryy, rodPath;
            if (!localPositionAndError(
                    state, cov15, planePosition, normal, axisX, axisY, rodX, rodY, rxx, rxy, ryy, rodPath))
              return false;
            bool const inside = (std::abs(rodX) < rod.halfX() && std::abs(rodY) < rod.halfY()) ||
                                (std::abs(rodX) < rod.halfX() + nSigma * std::sqrt(rxx) &&
                                 std::abs(rodY) < rod.halfY() + nSigma * std::sqrt(ryy));
            if (!inside)
              return false;
            Vector3 start, startDirection;
            moveAlong(state, rodPath, start, startDirection);
            int32_t const first = rod.first(), numModules = rod.count();
            // GenericBinFinderInZ: borders half way between consecutive module z positions
            int bin = 0;
            for (int i = 0; i < numModules - 1; ++i)
              if (start.z > 0.5 * (modules[first + i].pz() + modules[first + i + 1].pz()))
                bin = i + 1;
            double closestX, closestSigmaX, closestSigmaY;
            if (!visitModule(first + bin, closestX, closestSigmaX, closestSigmaY))
              return false;  // closest not compatible: the neighbours are not tried
            firstX = closestX;
            firstSigmaX = closestSigmaX;
            double const maxDy = nSigma * closestSigmaY;
            double const halfLength = modules[first + bin].halfY();
            double unusedX, unusedSigmaX, unusedSigmaY;
            auto withinReach = [&](int32_t imodule) {
              auto const module = modules[imodule];
              double const localY = dot(sub(start, Vector3{module.px(), module.py(), module.pz()}),
                                        Vector3{module.ayX(), module.ayY(), module.ayZ()});
              return std::abs(localY) < halfLength + maxDy;
            };
            for (int i = bin + 1; i < numModules; ++i)
              if (!withinReach(first + i) || !visitModule(first + i, unusedX, unusedSigmaX, unusedSigmaY))
                break;
            for (int i = bin - 1; i >= 0; --i)
              if (!withinReach(first + i) || !visitModule(first + i, unusedX, unusedSigmaX, unusedSigmaY))
                break;
            return true;
          };
          // MTDTrayBarrelLayer::compatibleDets: the closest rod in phi; the next rod only if the track
          // is within 3 sigma of the closest rod's edge (or the closest rod gave nothing)
          int32_t const numRods = params.btlNumRods;
          double const phi = std::atan2(crossingPosition.y, crossingPosition.x);
          int32_t closest = -1;
          if (params.btlRodsPeriodic) {  // PeriodicBinFinderInPhi
            double binPosition = std::fmod(phi - params.btlRodPhiOffset, 2. * M_PI) / params.btlRodPhiStep;
            if (binPosition < 0.)
              binPosition += numRods;
            closest = static_cast<int>(binPosition) < numRods - 1 ? static_cast<int>(binPosition) : numRods - 1;
          } else {  // GeneralBinFinderInPhi on the PhiBorderFinder borders
            auto positive = [](double angle) { return angle > 0. ? angle : angle + 2. * M_PI; };
            for (int32_t i = 0; i < numRods && closest < 0; ++i) {
              double lowerBorder = rods[i].border(), upperBorder = rods[(i + 1) % numRods].border(), trackPhi = phi;
              if (lowerBorder > upperBorder) {
                lowerBorder = positive(lowerBorder);
                upperBorder = positive(upperBorder);
                trackPhi = positive(trackPhi);
              }
              if (trackPhi > lowerBorder - kPhiBorderTolerance && trackPhi < upperBorder)
                closest = i;
            }
            if (closest < 0)
              continue;  // legacy throws here; never seen
          }
          double rodX = 0., rodSigmaX = 0.;
          bool checkNext = false;
          double distance = 0.;
          if (visitRod(closest, rodX, rodSigmaX)) {
            double halfWidth = rods[closest].halfX();
            if (params.btlRodsOverlap)
              halfWidth *= kOverlapHalfWidthFraction;
            distance = rodX;
            checkNext = std::abs(distance) + kNeighbourRodNumSigma * rodSigmaX > halfWidth;
          } else {
            checkNext = true;
            double const rodPhi =
                std::atan2(static_cast<double>(rods[closest].py()), static_cast<double>(rods[closest].px()));
            double dphi = phi - rodPhi;
            dphi = dphi > M_PI ? dphi - 2. * M_PI : (dphi < -M_PI ? dphi + 2. * M_PI : dphi);
            distance = dphi > 0. ? -1. : 1.;
          }
          if (checkNext) {
            int32_t next = distance < 0. ? closest + 1 : closest - 1;
            next = ((next % numRods) + numRods) % numRods;
            visitRod(next, rodX, rodSigmaX);
          }
        } else {
          // ================= ETL: hits in a window of cells around the crossing of the disc =================
          Vector3 const referencePosition{0., 0., params.layerRef[layer]}, referenceNormal{0., 0., 1.},
              referenceAxisX{1., 0., 0.}, referenceAxisY{0., 1., 0.};
          double localX, localY, cxx, cxy, cyy, path;
          if (!localPositionAndError(state,
                                     cov15,
                                     referencePosition,
                                     referenceNormal,
                                     referenceAxisX,
                                     referenceAxisY,
                                     localX,
                                     localY,
                                     cxx,
                                     cxy,
                                     cyy,
                                     path))
            continue;
          Vector3 crossingPosition, crossingDirection;
          moveAlong(state, path, crossingPosition, crossingDirection);
          // window: nSigma x (track error (+) hit error), plus the spread of the module planes around
          // the reference plane, plus a margin
          float const maxHitError = params.maxHitErr[layer];
          double const directionZ = std::abs(crossingDirection.z);
          double const tanIncl =
              std::sqrt(std::fmax(0., 1. - directionZ * directionZ)) / std::fmax(directionZ, kMinDirectionZ);
          double const geometrySpread = params.layerSpread[layer] * tanIncl + kEtlWindowMargin;
          double const windowX = nSigma * std::sqrt(cxx + maxHitError * maxHitError) + geometrySpread;
          double const windowY = nSigma * std::sqrt(cyy + maxHitError * maxHitError) + geometrySpread;
          // All ETL module planes are (nearly) parallel to the disc: the Jacobian of the global (x, y)
          // crossing is computed on two z planes around the disc and interpolated in z for each module,
          // then rotated to the module axes. One crossing per module instead of eleven.
          double const referenceSigma2 = std::fmax(cxx, cyy) + std::abs(cxy);
          std::array<TrackParameters, kNumReferencePlanes> referenceJacobianX, referenceJacobianY;
          std::array<double, kNumReferencePlanes> referenceZ = {0., 0.};
          bool etlFast = true;
          double const planeOffset = std::fmax(params.layerSpread[layer], kEtlMinPlaneOffset);
          for (int k = 0; k < kNumReferencePlanes; ++k) {
            referenceZ[k] = params.layerRef[layer] + (k == 0 ? -planeOffset : planeOffset);
            if (!jacobianOnPlane(state,
                                 cov15,
                                 Vector3{0., 0., referenceZ[k]},
                                 referenceNormal,
                                 referenceAxisX,
                                 referenceAxisY,
                                 referenceJacobianX[k],
                                 referenceJacobianY[k]))
              etlFast = false;
          }
          // the track on a module plane is the same for all hits of that module: keep the last one
          uint32_t lastDetId = 0;
          bool lastCompatible = false;
          double trackX = 0, trackY = 0, txx = 0, txy = 0, tyy = 0, pathLength = 0;
          auto visitCell = [&](int cell) {
            for (int32_t ihit = cells[cell].start(); ihit < cells[cell + 1].start(); ++ihit) {
              auto const hit = hits[ihit];
              if (hit.detId() != lastDetId) {
                lastDetId = hit.detId();
                lastCompatible = false;
                Vector3 const planePosition{hit.planeX(), hit.planeY(), hit.planeZ()};
                Vector3 const normal{hit.nX(), hit.nY(), hit.nZ()};
                Vector3 const axisX{hit.axX(), hit.axY(), hit.axZ()};
                Vector3 const axisY{hit.ayX(), hit.ayY(), hit.ayZ()};
                double modulePath;
                if (!crossPlane(state, planePosition, normal, modulePath))
                  continue;
                Vector3 modulePosition, moduleDirection;
                moveAlong(state, modulePath, modulePosition, moduleDirection);
                double const moduleX = dot(sub(modulePosition, planePosition), axisX),
                             moduleY = dot(sub(modulePosition, planePosition), axisY);
                double const looseSigma = std::sqrt(kLooseSigma2Factor * referenceSigma2);
                if (std::abs(moduleX) > hit.halfX() + nSigma * looseSigma ||
                    std::abs(moduleY) > hit.halfY() + nSigma * looseSigma)
                  continue;
                if (etlFast && std::abs(normal.z) > kParallelNormalZ) {
                  pathLength = modulePath;
                  trackX = moduleX;
                  trackY = moduleY;
                  double const weight = (planePosition.z - referenceZ[0]) / (referenceZ[1] - referenceZ[0]);
                  TrackParameters jacobianX, jacobianY;
                  for (int i = 0; i < kNumTrackParameters; ++i) {
                    double const globalX =
                        referenceJacobianX[0][i] + weight * (referenceJacobianX[1][i] - referenceJacobianX[0][i]);
                    double const globalY =
                        referenceJacobianY[0][i] + weight * (referenceJacobianY[1][i] - referenceJacobianY[0][i]);
                    jacobianX[i] = axisX.x * globalX + axisX.y * globalY;
                    jacobianY[i] = axisY.x * globalX + axisY.y * globalY;
                  }
                  errorFromJacobian(cov15, jacobianX, jacobianY, txx, txy, tyy);
                } else if (!localPositionAndError(state,
                                                  cov15,
                                                  planePosition,
                                                  normal,
                                                  axisX,
                                                  axisY,
                                                  trackX,
                                                  trackY,
                                                  txx,
                                                  txy,
                                                  tyy,
                                                  pathLength))
                  continue;
                // legacy: only modules whose bounds, widened by nSigma track sigmas, contain the crossing
                if (std::abs(trackX) > hit.halfX() + nSigma * std::sqrt(txx) ||
                    std::abs(trackY) > hit.halfY() + nSigma * std::sqrt(tyy))
                  continue;
                lastCompatible = true;
              }
              if (lastCompatible)
                evaluateHit(ihit, trackX, trackY, txx, txy, tyy, pathLength);
            }
          };
          int const ix0 = CellGrid::xyBin(static_cast<float>(crossingPosition.x - windowX)),
                    ix1 = CellGrid::xyBin(static_cast<float>(crossingPosition.x + windowX));
          int const iy0 = CellGrid::xyBin(static_cast<float>(crossingPosition.y - windowY)),
                    iy1 = CellGrid::xyBin(static_cast<float>(crossingPosition.y + windowY));
          for (int iy = iy0; iy <= iy1; ++iy)
            for (int ix = ix0; ix <= ix1; ++ix)
              visitCell(CellGrid::etlCell(layer, ix, iy));
        }

        // ---- legacy: only the best candidate is tested against the cuts
        float const chi2Cut = layer == 0 ? params.btlChi2Cut : params.etlChi2Cut;
        float const timeChi2Cut = layer == 0 ? params.btlTimeChi2Cut : params.etlTimeChi2Cut;
        if (bestHit >= 0 && bestEstimator < chi2Cut && bestTimeChi2 < timeChi2Cut) {
          records[irecord].hit() = bestHit;
          records[irecord].estimator() = bestEstimator;
          records[irecord].timeChi2() = bestTimeChi2;
          records[irecord].path() = bestPath;
        }
      }
    }
  };

  // ------------------------------------------------------------------ kernel 2
  class FinishTimingKernel {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  MtdTrackInSoA::ConstView tracks,
                                  MtdHitInSoA::ConstView hits,
                                  MtdRecordSoA::ConstView records,
                                  ::reco::MtdTrackExtenderSoA::View out,
                                  MatchParams params) const {
      for (int32_t itrack : uniform_elements(acc, tracks.metadata().size())) {
        auto result = out[itrack];
        result.btlChi2() = kNoValue;
        result.btlTimeChi2() = kNoValue;
        result.etlChi2() = kNoValue;
        result.etlTimeChi2() = kNoValue;
        result.btlHit() = kNoMatch;
        result.etlHit1() = kNoMatch;
        result.etlHit2() = kNoMatch;
        result.timed() = false;
        result.pathLength() = kNoValue;
        result.tmtd() = 0.f;
        result.sigmatmtd() = kNoValue;
        result.mtdPosX() = 0.f;
        result.mtdPosY() = 0.f;
        result.mtdPosZ() = 0.f;
        result.tofPi() = 0.f;
        result.tofK() = 0.f;
        result.tofP() = 0.f;
        result.sigmaTofPi() = kNoValue;
        result.sigmaTofK() = kNoValue;
        result.sigmaTofP() = kNoValue;
        result.t0() = 0.f;
        result.sigmat0() = kNoValue;
        result.beta() = 0.f;
        result.sigmaBeta() = 0.f;

        auto const track = tracks[itrack];
        if (!track.valid())
          continue;

        // ---- collect the matched layers
        auto const btlRecord = records[itrack * kNumLayers + 0];
        bool const hasBtl = btlRecord.hit() >= 0;
        if (hasBtl) {
          result.btlHit() = hits[btlRecord.hit()].orig();
          result.btlChi2() = btlRecord.estimator();
          result.btlTimeChi2() = btlRecord.timeChi2();
        }
        int const firstDisc = track.outZ() > 0.f ? kFirstPositiveEtlLayer : kFirstNegativeEtlLayer;  // this side
        std::array<int, kNumDiscsPerSide> etlRecords;
        int numEtl = 0;
        for (int disc = firstDisc; disc < firstDisc + kNumDiscsPerSide; ++disc)
          if (records[itrack * kNumLayers + disc].hit() >= 0)
            etlRecords[numEtl++] = itrack * kNumLayers + disc;
        if (numEtl > 0) {
          int bestRecord = etlRecords[0];
          if (numEtl == 2 && betterHit(records[etlRecords[1]].estimator(),
                                       records[etlRecords[1]].timeChi2(),
                                       records[etlRecords[0]].estimator(),
                                       records[etlRecords[0]].timeChi2()))
            bestRecord = etlRecords[1];
          result.etlChi2() = records[bestRecord].estimator();
          result.etlTimeChi2() = records[bestRecord].timeChi2();
          // inner = smaller |z| of the hit
          if (numEtl == 2 &&
              std::abs(hits[records[etlRecords[0]].hit()].gz()) > std::abs(hits[records[etlRecords[1]].hit()].gz()))
            std::swap(etlRecords[0], etlRecords[1]);
          result.etlHit1() = hits[records[etlRecords[0]].hit()].orig();
          if (numEtl == 2)
            result.etlHit2() = hits[records[etlRecords[1]].hit()].orig();
        }

        // ---- the time measurement (legacy buildTrack)
        int const numHits = (hasBtl ? 1 : 0) + numEtl;
        float hitTime = 0.f, hitTimeError = kNoValue, gap = 0.f;
        float hitX = 0.f, hitY = 0.f, hitZ = 0.f;
        bool validTime = false;
        if (numHits == 1) {
          int const record = hasBtl ? itrack * kNumLayers : etlRecords[0];
          auto const hit = hits[records[record].hit()];
          hitTime = hit.time();
          hitTimeError = hit.timeError();
          gap = std::abs(records[record].path());
          hitX = hit.gx();
          hitY = hit.gy();
          hitZ = hit.gz();
          validTime = true;
        } else if (numEtl == 2 && !hasBtl) {
          // combine the two ETL hits at the inner one: move the outer hit's time back along the
          // track (pion, outer momentum), compare, then average or keep the more precise one
          auto const hitInner = hits[records[etlRecords[0]].hit()];
          auto const hitOuter = hits[records[etlRecords[1]].hit()];
          float const pathInner = std::abs(records[etlRecords[0]].path());
          float const pathOuter = std::abs(records[etlRecords[1]].path());
          float const etlPath = std::abs(pathOuter - pathInner);
          float const p2Out =
              track.outPx() * track.outPx() + track.outPy() * track.outPy() + track.outPz() * track.outPz();
          gap = pathInner;
          if (etlPath > 0.f) {
            float const dtPion = etlPath * kInverseSpeedOfLight / betaOf(p2Out, kMassPion);
            float const dtProton = etlPath * kInverseSpeedOfLight / betaOf(p2Out, kMassProton);
            float const timeBack = hitOuter.time() - dtPion;
            float const error2Outer =
                hitOuter.timeError() * hitOuter.timeError() + (dtProton - dtPion) * (dtProton - dtPion);
            float const error2Inner = hitInner.timeError() * hitInner.timeError();
            if (error2Outer > 0.f && error2Inner > 0.f) {
              if ((timeBack - hitInner.time()) * (timeBack - hitInner.time()) <
                  (error2Outer + error2Inner) * params.etlTimeChi2Cut) {
                float const weightOuter = 1.f / error2Outer, weightInner = 1.f / error2Inner;
                float const error2Combined = 1.f / (weightOuter + weightInner);
                hitTime = (timeBack * weightOuter + hitInner.time() * weightInner) * error2Combined;
                hitTimeError = std::sqrt(error2Combined);
                hitX = hitInner.gx();
                hitY = hitInner.gy();
                hitZ = hitInner.gz();
              } else if (error2Outer <= error2Inner) {  // legacy: position left at (0,0,0) in these two branches
                hitTime = timeBack;
                hitTimeError = std::sqrt(error2Outer);
              } else {
                hitTime = hitInner.time();
                hitTimeError = hitInner.timeError();
              }
              validTime = true;
            }
          }
        }
        if (!validTime)
          continue;  // BTL+ETL or 3 hits: legacy "anomalous pattern", no time

        TofInput const tofInput = tofInputOf(track, gap);
        float const tofPion = tofFor(tofInput, kMassPion), tofKaon = tofFor(tofInput, kMassKaon),
                    tofProton = tofFor(tofInput, kMassProton);
        float const p2 = tofInput.p2Pca;
        result.timed() = true;
        result.pathLength() = tofInput.trackerPath + tofInput.gapPath;
        result.tmtd() = hitTime;
        result.sigmatmtd() = hitTimeError;
        result.mtdPosX() = hitX;
        result.mtdPosY() = hitY;
        result.mtdPosZ() = hitZ;
        result.tofPi() = tofPion;
        result.tofK() = tofKaon;
        result.tofP() = tofProton;
        result.sigmaTofPi() = sigmaTofFor(tofInput, kMassPion);
        result.sigmaTofK() = sigmaTofFor(tofInput, kMassKaon);
        result.sigmaTofP() = sigmaTofFor(tofInput, kMassProton);
        result.t0() = hitTime - tofPion;
        result.sigmat0() = std::sqrt(hitTimeError * hitTimeError + (tofProton - tofPion) * (tofProton - tofPion));
        result.beta() = betaOf(p2, kMassPion);
        result.sigmaBeta() = betaOf(p2, kMassProton) - betaOf(p2, kMassPion);
      }
    }
  };

  reco::MtdTrackExtenderDeviceCollection runMtdTrackExtender(Queue& queue,
                                                             MatchParams const& params,
                                                             TrackInDevice const& tracks,
                                                             HitInDevice const& hits,
                                                             CellDevice const& cells,
                                                             PlaneDevice const& rods,
                                                             PlaneDevice const& modules) {
    int32_t const numTracks = tracks.view().metadata().size();
    reco::MtdTrackExtenderDeviceCollection out(queue, numTracks);
    if (numTracks == 0)
      return out;
    RecordDevice records(queue, numTracks * kNumLayers);  // scratch: the best hit of each (track, layer)
    auto const workDivRecords =
        make_workdiv<Acc1D>(divide_up_by(numTracks * kNumLayers, kThreadsPerBlock), kThreadsPerBlock);
    alpaka::exec<Acc1D>(queue,
                        workDivRecords,
                        MatchHitsKernel{},
                        tracks.const_view(),
                        hits.const_view(),
                        cells.const_view(),
                        rods.const_view(),
                        modules.const_view(),
                        records.view(),
                        params);
    auto const workDivTracks = make_workdiv<Acc1D>(divide_up_by(numTracks, kThreadsPerBlock), kThreadsPerBlock);
    alpaka::exec<Acc1D>(queue,
                        workDivTracks,
                        FinishTimingKernel{},
                        tracks.const_view(),
                        hits.const_view(),
                        records.const_view(),
                        out.view(),
                        params);
    return out;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender
