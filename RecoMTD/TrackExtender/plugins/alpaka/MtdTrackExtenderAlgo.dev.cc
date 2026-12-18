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
    // legacy BTL navigation: values hard-coded in BarrelDetLayer::compatible and MTDTrayBarrelLayer, kept as
    // constants so that the same hits are found as with the legacy navigation
    constexpr double kBarrelCompatibleNumSigma = 3.;   // z tolerance of BarrelDetLayer::compatible, in sigma(z)
    constexpr double kDiscCompatibleNumSigma = 3.;     // r tolerance of MTDSectorForwardDoubleLayer::compatible
    constexpr double kNeighbourRodNumSigma = 3.;       // the next rod is tried within this many sigma of the edge
    constexpr double kOverlapHalfWidthFraction = 0.9;  // rod half-width used when the rods overlap in phi
    constexpr double kPhiBorderTolerance = 1e-6;       // rad, numerical tolerance of the phi bin finder
    // ETL navigation
    constexpr double kMinDirectionZ = 1e-3;       // minimum |dz/ds| in the radial tolerance of a disc
    constexpr float kSectorInsideNumSigma = 1.f;  // MTDSectorForwardLayer: a sector is searched within 1 sigma
    constexpr int kNumFacesPerDisc = 2;           // front, back
    constexpr double kSortedYTolerance = 0.01;    // cm, rounding margin of the stored local y of the module centres
    // quick module compatibility from the sector crossing (straight line to the module plane, sector errors)
    constexpr double kQuickPositionMargin = 0.05;  // cm, bound on the straight-line approximation over a few mm
    constexpr double kQuickErrorFactor = 1.2;      // bound on the error growth from the sector to the module plane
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

    ALPAKA_FN_ACC inline TofInput tofInputOf(MtdTrackInSoA::ConstView::const_element track, float gap) {
      float const p2Out = track.outPx() * track.outPx() + track.outPy() * track.outPy() + track.outPz() * track.outPz();
      return TofInput{track.trackerPath(),
                      gap,
                      {track.trackerTofPi(), track.trackerTofK(), track.trackerTofP()},
                      track.pPca() * track.pPca(),
                      p2Out,
                      track.sigmaPPca(),
                      0.f};
    }
  }  // namespace

  // DiskSectorBounds::inside(point, error, scale) of an MTD sector: local (x, y, z) on the sector plane and the local
  // position error; as the legacy, the error is rotated to (r, phi) with LocalError::rotate.
  ALPAKA_FN_ACC inline bool insideDiskSector(MTDNavigationEtlSectorSoA::ConstView::const_element sector,
                                             double localX,
                                             double localY,
                                             double localZ,
                                             double errorXX,
                                             double errorXY,
                                             double errorYY,
                                             float scale) {
    if (localZ < -sector.halfThickness() || localZ > sector.halfThickness())
      return false;
    double const x = localX, y = localY + sector.offset();
    double const perp2 = x * x + y * y;
    if (perp2 == 0.)
      return scale * scale * errorYY > sector.rMin() * sector.rMin();
    double const perp = std::sqrt(perp2);
    double const radialError2 = (x * x * errorXX + y * y * errorYY - 2. * x * y * errorXY) / perp2;
    double const tangentialError2 = (y * y * errorXX + x * x * errorYY + 2. * x * y * errorXY) / perp2;
    double const deltaR = scale * std::sqrt(radialError2);
    double const deltaPhi = std::atan(scale * std::sqrt(tangentialError2 / perp2));
    double const phi = std::acos(y / perp);
    return perp >= std::fmax(sector.rMin() - deltaR, 0.) && perp <= sector.rMax() + deltaR &&
           phi <= sector.phiHalfExtension() + deltaPhi;
  }

  // ------------------------------------------------------------------ kernel 1
  class MatchHitsKernel {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  MtdTrackInSoA::ConstView tracks,
                                  MtdHitInSoA::ConstView hits,
                                  MtdCellSoA::ConstView cells,
                                  MTDNavigationPlaneSoA::ConstView rods,
                                  MTDNavigationPlaneSoA::ConstView modules,
                                  MTDNavigationEtlFaceSoA::ConstView faces,
                                  MTDNavigationEtlSectorSoA::ConstView sectors,
                                  MTDNavigationEtlSectorModuleSoA::ConstView sectorModules,
                                  MTDNavigationPlaneSoA::ConstView etlModules,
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
        records[irecord].sigmaPath() = 0.f;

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
        float bestEstimator = 0.f, bestTimeChi2 = 0.f, bestPath = 0.f, bestSigmaPath = 0.f;
        // the candidates are ranked with the path to the crossing (legacy); the path kept for the best hit is the
        // one to the crossing updated with the hit (legacy final path, from the refit with the MTD hit)
        auto evaluateHit = [&](int32_t ihit,
                               double trackX,
                               double trackY,
                               double txx,
                               double txy,
                               double tyy,
                               double pathLength,
                               double directionX,
                               double directionY) {
          auto const hit = hits[ihit];
          double const dx = hit.lx() - trackX, dy = hit.ly() - trackY;
          double const sumXX = txx + hit.exx(), sumXY = txy + hit.exy(), sumYY = tyy + hit.eyy();
          float const estimator = static_cast<float>(chi2Local(dx, dy, sumXX, sumXY, sumYY));
          if (!(estimator <= params.estimatorMaxChi2))
            return;
          tofInput.gapPath = static_cast<float>(std::abs(pathLength));
          float const hitTimeChi2 = timeChi2(tofInput, hit.time(), hit.timeError(), params.bsTimeSpread);
          if (bestHit < 0 || betterHit(estimator, hitTimeChi2, bestEstimator, bestTimeChi2)) {
            bestHit = ihit;
            bestEstimator = estimator;
            bestTimeChi2 = hitTimeChi2;
            bestPath = static_cast<float>(
                updatedPath(pathLength, directionX, directionY, dx, dy, txx, txy, tyy, sumXX, sumXY, sumYY));
            bestSigmaPath =
                static_cast<float>(updatedPathError(directionX, directionY, txx, txy, tyy, sumXX, sumXY, sumYY));
          }
        };
        double const nSigma = params.nSigmaWindow;  // 10, the legacy estimator's nSigma

        if (layer == 0) {
          // ================= BTL: the legacy navigation (MTDTrayBarrelLayer + MTDDetTray) =================
          // 1) BarrelDetLayer::compatible: cross the layer cylinder; z inside the half-length, or inside
          //    half-length + half-thickness * |dz|/dperp + 3 sigma(z)
          double cylinderPath;
          if (!crossCylinder(state, params.btlRadius, cylinderPath))
            continue;
          Vector3 crossingPosition, crossingDirection;
          moveAlong(state, cylinderPath, crossingPosition, crossingDirection);
          if (std::abs(crossingPosition.z) >= params.btlHalfLength) {
            // sigma(z) as the legacy: czz of the cartesian error of the state at the crossing, i.e. the error
            // transverse to the track projected on z
            double sigmaZ;
            if (!transverseZError(state, cov15, crossingPosition, crossingDirection, sigmaZ))
              continue;
            double const dperp =
                std::sqrt(crossingDirection.x * crossingDirection.x + crossingDirection.y * crossingDirection.y);
            double const dz = params.btlHalfLength + params.btlHalfThickness * std::abs(crossingDirection.z) / dperp +
                              kBarrelCompatibleNumSigma * sigmaZ;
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
            double directionX, directionY;
            localDirection(state, pathLength, axisX, axisY, directionX, directionY);
            for (int32_t ihit = cells[imodule].start(); ihit < cells[imodule + 1].start(); ++ihit)
              evaluateHit(ihit, trackX, trackY, txx, txy, tyy, pathLength, directionX, directionY);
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
              continue;  // the legacy navigation throws here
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
          // ================= ETL: the legacy navigation (MTDSectorForwardDoubleLayer, MTDSectorForwardLayer and
          // MTDDetSector), with the same tests and in the same order =================
          // legacy MTDSectorForwardDoubleLayer::compatible: the crossing of the front face of the disc within the
          // inner and outer radius, widened by half-thickness x tan(theta) + 3 sqrt(sigma_x^2 + sigma_y^2)
          {
            Vector3 const facePosition{0., 0., params.discFrontZ[layer]};
            double faceX, faceY, faceXX, faceXY, faceYY, facePath;
            if (!localPositionAndError(state,
                                       cov15,
                                       facePosition,
                                       Vector3{0., 0., 1.},
                                       Vector3{1., 0., 0.},
                                       Vector3{0., 1., 0.},
                                       faceX,
                                       faceY,
                                       faceXX,
                                       faceXY,
                                       faceYY,
                                       facePath))
              continue;
            Vector3 facePoint, faceDirection;
            moveAlong(state, facePath, facePoint, faceDirection);
            double const tanTheta = std::sqrt(faceDirection.x * faceDirection.x + faceDirection.y * faceDirection.y) /
                                    std::fmax(std::abs(faceDirection.z), kMinDirectionZ);
            double const deltaR =
                params.discHalfThickness[layer] * tanTheta + kDiscCompatibleNumSigma * std::sqrt(faceXX + faceYY);
            double const radius = std::sqrt(faceX * faceX + faceY * faceY);
            double const innerRadius = std::fmax(params.discRMin[layer] - deltaR, 0.);
            if (radius <= innerRadius || radius >= params.discRMax[layer] + deltaR)
              continue;
          }
          // GeomDetCompatibilityChecker: a module is compatible if the crossing of its plane is inside its bounds
          // widened by nSigma track sigmas; then all its hits are candidates
          Vector3 sectorCrossing{0., 0., 0.}, sectorDirection{0., 0., 1.};
          double sectorSigmaMax = 0.;
          auto addModule = [&](int32_t sectorModule) -> bool {
            auto const entry = sectorModules[sectorModule];
            auto const module = etlModules[entry.etlModule()];
            int32_t const cell = entry.cell();
            bool const empty = cells[cell].start() == cells[cell + 1].start();
            {
              // quick decision without the propagation of the errors: the module planes are parallel to the
              // sector plane, a few mm away, so the straight line from the sector crossing reaches the module
              // plane within kQuickPositionMargin, and the track error there is below kQuickErrorFactor times the
              // largest error on the sector plane. Clearly outside: not compatible; clearly inside and no hits:
              // compatible. Otherwise (or if the module has hits) the full propagation below decides.
              Vector3 const modulePosition{module.px(), module.py(), module.pz()};
              Vector3 const moduleNormal{module.nX(), module.nY(), module.nZ()};
              double const cosine = dot(sectorDirection, moduleNormal);
              if (std::abs(cosine) > kMinDirectionZ) {
                Vector3 const point =
                    add(sectorCrossing,
                        mul(sectorDirection, dot(sub(modulePosition, sectorCrossing), moduleNormal) / cosine));
                Vector3 const offset = sub(point, modulePosition);
                double const quickX = std::abs(dot(offset, Vector3{module.axX(), module.axY(), module.axZ()}));
                double const quickY = std::abs(dot(offset, Vector3{module.ayX(), module.ayY(), module.ayZ()}));
                double const window = nSigma * kQuickErrorFactor * sectorSigmaMax + kQuickPositionMargin;
                if (quickX > module.halfX() + window || quickY > module.halfY() + window)
                  return false;
                if (empty && quickX < module.halfX() - kQuickPositionMargin &&
                    quickY < module.halfY() - kQuickPositionMargin)
                  return true;
              }
            }
            double moduleX, moduleY, moduleXX, moduleXY, moduleYY, modulePath;
            if (!localPositionAndError(state,
                                       cov15,
                                       Vector3{module.px(), module.py(), module.pz()},
                                       Vector3{module.nX(), module.nY(), module.nZ()},
                                       Vector3{module.axX(), module.axY(), module.axZ()},
                                       Vector3{module.ayX(), module.ayY(), module.ayZ()},
                                       moduleX,
                                       moduleY,
                                       moduleXX,
                                       moduleXY,
                                       moduleYY,
                                       modulePath))
              return false;
            if (!(std::abs(moduleX) < module.halfX() + nSigma * std::sqrt(moduleXX) &&
                  std::abs(moduleY) < module.halfY() + nSigma * std::sqrt(moduleYY)))
              return false;
            double directionX, directionY;
            localDirection(state,
                           modulePath,
                           Vector3{module.axX(), module.axY(), module.axZ()},
                           Vector3{module.ayX(), module.ayY(), module.ayZ()},
                           directionX,
                           directionY);
            for (int32_t ihit = cells[cell].start(); ihit < cells[cell + 1].start(); ++ihit)
              evaluateHit(ihit, moduleX, moduleY, moduleXX, moduleXY, moduleYY, modulePath, directionX, directionY);
            return true;
          };
          // MTDDetSector::compatibleDets: the crossing of the sector plane inside the sector within nSigma; the module
          // closest to it (distance of the module centre); if that module is compatible, its neighbours along its
          // line (hshift) and the lines above and below (vshift) while compatible. Returns the compatible modules.
          auto searchSector = [&](int32_t isector) -> int {
            auto const sector = sectors[isector];
            Vector3 const sectorPosition{sector.px(), sector.py(), sector.pz()};
            Vector3 const axisX{sector.axX(), sector.axY(), sector.axZ()};
            Vector3 const axisY{sector.ayX(), sector.ayY(), sector.ayZ()};
            Vector3 const normal = cross(axisX, axisY);
            double sectorX, sectorY, sectorXX, sectorXY, sectorYY, sectorPath;
            if (!localPositionAndError(state,
                                       cov15,
                                       sectorPosition,
                                       normal,
                                       axisX,
                                       axisY,
                                       sectorX,
                                       sectorY,
                                       sectorXX,
                                       sectorXY,
                                       sectorYY,
                                       sectorPath))
              return 0;
            if (!insideDiskSector(sector, sectorX, sectorY, 0., sectorXX, sectorXY, sectorYY, nSigma))
              return 0;
            Vector3 const crossing = add(sectorPosition, add(mul(axisX, sectorX), mul(axisY, sectorY)));
            {
              Vector3 crossingPoint;
              moveAlong(state, sectorPath, crossingPoint, sectorDirection);
              sectorCrossing = crossing;
              // largest eigenvalue of the 2x2 error on the sector plane
              double const halfTrace = 0.5 * (sectorXX + sectorYY);
              double const halfDifference = 0.5 * (sectorXX - sectorYY);
              sectorSigmaMax = std::sqrt(halfTrace + std::sqrt(halfDifference * halfDifference + sectorXY * sectorXY));
            }
            int32_t const first = sector.firstModule(), numModules = sector.numModules();
            // the closest module (3D distance of its centre to the crossing; the first in the sector order if
            // several are equally close): from the crossing outwards in the local y of the module centres, until
            // the distance in y alone is larger than the closest distance found
            int32_t closest = kNoMatch;
            double closestDistance2 = 0.;
            auto tryModule = [&](int32_t sorted) {
              int32_t const k = sectorModules[first + sorted].sortedByY();
              auto const module = etlModules[sectorModules[first + k].etlModule()];
              Vector3 const offset = sub(crossing, Vector3{module.px(), module.py(), module.pz()});
              double const distance2 = dot(offset, offset);
              if (closest == kNoMatch || distance2 < closestDistance2 ||
                  (distance2 == closestDistance2 && k < closest)) {
                closest = k;
                closestDistance2 = distance2;
              }
            };
            auto beyond = [&](int32_t sorted) {
              double const distanceY =
                  std::abs(sectorY - static_cast<double>(sectorModules[first + sorted].sortedY())) - kSortedYTolerance;
              return closest != kNoMatch && distanceY > 0. && distanceY * distanceY > closestDistance2;
            };
            int32_t lower = 0, upper = numModules;  // first sorted row with sortedY >= sectorY
            while (lower < upper) {
              int32_t const middle = (lower + upper) / 2;
              if (sectorModules[first + middle].sortedY() < sectorY)
                lower = middle + 1;
              else
                upper = middle;
            }
            int32_t below = lower - 1, above = lower;
            while (below >= 0 || above < numModules) {
              bool const belowDone = below < 0 || beyond(below);
              bool const aboveDone = above >= numModules || beyond(above);
              if (belowDone && aboveDone)
                break;
              if (!belowDone)
                tryModule(below--);
              if (!aboveDone)
                tryModule(above++);
            }
            if (closest == kNoMatch || !addModule(first + closest))
              return 0;
            int found = 1;
            auto searchLine = [&](int32_t start) {
              for (int side = -1; side <= 1; side += 2) {
                int32_t k = start;
                for (int32_t step = 0; step < numModules; ++step) {
                  auto const entry = sectorModules[first + k];
                  k = side < 0 ? entry.left() : entry.right();
                  if (k < 0 || !addModule(first + k))
                    break;
                  ++found;
                }
              }
            };
            searchLine(closest);
            for (int side = -1; side <= 1; side += 2) {
              int32_t k = closest;
              for (int32_t step = 0; step < numModules; ++step) {
                auto const entry = sectorModules[first + k];
                int32_t next = side < 0 ? entry.down() : entry.up();
                if (next < 0) {
                  next = side < 0 ? entry.downClosest() : entry.upClosest();
                  if (next < 0)
                    break;
                }
                if (!addModule(first + next))
                  break;
                ++found;
                searchLine(next);
                k = next;
              }
            }
            return found;
          };
          // MTDSectorForwardDoubleLayer::compatibleDets: the front face, then the back face
          // (MTDSectorForwardLayer::compatibleDets: ForwardDetLayer::compatible on the face, then its sectors in order;
          // a sector is searched if the crossing of the face is inside it within 1 sigma of the error on the face, as
          // in the legacy without rotating the error; the search stops at the first such sector without compatible
          // modules)
          for (int iface = 0; iface < kNumFacesPerDisc; ++iface) {
            auto const face = faces[(layer - 1) * kNumFacesPerDisc + iface];
            double faceX, faceY, faceXX, faceXY, faceYY, facePath;
            if (!localPositionAndError(state,
                                       cov15,
                                       Vector3{0., 0., face.z()},
                                       Vector3{0., 0., 1.},
                                       Vector3{1., 0., 0.},
                                       Vector3{0., 1., 0.},
                                       faceX,
                                       faceY,
                                       faceXX,
                                       faceXY,
                                       faceYY,
                                       facePath))
              continue;
            Vector3 facePoint, faceDirection;
            moveAlong(state, facePath, facePoint, faceDirection);
            double const radius2 = faceX * faceX + faceY * faceY;
            bool compatible = radius2 > face.rMin() * face.rMin() && radius2 < face.rMax() * face.rMax();
            if (!compatible) {
              double const deltaR =
                  face.halfThickness() *
                      std::sqrt(faceDirection.x * faceDirection.x + faceDirection.y * faceDirection.y) /
                      std::fmax(std::abs(faceDirection.z), kMinDirectionZ) +
                  kDiscCompatibleNumSigma * std::sqrt(faceXX + faceYY);
              double const innerRadius = std::fmax(face.rMin() - deltaR, 0.);
              double const outerRadius = face.rMax() + deltaR;
              compatible = radius2 > innerRadius * innerRadius && radius2 < outerRadius * outerRadius;
            }
            if (!compatible)
              continue;
            for (int32_t s = 0; s < face.numSectors(); ++s) {
              int32_t const isector = face.firstSector() + s;
              auto const sector = sectors[isector];
              Vector3 const axisX{sector.axX(), sector.axY(), sector.axZ()};
              Vector3 const axisY{sector.ayX(), sector.ayY(), sector.ayZ()};
              Vector3 const offset = sub(facePoint, Vector3{sector.px(), sector.py(), sector.pz()});
              if (insideDiskSector(sector,
                                   dot(offset, axisX),
                                   dot(offset, axisY),
                                   dot(offset, cross(axisX, axisY)),
                                   faceXX,
                                   faceXY,
                                   faceYY,
                                   kSectorInsideNumSigma) &&
                  searchSector(isector) == 0)
                break;
            }
          }
        }

        // ---- legacy: only the best candidate is tested against the cuts
        float const chi2Cut = layer == 0 ? params.btlChi2Cut : params.etlChi2Cut;
        float const timeChi2Cut = layer == 0 ? params.btlTimeChi2Cut : params.etlTimeChi2Cut;
        if (bestHit >= 0 && bestEstimator < chi2Cut && bestTimeChi2 < timeChi2Cut) {
          records[irecord].hit() = bestHit;
          records[irecord].estimator() = bestEstimator;
          records[irecord].timeChi2() = bestTimeChi2;
          records[irecord].path() = bestPath;
          records[irecord].sigmaPath() = bestSigmaPath;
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
        float hitTime = 0.f, hitTimeError = kNoValue, gap = 0.f, sigmaGap = 0.f;
        float hitX = 0.f, hitY = 0.f, hitZ = 0.f;
        bool validTime = false;
        if (numHits == 1) {
          int const record = hasBtl ? itrack * kNumLayers : etlRecords[0];
          auto const hit = hits[records[record].hit()];
          hitTime = hit.time();
          hitTimeError = hit.timeError();
          gap = std::abs(records[record].path());
          sigmaGap = records[record].sigmaPath();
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
          sigmaGap = records[etlRecords[0]].sigmaPath();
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

        TofInput tofInput = tofInputOf(track, gap);
        if (params.pathErrorInSigmaTof)
          tofInput.sigmaGapPath = sigmaGap;
        float const tofPion = tofFor(tofInput, kPionHypothesis), tofKaon = tofFor(tofInput, kKaonHypothesis),
                    tofProton = tofFor(tofInput, kProtonHypothesis);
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
        result.sigmaTofPi() = sigmaTofFor(tofInput, kPionHypothesis);
        result.sigmaTofK() = sigmaTofFor(tofInput, kKaonHypothesis);
        result.sigmaTofP() = sigmaTofFor(tofInput, kProtonHypothesis);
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
                                                             MTDNavigationDevice const& navigation) {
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
                        navigation.const_view().rods(),
                        navigation.const_view().btlModules(),
                        navigation.const_view().etlFaces(),
                        navigation.const_view().etlSectors(),
                        navigation.const_view().etlSectorModules(),
                        navigation.const_view().etlModules(),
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
