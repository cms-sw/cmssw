#include <algorithm>
#include <array>
#include <cmath>

#include "DataFormats/ForwardDetId/interface/ETLDetId.h"
#include "DataFormats/ForwardDetId/interface/MTDDetId.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackExtra.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"

#include "MtdTrackExtenderCellGrid.h"
#include "MtdTrackExtenderInputPacker.h"
#include "MtdTrackExtenderMath.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender {

  using ::mtdtrackextender::CellGrid;
  using ::mtdtrackextender::kFirstPositiveEtlLayer;
  using ::mtdtrackextender::kInverseSpeedOfLight;
  using ::mtdtrackextender::kNumLayers;
  using ::mtdtrackextender::kNumMassHypotheses;
  using ::mtdtrackextender::kNumTrackParameters;
  using ::mtdtrackextender::Vector15f;
  using ::mtdtrackextender::Vector3;

  namespace {
    struct TrackerPart {
      float path;                                          // cm
      std::array<float, kNumMassHypotheses> timeOfFlight;  // ns
    };

    // Tracker part of the path and of the time of flight, from the point of closest approach to the outermost hit.
    // As the legacy module does along the stored Trajectory, the path is summed over the steps between the hit states
    // of the fit (TrackExtra::trajParams: the smoothed state at every hit, valid or not, sorted along the momentum),
    // here with helix steps instead of the propagator; each step's time of flight uses the average 1/beta of its two
    // ends. Falls back to the end points (PCA and outermost state) when the hit states are not available.
    TrackerPart trackerPartOf(::reco::Track const& track,
                              MagneticField const& field,
                              GlobalTrackingGeometry const& geometry) {
      auto const& extra = *track.extra();
      auto const& states = extra.trajParams();
      Vector3 previousPosition{track.vx(), track.vy(), track.vz()};
      double previousPt = track.pt(), previousP2 = track.p() * track.p();
      double path = 0.;
      std::array<double, kNumMassHypotheses> inverseBetaPath{};  // sum of step * 1/beta
      int numSteps = 0;
      if (extra.recHitsOk() && states.size() == extra.recHitsSize()) {
        for (unsigned int ihit = 0; ihit < states.size(); ++ihit) {
          DetId const id = track.recHit(ihit)->geographicalId();
          if (id.det() != DetId::Tracker)
            continue;  // no module (e.g. an invalid hit without a DetId)
          GeomDet const* det = geometry.idToDet(id);
          if (det == nullptr)
            continue;
          auto const& surface = det->surface();
          auto const position = surface.toGlobal(states[ihit].position());
          auto const momentum = surface.toGlobal(states[ihit].momentum());
          Vector3 const current{position.x(), position.y(), position.z()};
          double const currentPt = momentum.perp(), currentP2 = momentum.mag2();
          GlobalPoint const middle(0.5 * (previousPosition.x + current.x),
                                   0.5 * (previousPosition.y + current.y),
                                   0.5 * (previousPosition.z + current.z));
          double const step = ::mtdtrackextender::helixStepLength(
              previousPosition, current, previousPt, currentPt, field.inTesla(middle).z());
          path += step;
          for (int hypothesis = 0; hypothesis < kNumMassHypotheses; ++hypothesis) {
            double const mass = ::mtdtrackextender::massOf(hypothesis);
            inverseBetaPath[hypothesis] += step * 0.5 *
                                           (::mtdtrackextender::inverseBetaOf(previousP2, mass) +
                                            ::mtdtrackextender::inverseBetaOf(currentP2, mass));
          }
          previousPosition = current;
          previousPt = currentPt;
          previousP2 = currentP2;
          ++numSteps;
        }
      }
      TrackerPart result;
      if (numSteps > 0) {
        result.path = path;
        for (int hypothesis = 0; hypothesis < kNumMassHypotheses; ++hypothesis)
          result.timeOfFlight[hypothesis] = inverseBetaPath[hypothesis] * kInverseSpeedOfLight;
        return result;
      }
      auto const& outerPosition = track.outerPosition();
      auto const& outerMomentum = track.outerMomentum();
      float const bz = field.inTesla(GlobalPoint(outerPosition.x(), outerPosition.y(), outerPosition.z())).z();
      result.path = ::mtdtrackextender::trackerPath(track.vx(),
                                                    track.vy(),
                                                    track.vz(),
                                                    track.pt(),
                                                    track.pz() / track.p(),
                                                    Vector3{outerPosition.x(), outerPosition.y(), outerPosition.z()},
                                                    Vector3{outerMomentum.x(), outerMomentum.y(), outerMomentum.z()},
                                                    bz);
      for (int hypothesis = 0; hypothesis < kNumMassHypotheses; ++hypothesis)
        result.timeOfFlight[hypothesis] = ::mtdtrackextender::endPointTrackerTof(
            result.path, track.p() * track.p(), outerMomentum.mag2(), ::mtdtrackextender::massOf(hypothesis));
      return result;
    }
  }  // namespace

  MtdTrackExtenderInputPacker::MtdTrackExtenderInputPacker(MatchParams const& cuts, MTDNavigationHost const& navigation)
      : params_(cuts), navigation_(navigation.const_view()) {
    auto const layer = navigation_.btlLayer()[0];
    params_.btlRadius = layer.radius();
    params_.btlHalfLength = layer.halfLength();
    params_.btlHalfThickness = layer.halfThickness();
    params_.btlNumRods = navigation_.rods().metadata().size();
    params_.btlRodPhiStep = layer.rodPhiStep();
    params_.btlRodPhiOffset = layer.rodPhiOffset();
    params_.btlRodsOverlap = layer.rodsOverlap();
    params_.btlRodsPeriodic = layer.rodsPeriodic();
    // ETL discs (MTDSectorForwardDoubleLayer)
    params_.discFrontZ[0] = params_.discRMin[0] = params_.discRMax[0] = params_.discHalfThickness[0] = 0.f;
    for (int disc = 0; disc < kNumLayers - 1; ++disc) {
      params_.discFrontZ[disc + 1] = navigation_.etlDiscs()[disc].frontZ();
      params_.discRMin[disc + 1] = navigation_.etlDiscs()[disc].rMin();
      params_.discRMax[disc + 1] = navigation_.etlDiscs()[disc].rMax();
      params_.discHalfThickness[disc + 1] = navigation_.etlDiscs()[disc].halfThickness();
    }
  }

  int32_t MtdTrackExtenderInputPacker::moduleOf(uint32_t detId) const {
    auto const lookup = navigation_.lookup();
    int32_t low = 0, high = lookup.metadata().size();
    while (low < high) {
      int32_t const middle = (low + high) / 2;
      if (lookup[middle].detId() < detId)
        low = middle + 1;
      else
        high = middle;
    }
    return (low < lookup.metadata().size() && lookup[low].detId() == detId) ? lookup[low].module() : kNoModule;
  }

  void MtdTrackExtenderInputPacker::fillTracks(::reco::TrackCollection const& tracks,
                                               MagneticField const& field,
                                               GlobalTrackingGeometry const& geometry,
                                               MtdTrackInSoA::View out) const {
    int32_t const numTracks = tracks.size();
    for (int32_t itrack = 0; itrack < numTracks; ++itrack) {
      auto const& track = tracks[itrack];
      auto row = out[itrack];
      row.valid() = track.extra().isAvailable();
      row.charge() = track.charge();
      row.x0() = track.vx();
      row.y0() = track.vy();
      row.z0() = track.vz();
      row.ptPca() = track.pt();
      row.pPca() = track.p();
      row.cosThetaPca() = track.pz() / track.p();
      row.sigmaPPca() =
          std::sqrt(track.covariance(::reco::TrackBase::i_qoverp, ::reco::TrackBase::i_qoverp)) * track.p() * track.p();
      if (!row.valid()) {
        row.bz() = 0.f;
        row.outX() = row.outY() = row.outZ() = 0.f;
        row.outPx() = row.outPy() = row.outPz() = 0.f;
        row.outCov() = Vector15f::Zero();
        row.trackerPath() = 0.f;
        row.trackerTofPi() = row.trackerTofK() = row.trackerTofP() = 0.f;
        continue;
      }
      auto const& outerPosition = track.outerPosition();
      auto const& outerMomentum = track.outerMomentum();
      row.outX() = outerPosition.x();
      row.outY() = outerPosition.y();
      row.outZ() = outerPosition.z();
      row.outPx() = outerMomentum.x();
      row.outPy() = outerMomentum.y();
      row.outPz() = outerMomentum.z();
      row.bz() = field.inTesla(GlobalPoint(outerPosition.x(), outerPosition.y(), outerPosition.z())).z();
      auto const& outerCovariance = track.extra()->outerStateCovariance();
      Vector15f lowerTriangle;
      int element = 0;
      for (int i = 0; i < kNumTrackParameters; ++i)
        for (int j = 0; j <= i; ++j)
          lowerTriangle(element++) = outerCovariance(i, j);
      row.outCov() = lowerTriangle;
      TrackerPart const trackerPart = trackerPartOf(track, field, geometry);
      row.trackerPath() = trackerPart.path;
      row.trackerTofPi() = trackerPart.timeOfFlight[::mtdtrackextender::kPionHypothesis];
      row.trackerTofK() = trackerPart.timeOfFlight[::mtdtrackextender::kKaonHypothesis];
      row.trackerTofP() = trackerPart.timeOfFlight[::mtdtrackextender::kProtonHypothesis];
    }
  }

  int32_t MtdTrackExtenderInputPacker::prepareHits(MTDTrackingDetSetVector const& hits,
                                                   GlobalTrackingGeometry const& geometry) {
    refs_.clear();
    refs_.reserve(hits.dataSize());
    for (auto const& detSet : hits) {
      DetId const id(detSet.detId());
      GeomDet const* det = geometry.idToDet(id);
      if (det == nullptr)
        continue;
      MTDDetId const mtdId(id);
      int layer = 0;
      if (mtdId.mtdSubDetector() == MTDDetId::ETL) {
        ETLDetId const etlId(id);
        layer = (etlId.zside() > 0 ? kFirstPositiveEtlLayer : 1) + (etlId.nDisc() - 1);
      }
      int32_t const module = moduleOf(id.rawId());
      if (module == kNoModule)
        continue;  // not part of the navigation: the legacy can never find these hits
      for (auto const& hit : detSet)
        refs_.push_back({module, layer, det, &hit});
    }
    // stable sort by cell keeps the input order inside a cell: deterministic
    std::stable_sort(
        refs_.begin(), refs_.end(), [](HitRef const& first, HitRef const& second) { return first.cell < second.cell; });
    return refs_.size();
  }

  int32_t MtdTrackExtenderInputPacker::numCells() const {
    return CellGrid::numCells(navigation_.btlModules().metadata().size(), navigation_.etlModules().metadata().size());
  }

  void MtdTrackExtenderInputPacker::fillHits(MTDTrackingDetSetVector const& hits,
                                             MtdHitInSoA::View out,
                                             MtdCellSoA::View cells) const {
    int32_t const numCells = this->numCells();
    for (int32_t cell = 0; cell <= numCells; ++cell)
      cells[cell].start() = 0;
    int32_t const numHits = refs_.size();
    for (int32_t ihit = 0; ihit < numHits; ++ihit) {
      auto const& ref = refs_[ihit];
      auto const& surface = ref.det->surface();
      auto const& rotation = surface.rotation();
      auto const& surfacePosition = surface.position();
      auto const& hit = *ref.hit;
      auto const localPosition = hit.localPosition();
      auto const localError = hit.localPositionError();
      auto const globalPosition = surface.toGlobal(localPosition);
      auto row = out[ihit];
      row.layer() = ref.layer;
      row.detId() = hit.geographicalId().rawId();
      row.orig() = static_cast<int32_t>(ref.hit - hits.data().data());
      row.planeX() = surfacePosition.x();
      row.planeY() = surfacePosition.y();
      row.planeZ() = surfacePosition.z();
      row.axX() = rotation.xx();
      row.axY() = rotation.xy();
      row.axZ() = rotation.xz();
      row.ayX() = rotation.yx();
      row.ayY() = rotation.yy();
      row.ayZ() = rotation.yz();
      row.nX() = rotation.zx();
      row.nY() = rotation.zy();
      row.nZ() = rotation.zz();
      row.halfX() = 0.5f * surface.bounds().width();
      row.halfY() = 0.5f * surface.bounds().length();
      row.lx() = localPosition.x();
      row.ly() = localPosition.y();
      row.exx() = localError.xx();
      row.exy() = localError.xy();
      row.eyy() = localError.yy();
      row.time() = hit.time();
      row.timeError() = hit.timeError();
      row.gx() = globalPosition.x();
      row.gy() = globalPosition.y();
      row.gz() = globalPosition.z();
      cells[ref.cell + 1].start() += 1;
    }
    for (int32_t cell = 0; cell < numCells; ++cell)
      cells[cell + 1].start() += cells[cell].start();
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender
