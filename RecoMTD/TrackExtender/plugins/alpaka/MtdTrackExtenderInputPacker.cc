#include <algorithm>
#include <array>
#include <cmath>

#include "DataFormats/ForwardDetId/interface/ETLDetId.h"
#include "DataFormats/ForwardDetId/interface/MTDDetId.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "TrackingTools/DetLayers/interface/BarrelDetLayer.h"
#include "TrackingTools/DetLayers/interface/DetRod.h"
#include "TrackingTools/DetLayers/interface/PhiBorderFinder.h"

#include "MtdTrackExtenderCellGrid.h"
#include "MtdTrackExtenderInputPacker.h"
#include "MtdTrackExtenderMath.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender {

  using ::mtdtrackextender::CellGrid;
  using ::mtdtrackextender::kFirstPositiveEtlLayer;
  using ::mtdtrackextender::kNumLayers;
  using ::mtdtrackextender::kNumTrackParameters;
  using ::mtdtrackextender::Vector15f;

  namespace {
    // reference z of an ETL disc without hits in the event (cm), with the sign of its side
    constexpr float kDefaultEtlDiscZ = 300.f;
  }  // namespace

  MtdTrackExtenderInputPacker::MtdTrackExtenderInputPacker(MatchParams const& cuts) : params_(cuts) {}

  void MtdTrackExtenderInputPacker::setBtlNavigation(MTDDetLayerGeometry const& layers) {
    auto const* btlLayer = static_cast<BarrelDetLayer const*>(layers.allBTLLayers().front());
    auto const& rods = btlLayer->components();
    int32_t const numRods = rods.size();
    int32_t numModules = 0;
    for (auto const* rod : rods)
      numModules += rod->basicComponents().size();
    btlRods_.emplace(cms::alpakatools::host(), numRods);
    btlModules_.emplace(cms::alpakatools::host(), numModules);
    btlModuleIndex_.clear();
    auto fillPlane = [](auto& view, int32_t index, Surface const& surface) {
      auto row = view[index];
      auto const& position = surface.position();
      auto const& rotation = surface.rotation();
      row.px() = position.x();
      row.py() = position.y();
      row.pz() = position.z();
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
    };
    auto rodView = btlRods_->view();
    auto moduleView = btlModules_->view();
    int32_t imodule = 0;
    for (int32_t irod = 0; irod < numRods; ++irod) {
      fillPlane(rodView, irod, rods[irod]->surface());
      auto rodRow = rodView[irod];
      auto const dets = rods[irod]->basicComponents();
      rodRow.first() = imodule;
      rodRow.count() = dets.size();
      for (auto const* det : dets) {
        fillPlane(moduleView, imodule, det->surface());
        auto moduleRow = moduleView[imodule];
        moduleRow.first() = irod;
        moduleRow.count() = 0;
        moduleRow.border() = 0.f;
        btlModuleIndex_[det->geographicalId().rawId()] = imodule;
        ++imodule;
      }
    }
    auto const& cylinder = btlLayer->specificSurface();
    params_.layerRef[0] = cylinder.radius();
    params_.btlHalfLength = 0.5f * cylinder.bounds().length();
    params_.btlHalfThickness = 0.5f * cylinder.bounds().thickness();
    params_.btlNumRods = numRods;
    params_.btlRodPhiStep = 2. * M_PI / numRods;
    params_.btlRodPhiOffset = rods.front()->position().phi() - 0.5 * params_.btlRodPhiStep;
    std::vector<DetRod const*> detRods;
    detRods.reserve(rods.size());
    for (auto const* rod : rods)
      detRods.push_back(static_cast<DetRod const*>(rod));
    PhiBorderFinder const borderFinder(detRods);
    params_.btlRodsOverlap = borderFinder.isPhiOverlapping();
    params_.btlRodsPeriodic = borderFinder.isPhiPeriodic();
    for (int32_t irod = 0; irod < numRods; ++irod)
      rodView[irod].border() = borderFinder.phiBorders()[irod];
  }

  void MtdTrackExtenderInputPacker::fillTracks(::reco::TrackCollection const& tracks,
                                               MagneticField const& field,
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
    }
  }

  int32_t MtdTrackExtenderInputPacker::prepareHits(MTDTrackingDetSetVector const& hits,
                                                   GlobalTrackingGeometry const& geometry) {
    refs_.clear();
    refs_.reserve(hits.dataSize());
    std::array<double, kNumLayers> sumRef{};
    std::array<int, kNumLayers> numRef{};
    for (int layer = 0; layer < kNumLayers; ++layer) {
      params_.layerSpread[layer] = 0.f;
      params_.maxHitErr[layer] = 0.f;
    }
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
      auto const& surfacePosition = det->surface().position();
      sumRef[layer] += layer == 0 ? std::hypot(surfacePosition.x(), surfacePosition.y()) : surfacePosition.z();
      numRef[layer] += 1;
      int btlCell = -1;
      if (layer == 0) {
        auto const found = btlModuleIndex_.find(id.rawId());
        if (found == btlModuleIndex_.end())
          continue;  // not part of the legacy navigation: the legacy can never find these hits
        btlCell = found->second;
      }
      for (auto const& hit : detSet) {
        auto const globalPosition = det->surface().toGlobal(hit.localPosition());
        refs_.push_back(
            {layer == 0 ? btlCell : CellGrid::cellOf(layer, globalPosition.x(), globalPosition.y(), globalPosition.z()),
             layer,
             det,
             &hit});
        auto const error = hit.localPositionError();
        params_.maxHitErr[layer] = std::max(params_.maxHitErr[layer], std::sqrt(std::max(error.xx(), error.yy())));
      }
    }
    for (int layer = 1; layer < kNumLayers; ++layer)
      params_.layerRef[layer] = numRef[layer] > 0
                                    ? sumRef[layer] / numRef[layer]
                                    : (layer < kFirstPositiveEtlLayer ? -kDefaultEtlDiscZ : kDefaultEtlDiscZ);
    for (auto const& ref : refs_) {
      auto const& surfacePosition = ref.det->surface().position();
      float const distance = ref.layer == 0 ? std::hypot(surfacePosition.x(), surfacePosition.y()) - params_.layerRef[0]
                                            : surfacePosition.z() - params_.layerRef[ref.layer];
      params_.layerSpread[ref.layer] = std::max(params_.layerSpread[ref.layer], std::abs(distance));
    }
    // stable sort by cell keeps the input order inside a cell: deterministic
    std::stable_sort(
        refs_.begin(), refs_.end(), [](HitRef const& first, HitRef const& second) { return first.cell < second.cell; });
    return refs_.size();
  }

  void MtdTrackExtenderInputPacker::fillHits(MTDTrackingDetSetVector const& hits,
                                             MtdHitInSoA::View out,
                                             MtdCellSoA::View cells) const {
    for (int32_t cell = 0; cell <= CellGrid::kNumCells; ++cell)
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
    for (int32_t cell = 0; cell < CellGrid::kNumCells; ++cell)
      cells[cell + 1].start() += cells[cell].start();
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender
