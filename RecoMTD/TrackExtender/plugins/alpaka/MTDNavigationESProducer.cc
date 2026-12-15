// The MTD navigation tables of the portable MTD track extension (MTDNavigationHost), built from the MTD
// reconstruction geometry, so that the device kernels can follow the legacy navigation:
// - BTL: the layer cylinder and its rod bin finder (MTDTrayBarrelLayer, PhiBorderFinder), the rods (MTDDetTray)
//   and their modules;
// - ETL: per disc the double layer (MTDSectorForwardDoubleLayer), its front and back faces (MTDSectorForwardLayer),
//   their sectors (MTDDetSector) with their modules in order and the neighbours of each module in the sector
//   (MTDTopology::hshiftETL, vshiftETL), and the plane of every module;
// - the DetId lookup of all modules.
// The framework copies the tables to the device once per MTD reconstruction geometry.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "CondFormats/MTDObjects/interface/MTDNavigationHost.h"
#include "CondFormats/MTDObjects/interface/alpaka/MTDNavigationDevice.h"
#include "DataFormats/ForwardDetId/interface/ETLDetId.h"
#include "DataFormats/GeometrySurface/interface/DiskSectorBounds.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ModuleFactory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "RecoMTD/DetLayers/interface/MTDDetLayerGeometry.h"
#include "RecoMTD/DetLayers/interface/MTDDetSector.h"
#include "RecoMTD/DetLayers/interface/MTDSectorForwardDoubleLayer.h"
#include "RecoMTD/DetLayers/interface/MTDSectorForwardLayer.h"
#include "RecoMTD/Records/interface/MTDRecoGeometryRecord.h"
#include "TrackingTools/DetLayers/interface/BarrelDetLayer.h"
#include "TrackingTools/DetLayers/interface/DetRod.h"
#include "TrackingTools/DetLayers/interface/PhiBorderFinder.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class MTDNavigationESProducer : public ESProducer {
  public:
    explicit MTDNavigationESProducer(edm::ParameterSet const& config) : ESProducer(config) {
      auto collector = setWhatProduced(this);
      layersToken_ = collector.consumes();
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      descriptions.addWithDefaultLabel(desc);
    }

    std::optional<MTDNavigationHost> produce(MTDRecoGeometryRecord const& record) {
      auto const& layers = record.get(layersToken_);

      // ---- BTL sizes
      auto const* btlLayer = static_cast<BarrelDetLayer const*>(layers.allBTLLayers().front());
      auto const& rods = btlLayer->components();
      int32_t const numRods = rods.size();
      int32_t numBtlModules = 0;
      for (auto const* rod : rods)
        numBtlModules += rod->basicComponents().size();

      // ---- ETL: double layers by disc, the modules (by DetId), the sizes of the face/sector/module tables
      std::array<MTDSectorForwardDoubleLayer const*, kNumEtlDiscs> discs{};
      std::vector<GeomDet const*> etlModules;
      std::unordered_map<uint32_t, int32_t> etlIndex;
      int32_t numSectors = 0, numSectorModules = 0;
      for (auto const* etlLayer : layers.allETLLayers()) {
        auto const* doubleLayer = static_cast<MTDSectorForwardDoubleLayer const*>(etlLayer);
        ETLDetId const firstId(etlLayer->basicComponents().front()->geographicalId());
        discs[(firstId.zside() > 0 ? kNumDiscsPerSide : 0) + firstId.nDisc() - 1] = doubleLayer;
        for (auto const* det : etlLayer->basicComponents()) {
          etlIndex.emplace(det->geographicalId().rawId(), etlModules.size());
          etlModules.push_back(det);
        }
        for (auto const* face : {doubleLayer->frontLayer(), doubleLayer->backLayer()})
          for (auto const* sector : face->sectors()) {
            ++numSectors;
            numSectorModules += sector->basicComponents().size();
          }
      }
      int32_t const numEtlModules = etlModules.size();

      MTDNavigationHost product(cms::alpakatools::host(),
                                kNumBtlLayerRows,
                                numRods,
                                numBtlModules,
                                kNumEtlDiscs,
                                kNumEtlDiscs * kNumFacesPerDisc,
                                numSectors,
                                numSectorModules,
                                numEtlModules,
                                numBtlModules + numEtlModules);
      auto view = product.view();

      // ---- BTL rods and modules
      auto rodView = view.rods();
      auto moduleView = view.btlModules();
      auto lookupView = view.lookup();
      int32_t imodule = 0;
      for (int32_t irod = 0; irod < numRods; ++irod) {
        auto rodRow = rodView[irod];
        fillPlane(rodRow, rods[irod]->surface());
        auto const dets = rods[irod]->basicComponents();
        rodRow.first() = imodule;
        rodRow.count() = dets.size();
        for (auto const* det : dets) {
          auto moduleRow = moduleView[imodule];
          fillPlane(moduleRow, det->surface());
          moduleRow.first() = irod;
          moduleRow.count() = 0;
          moduleRow.border() = 0.f;
          lookupView[imodule].detId() = det->geographicalId().rawId();
          lookupView[imodule].module() = imodule;
          ++imodule;
        }
      }
      auto layerRow = view.btlLayer()[0];
      auto const& cylinder = btlLayer->specificSurface();
      layerRow.radius() = cylinder.radius();
      layerRow.halfLength() = 0.5f * cylinder.bounds().length();
      layerRow.halfThickness() = 0.5f * cylinder.bounds().thickness();
      float const rodPhiStep = 2. * M_PI / numRods;
      layerRow.rodPhiStep() = rodPhiStep;
      layerRow.rodPhiOffset() = rods.front()->position().phi() - 0.5 * rodPhiStep;
      std::vector<DetRod const*> detRods;
      detRods.reserve(rods.size());
      for (auto const* rod : rods)
        detRods.push_back(static_cast<DetRod const*>(rod));
      PhiBorderFinder const borderFinder(detRods);
      layerRow.rodsOverlap() = borderFinder.isPhiOverlapping();
      layerRow.rodsPeriodic() = borderFinder.isPhiPeriodic();
      for (int32_t irod = 0; irod < numRods; ++irod)
        rodView[irod].border() = borderFinder.phiBorders()[irod];

      // ---- ETL modules: planes and lookup
      auto etlModuleView = view.etlModules();
      for (int32_t j = 0; j < numEtlModules; ++j) {
        auto row = etlModuleView[j];
        fillPlane(row, etlModules[j]->surface());
        row.first() = row.count() = 0;
        row.border() = 0.f;
        lookupView[numBtlModules + j].detId() = etlModules[j]->geographicalId().rawId();
        lookupView[numBtlModules + j].module() = numBtlModules + j;
      }

      // ---- ETL discs, faces, sectors and the modules of each sector with their neighbours
      auto discView = view.etlDiscs();
      auto faceView = view.etlFaces();
      auto sectorView = view.etlSectors();
      auto sectorModuleView = view.etlSectorModules();
      int32_t isector = 0, isectorModule = 0;
      for (int disc = 0; disc < kNumEtlDiscs; ++disc) {
        auto const* doubleLayer = discs[disc];
        discView[disc].frontZ() = doubleLayer->frontLayer()->specificSurface().position().z();
        discView[disc].rMin() = doubleLayer->specificSurface().innerRadius();
        discView[disc].rMax() = doubleLayer->specificSurface().outerRadius();
        discView[disc].halfThickness() = 0.5f * doubleLayer->surface().bounds().thickness();
        std::array<MTDSectorForwardLayer const*, kNumFacesPerDisc> const faces = {doubleLayer->frontLayer(),
                                                                                  doubleLayer->backLayer()};
        for (int iface = 0; iface < kNumFacesPerDisc; ++iface) {
          auto const* face = faces[iface];
          auto faceRow = faceView[disc * kNumFacesPerDisc + iface];
          faceRow.z() = face->specificSurface().position().z();
          faceRow.rMin() = face->specificSurface().innerRadius();
          faceRow.rMax() = face->specificSurface().outerRadius();
          faceRow.halfThickness() = 0.5f * face->specificSurface().bounds().thickness();
          faceRow.firstSector() = isector;
          faceRow.numSectors() = face->sectors().size();
          for (auto const* sector : face->sectors()) {
            auto sectorRow = sectorView[isector++];
            auto const& surface = sector->specificSurface();
            auto const& bounds = static_cast<DiskSectorBounds const&>(surface.bounds());
            auto const& position = surface.position();
            auto const& rotation = surface.rotation();
            sectorRow.px() = position.x();
            sectorRow.py() = position.y();
            sectorRow.pz() = position.z();
            sectorRow.axX() = rotation.xx();
            sectorRow.axY() = rotation.xy();
            sectorRow.axZ() = rotation.xz();
            sectorRow.ayX() = rotation.yx();
            sectorRow.ayY() = rotation.yy();
            sectorRow.ayZ() = rotation.yz();
            sectorRow.rMin() = bounds.innerRadius();
            sectorRow.rMax() = bounds.outerRadius();
            sectorRow.phiHalfExtension() = bounds.phiHalfExtension();
            sectorRow.offset() = bounds.innerRadius() + 0.5f * (bounds.outerRadius() - bounds.innerRadius());
            sectorRow.halfThickness() = 0.5f * bounds.thickness();
            auto const& dets = sector->basicComponents();
            int32_t const numDets = dets.size();
            sectorRow.firstModule() = isectorModule;
            sectorRow.numModules() = numDets;
            auto valid = [numDets](size_t index) {
              return index < static_cast<size_t>(numDets) ? static_cast<int32_t>(index) : kNone;
            };
            // local y of the module centres in the sector plane, sorted (stable: equal values keep the sector order)
            std::vector<std::pair<float, int32_t>> byY(numDets);
            for (int32_t k = 0; k < numDets; ++k)
              byY[k] = {static_cast<float>(surface.toLocal(dets[k]->position()).y()), k};
            std::stable_sort(
                byY.begin(), byY.end(), [](auto const& lhs, auto const& rhs) { return lhs.first < rhs.first; });
            for (int32_t k = 0; k < numDets; ++k) {
              sectorModuleView[isectorModule + k].sortedY() = byY[k].first;
              sectorModuleView[isectorModule + k].sortedByY() = byY[k].second;
            }
            for (auto const* det : dets) {
              uint32_t const detId = det->geographicalId().rawId();
              auto row = sectorModuleView[isectorModule++];
              int32_t const j = etlIndex.at(detId);
              row.cell() = numBtlModules + j;
              row.etlModule() = j;
              row.left() = valid(sector->hshift(detId, -1));
              row.right() = valid(sector->hshift(detId, +1));
              size_t closest = 0;
              row.down() = valid(sector->vshift(detId, -1, closest));
              row.downClosest() = valid(closest);
              row.up() = valid(sector->vshift(detId, +1, closest));
              row.upClosest() = valid(closest);
            }
          }
        }
      }

      // ---- the lookup sorted by DetId
      int32_t const numModulesAll = numBtlModules + numEtlModules;
      std::vector<std::pair<uint32_t, int32_t>> sorted(numModulesAll);
      for (int32_t i = 0; i < numModulesAll; ++i)
        sorted[i] = {lookupView[i].detId(), lookupView[i].module()};
      std::sort(sorted.begin(), sorted.end());
      for (int32_t i = 0; i < numModulesAll; ++i) {
        lookupView[i].detId() = sorted[i].first;
        lookupView[i].module() = sorted[i].second;
      }
      return product;
    }

  private:
    static constexpr int32_t kNumBtlLayerRows = 1;
    static constexpr int kNumEtlDiscs = 4;
    static constexpr int kNumDiscsPerSide = 2;
    static constexpr int kNumFacesPerDisc = 2;
    static constexpr int32_t kNone = -1;

    template <typename Row>
    static void fillPlane(Row& row, Surface const& surface) {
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
    }

    edm::ESGetToken<MTDDetLayerGeometry, MTDRecoGeometryRecord> layersToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_EVENTSETUP_ALPAKA_MODULE(MTDNavigationESProducer);
