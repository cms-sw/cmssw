#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderInputPacker_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderInputPacker_h

// Host side of the MTD track extension: fills the input tables of runMtdTrackExtender() from the event and the
// event setup, and the parameters passed to the kernels.
//
// Per MTD reconstruction geometry: setBtlNavigation() builds the BTL tables of the legacy navigation
// (MTDTrayBarrelLayer: rods = rows of modules along z, sorted in phi; modules in rod order).
// Per event: fillTracks() (one row per input track, in the input order), then prepareHits() (sorts the hits into
// the search cells, returns their number) and fillHits(). params() then holds the cuts, the BTL navigation and the
// per-layer numbers of the event. Not thread safe: one packer per stream.

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerRecHit2D/interface/MTDTrackingRecHit.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/CommonTopologies/interface/GlobalTrackingGeometry.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "RecoMTD/DetLayers/interface/MTDDetLayerGeometry.h"

#include "MtdTrackExtenderHostCollections.h"
#include "MtdTrackExtenderInputSoA.h"
#include "MtdTrackExtenderMatchParams.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender {

  using ::mtdtrackextender::CellHost;
  using ::mtdtrackextender::HitInHost;
  using ::mtdtrackextender::MatchParams;
  using ::mtdtrackextender::MtdCellSoA;
  using ::mtdtrackextender::MtdHitInSoA;
  using ::mtdtrackextender::MtdTrackInSoA;
  using ::mtdtrackextender::PlaneHost;
  using ::mtdtrackextender::TrackInHost;

  class MtdTrackExtenderInputPacker {
  public:
    // cuts: the MTDHitMatcher cuts (the other members of MatchParams are filled by the packer)
    explicit MtdTrackExtenderInputPacker(MatchParams const& cuts);

    void setBtlNavigation(MTDDetLayerGeometry const& layers);
    PlaneHost const& btlRods() const { return *btlRods_; }
    PlaneHost const& btlModules() const { return *btlModules_; }

    void fillTracks(::reco::TrackCollection const& tracks, MagneticField const& field, MtdTrackInSoA::View out) const;

    int32_t prepareHits(MTDTrackingDetSetVector const& hits, GlobalTrackingGeometry const& geometry);
    // call after prepareHits() with the same hits; cells has CellGrid::kNumCells + 1 rows
    void fillHits(MTDTrackingDetSetVector const& hits, MtdHitInSoA::View out, MtdCellSoA::View cells) const;

    MatchParams const& params() const { return params_; }

  private:
    struct HitRef {
      int cell;
      int layer;
      GeomDet const* det;
      MTDTrackingRecHit const* hit;
    };

    MatchParams params_;
    std::optional<PlaneHost> btlRods_, btlModules_;
    std::unordered_map<uint32_t, int32_t> btlModuleIndex_;  // BTL module DetId -> row in btlModules
    std::vector<HitRef> refs_;                              // hits of the event, sorted by cell
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender

#endif
