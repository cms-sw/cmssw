#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderInputPacker_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderInputPacker_h

// Host side of the MTD track extension: fills the input tables of runMtdTrackExtender() from the event and the
// event setup, and the parameters passed to the kernels.
//
// One packer per event, made from the MTDHitMatcher cuts and the MTD navigation tables (MTDNavigationHost, from
// MTDNavigationESProducer): fillTracks() (one row per input track, in the input order, with the tracker part of the
// path and of the time of flight summed over the hit states of the track fit), then prepareHits() (sorts the hits
// into the search cells, returns their number) and fillHits(). params() then holds the cuts, the
// navigation parameters and the per-layer numbers of the event.

#include <cstdint>
#include <vector>

#include "CondFormats/MTDObjects/interface/MTDNavigationHost.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerRecHit2D/interface/MTDTrackingRecHit.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/CommonTopologies/interface/GlobalTrackingGeometry.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "MagneticField/Engine/interface/MagneticField.h"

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
  using ::mtdtrackextender::TrackInHost;

  class MtdTrackExtenderInputPacker {
  public:
    // cuts: the MTDHitMatcher cuts (the other members of MatchParams are filled by the packer)
    MtdTrackExtenderInputPacker(MatchParams const& cuts, MTDNavigationHost const& navigation);

    // geometry: the hit states of the fit are on tracker modules
    void fillTracks(::reco::TrackCollection const& tracks,
                    MagneticField const& field,
                    GlobalTrackingGeometry const& geometry,
                    MtdTrackInSoA::View out) const;

    int32_t prepareHits(MTDTrackingDetSetVector const& hits, GlobalTrackingGeometry const& geometry);
    // number of cells of the hit table (CellGrid): one per BTL and ETL module of the navigation
    int32_t numCells() const;
    // call after prepareHits() with the same hits; cells has numCells() + 1 rows
    void fillHits(MTDTrackingDetSetVector const& hits, MtdHitInSoA::View out, MtdCellSoA::View cells) const;

    MatchParams const& params() const { return params_; }

  private:
    struct HitRef {
      int cell;
      int layer;
      GeomDet const* det;
      MTDTrackingRecHit const* hit;
    };

    static constexpr int32_t kNoModule = -1;
    // index of a module in the navigation tables (the cell of its hits), kNoModule if it is not in the navigation
    int32_t moduleOf(uint32_t detId) const;

    MatchParams params_;
    MTDNavigationHost::ConstView navigation_;
    std::vector<HitRef> refs_;  // hits of the event, sorted by cell
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender

#endif
