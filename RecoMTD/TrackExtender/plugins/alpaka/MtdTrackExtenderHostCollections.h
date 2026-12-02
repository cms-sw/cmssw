#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderHostCollections_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderHostCollections_h

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "MtdTrackExtenderInputSoA.h"

namespace mtdtrackextender {

  // inputs, filled by MtdTrackExtenderInputPacker
  using TrackInHost = PortableHostCollection<MtdTrackInSoA>;
  using HitInHost = PortableHostCollection<MtdHitInSoA>;
  using CellHost = PortableHostCollection<MtdCellSoA>;
  using PlaneHost = PortableHostCollection<MtdPlaneSoA>;

}  // namespace mtdtrackextender

#endif
