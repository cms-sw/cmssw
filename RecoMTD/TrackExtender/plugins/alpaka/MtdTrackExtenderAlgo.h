#ifndef RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderAlgo_h
#define RecoMTD_TrackExtender_plugins_alpaka_MtdTrackExtenderAlgo_h

#include "DataFormats/MtdTrackExtenderSoA/interface/alpaka/MtdTrackExtenderDeviceCollection.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "MtdTrackExtenderHostCollections.h"
#include "MtdTrackExtenderInputSoA.h"
#include "MtdTrackExtenderMatchParams.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender {

  using TrackInDevice = PortableCollection<::mtdtrackextender::MtdTrackInSoA>;
  using HitInDevice = PortableCollection<::mtdtrackextender::MtdHitInSoA>;
  using CellDevice = PortableCollection<::mtdtrackextender::MtdCellSoA>;
  using RecordDevice = PortableCollection<::mtdtrackextender::MtdRecordSoA>;
  using PlaneDevice = PortableCollection<::mtdtrackextender::MtdPlaneSoA>;

  // The MTD track extension (TrackExtenderWithMTD without the refit) for all input tracks, on the device:
  //   MatchHitsKernel    one thread per (track, layer): best hit in that layer
  //   FinishTimingKernel one thread per track: combine the layers, path length, TOF, t0
  // The inputs and params come from MtdTrackExtenderInputPacker. Returns one row per input track, in the order
  // of the input tracks; asynchronous in the queue.
  reco::MtdTrackExtenderDeviceCollection runMtdTrackExtender(Queue& queue,
                                                             ::mtdtrackextender::MatchParams const& params,
                                                             TrackInDevice const& tracks,
                                                             HitInDevice const& hits,
                                                             CellDevice const& cells,
                                                             PlaneDevice const& btlRods,
                                                             PlaneDevice const& btlModules);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mtdtrackextender

#endif
