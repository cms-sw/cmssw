#ifndef DataFormats_MtdTrackExtenderSoA_interface_alpaka_MtdTrackExtenderDeviceCollection_h
#define DataFormats_MtdTrackExtenderSoA_interface_alpaka_MtdTrackExtenderDeviceCollection_h

#include "DataFormats/MtdTrackExtenderSoA/interface/MtdTrackExtenderHostCollection.h"
#include "DataFormats/MtdTrackExtenderSoA/interface/MtdTrackExtenderSoA.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::reco {
  using ::reco::MtdTrackExtenderHostCollection;

  using MtdTrackExtenderDeviceCollection = PortableCollection<::reco::MtdTrackExtenderSoA>;

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::reco

#endif  // DataFormats_MtdTrackExtenderSoA_interface_alpaka_MtdTrackExtenderDeviceCollection_h
