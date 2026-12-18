#ifndef CondFormats_MTDObjects_interface_alpaka_MTDNavigationDevice_h
#define CondFormats_MTDObjects_interface_alpaka_MTDNavigationDevice_h

#include "CondFormats/MTDObjects/interface/MTDNavigationHost.h"
#include "CondFormats/MTDObjects/interface/MTDNavigationSoA.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using ::MTDNavigationHost;
  using MTDNavigationDevice = PortableCollection<MTDNavigationSoA>;

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

// check that the portable device collection for the host device is the same as the portable host collection
ASSERT_DEVICE_MATCHES_HOST_COLLECTION(MTDNavigationDevice, MTDNavigationHost);

#endif
