#ifndef CondFormats_HcalObjects_interface_alpaka_HcalPulseShapesPortableDevice_h
#define CondFormats_HcalObjects_interface_alpaka_HcalPulseShapesPortableDevice_h

#include "CondFormats/HcalObjects/interface/HcalRecoParamWithPulseShapeSoA.h"
#include "CondFormats/HcalObjects/interface/HcalPulseShapesHost.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  namespace hcal {
    using ::hcal::HcalPulseShapesHost;
    using HcalPulseShapesPortableDevice = PortableCollection<::hcal::HcalPulseShapeSoA>;
  }  // namespace hcal

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

ASSERT_DEVICE_MATCHES_HOST_COLLECTION(hcal::HcalPulseShapesPortableDevice, hcal::HcalPulseShapesHost);

#endif
