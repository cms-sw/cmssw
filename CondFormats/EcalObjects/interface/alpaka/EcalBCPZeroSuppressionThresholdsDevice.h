#ifndef CondFormats_EcalObjects_interface_alpaka_EcalBCPZeroSuppressionThresholdsDevice_h
#define CondFormats_EcalObjects_interface_alpaka_EcalBCPZeroSuppressionThresholdsDevice_h

#include "CondFormats/EcalObjects/interface/EcalBCPZeroSuppressionThresholdsHost.h"
#include "CondFormats/EcalObjects/interface/EcalBCPZeroSuppressionThresholdsSoA.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using ::EcalBCPZeroSuppressionThresholdsHost;
  using EcalBCPZeroSuppressionThresholdsDevice = PortableCollection<EcalBCPZeroSuppressionThresholdsSoA>;

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#endif
