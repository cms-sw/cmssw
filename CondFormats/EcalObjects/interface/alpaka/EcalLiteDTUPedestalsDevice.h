#ifndef CondFormats_EcalObjects_interface_alpaka_EcalLiteDTUPedestalsDevice_h
#define CondFormats_EcalObjects_interface_alpaka_EcalLiteDTUPedestalsDevice_h

#include "CondFormats/EcalObjects/interface/EcalLiteDTUPedestalsHost.h"
#include "CondFormats/EcalObjects/interface/EcalLiteDTUPedestalsSoA.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using ::EcalLiteDTUPedestalsHost;
  using EcalLiteDTUPedestalsDevice = PortableCollection<EcalLiteDTUPedestalsSoA>;

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#endif
