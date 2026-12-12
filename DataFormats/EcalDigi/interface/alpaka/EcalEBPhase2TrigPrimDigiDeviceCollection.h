#ifndef DataFormats_EcalDigi_interface_alpaka_EcalEBPhase2TrigPrimDigiDeviceCollection_h
#define DataFormats_EcalDigi_interface_alpaka_EcalEBPhase2TrigPrimDigiDeviceCollection_h

#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "DataFormats/EcalDigi/interface/EcalEBPhase2TrigPrimDigiHostCollection.h"
#include "DataFormats/EcalDigi/interface/EcalEBPhase2TriggerPrimitiveDigiSoA.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  // EcalEBPhase2TriggerPrimitiveDigiSoA in device global memory
  using EcalEBPhase2TrigPrimDigiDeviceCollection = PortableCollection<EcalEBPhase2TriggerPrimitiveDigiSoA>;

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

ASSERT_DEVICE_MATCHES_HOST_COLLECTION(EcalEBPhase2TrigPrimDigiDeviceCollection, EcalEBPhase2TrigPrimDigiHostCollection);

#endif
