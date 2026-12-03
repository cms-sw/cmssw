#ifndef SimCalorimetry_EcalZeroSuppressionProducers_plugins_alpaka_EcalPhase2ZeroSuppressionAlgo_h
#define SimCalorimetry_EcalZeroSuppressionProducers_plugins_alpaka_EcalPhase2ZeroSuppressionAlgo_h

#include "CondFormats/EcalObjects/interface/alpaka/EcalBCPZeroSuppressionThresholdsDevice.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/EcalDigi/interface/alpaka/EcalDigiPhase2DeviceCollection.h"
#include "DataFormats/EcalDigi/interface/alpaka/EcalEBPhase2TrigPrimDigiDeviceCollection.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal {

  void zeroSuppressor(EcalDigiPhase2DeviceCollection const &inDigis,
                      edm::Handle<EcalEBPhase2TrigPrimDigiDeviceCollection> const &inTPDigisHandle,
                      EcalDigiPhase2DeviceCollection &outDigis,
                      EcalDigiPhase2DeviceCollection &suppressedDigis,
                      EcalBCPZeroSuppressionThresholdsDevice const &zsThrDev,
                      bool useTPs,
                      Queue &queue);

}  //namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal

#endif  // RSimCalorimetry_EcalZeroSuppressionProducers_plugins_alpaka_EcalPhase2ZeroSuppressionAlgo_h
