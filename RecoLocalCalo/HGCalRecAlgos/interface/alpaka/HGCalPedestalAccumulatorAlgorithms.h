#ifndef RecoLocalCalo_HGCalRecAlgos_interface_alpaka_HGCalPedestalAccumulatorAlgorithms_h
#define RecoLocalCalo_HGCalRecAlgos_interface_alpaka_HGCalPedestalAccumulatorAlgorithms_h

// Alpaka imports
#include <alpaka/alpaka.hpp>
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

// Host & devide HGCal RecHit data formats
#include "DataFormats/HGCalDigi/interface/alpaka/HGCalDigiDevice.h"
#include "DataFormats/HGCalDigi/interface/alpaka/HGCalECONDPacketInfoDevice.h"
#include "CondFormats/HGCalObjects/interface/alpaka/HGCalMappingParameterDevice.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using namespace hgcal;
  using namespace hgcaldigi;

  class HGCalPedestalAccumulatorAlgorithms {
  public:
    HGCalPedestalAccumulatorAlgorithms(int n_blocks, int n_threads) : n_blocks_(n_blocks), n_threads_(n_threads) {}

    /**
     @short steer event-by-event pedestal accumulation
     */
    void munch(Queue&,
               HGCalDigiDevice const&,
               HGCalECONDPacketInfoDevice const&,
               hgcal::HGCalDenseIndexInfoDevice const&,
               HGCalPedestalAccumulatorsDevice&,
               HGCalCMAccumulatorsDevice&) const;

    /**
    @short steer device-side end-of-run moment finalization
     */
    void finalize(Queue&,
                  HGCalPedestalAccumulatorsDevice const&,
                  HGCalCMAccumulatorsDevice const&,
                  HGCalPedestalsDevice&,
                  HGCalCMPedestalsDevice&) const;

  private:
    int n_blocks_;
    int n_threads_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#endif  // RecoLocalCalo_HGCalRecAlgos_interface_alpaka_HGCalPedestalAccumulatorAlgorithms_h
