#include <cstddef>

// CMSSW imports
#include "FWCore/MessageLogger/interface/MessageLogger.h"

// Alpaka imports
//#include <alpaka/alpaka.hpp>
#include "HeterogeneousCore/AlpakaInterface/interface/traits.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

// HGCal imports
#include "RecoLocalCalo/HGCalRecAlgos/interface/alpaka/HGCalPedestalAccumulatorAlgorithms.h"
#include "RecoLocalCalo/HGCalRecAlgos/interface/alpaka/HGCalPedestalAccumulatorKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using namespace cms::alpakatools;

  //
  void HGCalPedestalAccumulatorAlgorithms::munch(Queue& queue,
                                                 HGCalDigiDevice const& device_digis,
                                                 HGCalECONDPacketInfoDevice const& device_econdPackets,
                                                 HGCalDenseIndexInfoDevice const& index,
                                                 HGCalPedestalAccumulatorsDevice& device_pedAcc,
                                                 HGCalCMAccumulatorsDevice& device_cmAcc) const {
    uint32_t items = n_threads_;

    //common mode
    uint32_t groups = divide_up_by(device_econdPackets.view().metadata().size(), items);
    auto grid = make_workdiv<Acc1D>(groups, items);
    alpaka::exec<Acc1D>(queue,
                        grid,
                        HGCalPedestalAccumulatorKernel_munch_commonmode{},
                        device_cmAcc.view(),
                        device_econdPackets.const_view());

    //channel pedestals
    uint32_t ped_groups = divide_up_by(device_digis.view().metadata().size(), items);
    auto ped_grid = make_workdiv<Acc1D>(ped_groups, items);
    alpaka::exec<Acc1D>(queue,
                        ped_grid,
                        HGCalPedestalAccumulatorKernel_munch_pedestals{},
                        device_pedAcc.view(),
                        device_digis.const_view(),
                        device_econdPackets.const_view(),
                        index.const_view());

    //synch jobs
    alpaka::wait(queue);
  }

  //
  void HGCalPedestalAccumulatorAlgorithms::finalize(Queue& queue,
                                                    HGCalPedestalAccumulatorsDevice const& device_pedAcc,
                                                    HGCalCMAccumulatorsDevice const& device_cmAcc,
                                                    HGCalPedestalsDevice& pedestals,
                                                    HGCalCMPedestalsDevice& cmPedestals) const {
    uint32_t items = n_threads_;

    //pedestals
    auto ndigis = device_pedAcc.view().metadata().size();
    uint32_t groups = divide_up_by(ndigis, items);
    auto grid = make_workdiv<Acc1D>(groups, items);
    alpaka::exec<Acc1D>(
        queue, grid, HGCalPedestalAccumulatorKernel_finalizePedestals{}, device_pedAcc.const_view(), pedestals.view());

    //common mode pedestals
    auto ncm = device_cmAcc.view().metadata().size();
    uint32_t cm_groups = divide_up_by(ncm, items);
    auto cm_grid = make_workdiv<Acc1D>(cm_groups, items);
    alpaka::exec<Acc1D>(queue,
                        cm_grid,
                        HGCalPedestalAccumulatorKernel_finalizeCMPedestals{},
                        device_cmAcc.const_view(),
                        cmPedestals.view());

    //wait all is done
    alpaka::wait(queue);

  }  // end regress method

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE
