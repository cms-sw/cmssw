#ifndef RecoLocalCalo_HGCalRecAlgos_interface_alpaka_HGCalPedestalAccumulatorKernel_h
#define RecoLocalCalo_HGCalRecAlgos_interface_alpaka_HGCalPedestalAccumulatorKernel_h

#include <cmath>

#include "HeterogeneousCore/AlpakaInterface/interface/traits.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "DataFormats/HGCalDigi/interface/alpaka/HGCalDigiDevice.h"
#include "DataFormats/HGCalDigi/interface/alpaka/HGCalECONDPacketInfoDevice.h"
#include "CondFormats/HGCalObjects/interface/HGCalMappingParameterHost.h"
#include "CondFormats/HGCalObjects/interface/alpaka/HGCalMappingParameterDevice.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "DataFormats/HGCalDigi/interface/HGCalRawDataDefinitions.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using namespace cms::alpakatools;
  using namespace hgcal;
  using namespace hgcaldigi;

  /**
   * @short kernel to accumulate module common mode channels measurements
   */
  struct HGCalPedestalAccumulatorKernel_munch_commonmode {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc1d,
                                  HGCalCMAccumulatorsDevice::View cmAccums,
                                  HGCalECONDPacketInfoDevice::ConstView econdPackets) const {
      //loop over ECON-D packets summaries and accumulate common mode related sums
      for (auto idx : uniform_elements(acc1d, econdPackets.metadata().size())) {
        //check if ECON-D packet is fully valid
        auto cbflag = econdPackets[idx].cbFlag();
        auto econdFlag = econdPackets[idx].econdFlag();
        if (cbflag != 0 || econdFlag != 0)
          continue;

        auto cm = econdPackets[idx].cm();
        VecCM cmd = VecCM::Zero();
        for (int cmIndex = 0; cmIndex < VecCM::SizeAtCompileTime; ++cmIndex) {
          cmd[cmIndex] = static_cast<float>(cm[cmIndex]);
        }

        auto cmAcc = cmAccums[idx];
        cmAcc.N() += 1.;
        cmAcc.C() += cmd;
        cmAcc.CC() += cmd * cmd.transpose();

      }  // end for loop
    }  // end method
  };  // end struct

  /**
   * @short kernel to accumulate pedestal sums
   */
  struct HGCalPedestalAccumulatorKernel_munch_pedestals {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc1d,
                                  HGCalPedestalAccumulatorsDevice::View pedAccums,
                                  HGCalDigiDevice::ConstView digis,
                                  HGCalECONDPacketInfoDevice::ConstView econdPackets,
                                  HGCalDenseIndexInfoDevice::ConstView index) const {
      //loop over channels
      for (auto idx : uniform_elements(acc1d, digis.metadata().size())) {
        auto digi = digis[idx];

        //check first if chaannel is marked as invalid or isn't available
        auto flags = digi.flags();
        bool isAvailable((flags != ::hgcal::DIGI_FLAG::Invalid) && (flags != ::hgcal::DIGI_FLAG::NotAvailable));
        if (!isAvailable)
          continue;

        //check if ECON-D packet is fully valid
        auto info = index[idx];
        auto econd_idx = info.modInfoIdx();
        auto cbflag = econdPackets[econd_idx].cbFlag();
        auto econdFlag = econdPackets[econd_idx].econdFlag();
        if (cbflag != 0 || econdFlag != 0)
          continue;

        //accumulate
        auto acc = pedAccums[idx];
        const float adc = static_cast<float>(digi.adc());
        acc.N() += 1.;
        acc.A() += adc;
        acc.AA() += adc * adc;
        auto cmm = econdPackets[econd_idx].cm();
        for (auto cmi = 0; cmi < VecCM::SizeAtCompileTime; ++cmi)
          acc.AC()[cmi] += static_cast<float>(adc * cmm[cmi]);

      }  //end loop
    }  //end method
  };  //end struct

  /**
    @short finalize computation of the pedestals
   */
  struct HGCalPedestalAccumulatorKernel_finalizePedestals {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc1d,
                                  HGCalPedestalAccumulatorsDevice::ConstView aview,
                                  HGCalPedestalsDevice::View pview) const {
      //loop over elements
      for (auto idx : uniform_elements(acc1d, aview.metadata().size())) {
        auto a = aview[idx];
        auto p = pview[idx];
        p.p() = 0;
        p.n() = 0;

        if (a.N() <= 0.)
          continue;

        //pedestal and noise from the first two moments of the ADC distribution
        p.p() = a.A() / a.N();
        auto delta = a.AA() / a.N() - p.p() * p.p();
        auto sgn = (delta > 0) - (delta < 0);
        p.n() = sgn * std::sqrt(std::fabs(delta));

      }  //end for loop
    }  //end method
  };  //end struct

  /**
    @short finalize computation of the pedestals of common. mode channels
  */
  struct HGCalPedestalAccumulatorKernel_finalizeCMPedestals {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc1d,
                                  HGCalCMAccumulatorsDevice::ConstView aview,
                                  HGCalCMPedestalsDevice::View pview) const {
      //loop over elements
      for (auto idx : uniform_elements(acc1d, aview.metadata().size())) {
        auto a = aview[idx];
        auto p = pview[idx];
        p.p() = VecCM::Zero();
        p.n() = VecCM::Zero();
        p.cov() = MatCM::Zero();
        if (a.N() <= 0.)
          continue;
        p.p() = a.C() / a.N();
        auto delta = a.CC().diagonal() / a.N() - p.p().cwiseProduct(p.p());
        p.n() = delta.cwiseSign().cwiseProduct(delta.cwiseAbs().cwiseSqrt());
        p.cov() = a.CC() / a.N() - p.p() * p.p().transpose();

      }  // end for loop
    }  // end method
  };  // end struct

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

#endif  // RecoLocalCalo_HGCalRecAlgos_interface_alpaka_HGCalPedestalAccumulatorKernel_h
