#include <alpaka/alpaka.hpp>

#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/EcalDigi/interface/alpaka/EcalDigiPhase2DeviceCollection.h"
#include "DataFormats/EcalDigi/interface/EcalDataFrame_Ph2.h"
#include "DataFormats/EcalDigi/interface/EcalDigiCollections.h"
#include "DataFormats/EcalDigi/interface/EcalLiteDTUSample.h"

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/traits.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "KernelHelpers.h"

#include "EcalPhase2ZeroSuppressionAlgo.h"

#include <algorithm>

namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal {
  using namespace cms::alpakatools;

  class ZeroSuppressorKernel {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  EcalDigiPhase2DeviceCollection::ConstView inDigis,
                                  EcalDigiPhase2DeviceCollection::View outDigis,
                                  EcalDigiPhase2DeviceCollection::View suppressedDigis,
                                  EcalLiteDTUPedestalsDevice::ConstView pedestalsDev) const {
      constexpr int nsamples = ecalPh2::sampleSize;
      auto const nchannels = inDigis.size();

      int const zsThr = 0;

      auto* outDigiCtr = &outDigis.size();
      auto* suppressedDigiCtr = &suppressedDigis.size();

      // divide the grid into uniform elements
      for (auto tx : uniform_elements(acc, nchannels)) {
        auto const& inDigi = inDigis[tx].data();

        auto const* digiDid = inDigis.id().data();
        auto const did = DetId{digiDid[tx]};
        auto const hashedId = ecal::simulation::hashedIndexEB(did.rawId());

        auto const pedestal = static_cast<int>(pedestalsDev.mean_g10()[hashedId]);

        bool pass = false;
        for (int s = 0; s < nsamples; ++s) {
          auto const sample = inDigi[s];
          // do not suppress if a sample is gain 1
          if (ecalLiteDTU::gainId(sample) == 1) {
            pass = true;
            break;
          }

          // need to consider only gain 10 case here
          auto const trace = std::max(0, static_cast<int>(ecalLiteDTU::adc(sample)) - pedestal);
          if (trace >= zsThr) {
            pass = true;
            break;
          }
        }

        if (pass) {
          // copy inDigi to outDigis at index outDigiCtr
          auto const pos = alpaka::atomicAdd(acc, outDigiCtr, 1u, alpaka::hierarchy::Threads{});
          outDigis[pos].id() = inDigis[tx].id();
          outDigis[pos].data() = inDigis[tx].data();
        } else {
          // copy inDigi to suppressedDigis at index suppressedDigiCtr
          auto const pos = alpaka::atomicAdd(acc, suppressedDigiCtr, 1u, alpaka::hierarchy::Threads{});
          suppressedDigis[pos].id() = inDigis[tx].id();
          suppressedDigis[pos].data() = inDigis[tx].data();
        }
      }  //if within nchannels
    }  //kernel}
  };

  void zeroSuppressor(EcalDigiPhase2DeviceCollection const& inDigis,
                      EcalDigiPhase2DeviceCollection& outDigis,
                      EcalDigiPhase2DeviceCollection& suppressedDigis,
                      EcalLiteDTUPedestalsDevice const& pedestalsDev,
                      Queue& queue) {
    // use 64 items per group (arbitrary value, a reasonable starting point)
    uint32_t items = 64;
    // use as many groups as needed to cover the whole problem
    uint32_t groups = divide_up_by(inDigis->metadata().size(), items);
    //create the work division
    auto workDiv = make_workdiv<Acc1D>(groups, items);
    //launch the kernel
    alpaka::exec<Acc1D>(queue,
                        workDiv,
                        ZeroSuppressorKernel{},
                        inDigis.const_view(),
                        outDigis.view(),
                        suppressedDigis.view(),
                        pedestalsDev.const_view());
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal
