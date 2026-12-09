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

  // The kernel suppresses digis where the corresponding TPs encoded ET is below the ZS threshold.
  class TPZeroSuppressorKernel {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  EcalDigiPhase2DeviceCollection::ConstView inDigis,
                                  EcalEBPhase2TrigPrimDigiDeviceCollection::ConstView inTPDigis,
                                  EcalDigiPhase2DeviceCollection::View outDigis,
                                  EcalDigiPhase2DeviceCollection::View suppressedDigis,
                                  EcalBCPZeroSuppressionThresholdsDevice::ConstView zsThrDev) const {
      auto const nchannels = inDigis.size();
      ALPAKA_ASSERT_ACC(nchannels == inTPDigis.size());

      auto* outDigiCtr = &outDigis.size();
      auto* suppressedDigiCtr = &suppressedDigis.size();

      auto const* digiDid = inDigis.id().data();
      auto const* tpDigiDid = inTPDigis.id().data();

      // divide the grid into uniform elements
      for (auto idx : uniform_elements(acc, nchannels)) {
        auto const didDigi = digiDid[idx];

        // get the ZS threshold from the conditions
        auto const did = DetId{didDigi};
        auto const hashedId = ecal::simulation::hashedIndexEB(did.rawId());
        auto const zsThr = zsThrDev.zsthr()[hashedId];

        // if there is no ZS just copy the digis without matching to TP digis
        if (zsThr <= 0) {
          // copy inDigi to outDigis at index outDigiCtr
          auto const pos = alpaka::atomicAdd(acc, outDigiCtr, 1u, alpaka::hierarchy::Threads{});
          outDigis[pos].id() = inDigis[idx].id();
          outDigis[pos].data() = inDigis[idx].data();
          continue;
        }

        // find the matching TP
        // starting at the same position than the digis should give a match immediately in case the two collections are sorted
        auto tpIdx = idx;
        bool match = false;
        do {
          if (didDigi == tpDigiDid[tpIdx]) {
            match = true;
            break;
          }
          if (++tpIdx >= nchannels) {
            // wrap around
            tpIdx = 0;
          }
        } while (tpIdx != idx);

        if (match) {
          // get the TP sample for BX0 (index 0)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpragmas"
#pragma GCC diagnostic ignored "-Wdangling-reference"
          auto const& inTPDigi = inTPDigis[tpIdx].data();
#pragma GCC diagnostic pop
          auto const tpSample0 = EcalEBPhase2TriggerPrimitiveSample{inTPDigi[0]};

          if (tpSample0.encodedEt() >= zsThr) {
            // copy inDigi to outDigis at index outDigiCtr
            auto const pos = alpaka::atomicAdd(acc, outDigiCtr, 1u, alpaka::hierarchy::Threads{});
            outDigis[pos].id() = inDigis[idx].id();
            outDigis[pos].data() = inDigis[idx].data();
          } else {
            // copy inDigi to suppressedDigis at index suppressedDigiCtr
            auto const pos = alpaka::atomicAdd(acc, suppressedDigiCtr, 1u, alpaka::hierarchy::Threads{});
            suppressedDigis[pos].id() = inDigis[idx].id();
            suppressedDigis[pos].data() = inDigis[idx].data();
          }
        }
      }  // if within nchannels
    }  // kernel
  };

  // The kernel suppresses digis if none of the samples in the input digis is >= the ZS threshold.
  // No pedestal subtraction is performed so the thresholds need to take the pedestals into account as well.
  class ZeroSuppressorKernel {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  EcalDigiPhase2DeviceCollection::ConstView inDigis,
                                  EcalDigiPhase2DeviceCollection::View outDigis,
                                  EcalDigiPhase2DeviceCollection::View suppressedDigis,
                                  EcalBCPZeroSuppressionThresholdsDevice::ConstView zsThrDev) const {
      auto constexpr nsamples = ecalPh2::sampleSize;
      auto const nchannels = inDigis.size();

      auto* outDigiCtr = &outDigis.size();
      auto* suppressedDigiCtr = &suppressedDigis.size();

      auto const* digiDid = inDigis.id().data();

      // divide the grid into uniform elements
      for (auto tx : uniform_elements(acc, nchannels)) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpragmas"
#pragma GCC diagnostic ignored "-Wdangling-reference"
        auto const& inDigi = inDigis[tx].data();
#pragma GCC diagnostic pop

        auto const did = DetId{digiDid[tx]};
        auto const hashedId = ecal::simulation::hashedIndexEB(did.rawId());

        // get the ZS threshold from the conditions
        auto const zsThr = zsThrDev.zsthr()[hashedId];

        bool pass = false;
        if (zsThr <= 0) {
          pass = true;
        } else {
          for (unsigned int s = 0; s < nsamples; ++s) {
            auto const sample = inDigi[s];
            // do not suppress if a sample is gain 1
            if (ecalLiteDTU::gainId(sample) == ecalPh2::gainId1) {
              pass = true;
              break;
            }

            // need to consider only gain 10 case here
            auto const trace = std::max(0, static_cast<int>(ecalLiteDTU::adc(sample)));
            if (trace >= zsThr) {
              pass = true;
              break;
            }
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
      }  // if within nchannels
    }  // kernel
  };

  void zeroSuppressor(EcalDigiPhase2DeviceCollection const& inDigis,
                      edm::Handle<EcalEBPhase2TrigPrimDigiDeviceCollection> const& inTPDigis,
                      EcalDigiPhase2DeviceCollection& outDigis,
                      EcalDigiPhase2DeviceCollection& suppressedDigis,
                      EcalBCPZeroSuppressionThresholdsDevice const& zsThrDev,
                      bool useTPs,
                      Queue& queue) {
    // use 64 items per group (arbitrary value, a reasonable starting point)
    uint32_t items = 64;
    // use as many groups as needed to cover the whole problem
    auto const groups = divide_up_by(inDigis->metadata().size(), items);
    //launch the requested kernel (ZS depening on TP energy or digi ADC counts)
    if (useTPs) {
      auto workDiv = make_workdiv<Acc1D>(groups, items);
      alpaka::exec<Acc1D>(queue,
                          workDiv,
                          TPZeroSuppressorKernel{},
                          inDigis.const_view(),
                          inTPDigis->const_view(),
                          outDigis.view(),
                          suppressedDigis.view(),
                          zsThrDev.const_view());
    } else {
      auto workDiv = make_workdiv<Acc1D>(groups, items);
      alpaka::exec<Acc1D>(queue,
                          workDiv,
                          ZeroSuppressorKernel{},
                          inDigis.const_view(),
                          outDigis.view(),
                          suppressedDigis.view(),
                          zsThrDev.const_view());
    }
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::ecal
