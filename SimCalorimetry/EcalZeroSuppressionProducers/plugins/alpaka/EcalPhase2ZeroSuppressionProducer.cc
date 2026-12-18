#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Utilities/interface/StreamID.h"
#include "FWCore/Utilities/interface/InputTag.h"

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"

#include "CondFormats/DataRecord/interface/EcalBCPZeroSuppressionThresholdsRcd.h"
#include "CondFormats/EcalObjects/interface/alpaka/EcalBCPZeroSuppressionThresholdsDevice.h"

#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/EcalDigi/interface/EcalDataFrame_Ph2.h"
#include "DataFormats/EcalDigi/interface/EcalConstants.h"
#include "DataFormats/EcalDigi/interface/alpaka/EcalDigiPhase2DeviceCollection.h"
#include "DataFormats/EcalDigi/interface/alpaka/EcalEBPhase2TrigPrimDigiDeviceCollection.h"
#include "DataFormats/Portable/interface/PortableObject.h"

#include "EcalPhase2ZeroSuppressionAlgo.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {
  class EcalPhase2ZeroSuppressionProducer : public global::EDProducer<> {
  public:
    explicit EcalPhase2ZeroSuppressionProducer(edm::ParameterSet const &ps);
    ~EcalPhase2ZeroSuppressionProducer() override = default;
    static void fillDescriptions(edm::ConfigurationDescriptions &);

    void produce(edm::StreamID sid, device::Event &, device::EventSetup const &) const override;

  private:
    bool const useTPs_;

    using Product = EcalDigiPhase2DeviceCollection;
    using TPProduct = EcalEBPhase2TrigPrimDigiDeviceCollection;
    device::EDGetToken<Product> const inDigisToken_;
    device::EDGetToken<TPProduct> const inTPDigisToken_;
    device::EDPutToken<Product> const outDigisToken_;
    device::EDPutToken<Product> const suppressedDigisToken_;

    // conditions tokens
    const device::ESGetToken<EcalBCPZeroSuppressionThresholdsDevice, EcalBCPZeroSuppressionThresholdsRcd> zsThrToken_;
  };

  // constructor with initialisation of elements
  EcalPhase2ZeroSuppressionProducer::EcalPhase2ZeroSuppressionProducer(const edm::ParameterSet &ps)
      : EDProducer(ps),
        useTPs_(ps.getParameter<bool>("useTPs")),
        inDigisToken_{consumes(ps.getParameter<edm::InputTag>("digis"))},
        inTPDigisToken_{useTPs_ ? consumes(ps.getParameter<edm::InputTag>("tpDigis"))
                                : device::EDGetToken<TPProduct>{}},
        outDigisToken_{produces(ps.getParameter<std::string>("outDigisLabel"))},
        suppressedDigisToken_{produces(ps.getParameter<std::string>("suppressedDigisLabel"))},
        zsThrToken_{esConsumes()} {}

  void EcalPhase2ZeroSuppressionProducer::fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<bool>("useTPs", false);
    desc.add<edm::InputTag>("digis", edm::InputTag("ecalPhase2DigiToPortableProducer", "ebDigis"));
    desc.add<edm::InputTag>("tpDigis", edm::InputTag("ecalPhase2TrigPrimToPortableProducer", ""));
    desc.add<std::string>("outDigisLabel", "ebDigis");
    desc.add<std::string>("suppressedDigisLabel", "suppressedEbDigis");
    descriptions.addWithDefaultLabel(desc);
  }

  void EcalPhase2ZeroSuppressionProducer::produce(edm::StreamID sid,
                                                  device::Event &event,
                                                  const device::EventSetup &setup) const {
    auto &queue = event.queue();

    //get the device collection of digis
    auto const &inDigis = event.get(inDigisToken_);
    edm::Handle<TPProduct> inTPDigisHandle;
    if (useTPs_) {
      inTPDigisHandle = event.getHandle(inTPDigisToken_);
    }

    //get size of digis
    const uint32_t size = inDigis->metadata().size();

    //allocate output products on the device
    Product outDigis{queue, size};
    Product suppressedDigis{queue, size};
    // reset the size scalar of the SoA
    // memset takes an alpaka view that is created from the scalar in a view to the device collection
    auto outDigisView = cms::alpakatools::make_device_view<uint32_t>(queue, outDigis.view().size());
    auto suppressedDigisView = cms::alpakatools::make_device_view<uint32_t>(queue, suppressedDigis.view().size());
    alpaka::memset(queue, outDigisView, 0);
    alpaka::memset(queue, suppressedDigisView, 0);

    //do not run the algo if there are no digis
    if (size > 0) {
      // conditions
      auto const &zsThrDev = setup.getData(zsThrToken_);

      //launch the asynchronous work
      ecal::zeroSuppressor(inDigis, inTPDigisHandle, outDigis, suppressedDigis, zsThrDev, useTPs_, queue);
    }
    //put the output collection into the event
    event.emplace(outDigisToken_, std::move(outDigis));
    event.emplace(suppressedDigisToken_, std::move(suppressedDigis));
  }

}  //namespace ALPAKA_ACCELERATOR_NAMESPACE
DEFINE_FWK_ALPAKA_MODULE(EcalPhase2ZeroSuppressionProducer);
