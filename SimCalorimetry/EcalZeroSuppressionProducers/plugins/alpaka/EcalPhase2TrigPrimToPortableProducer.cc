#include "DataFormats/EcalDigi/interface/EcalDigiCollections.h"
#include "DataFormats/EcalDigi/interface/EcalEBPhase2TriggerPrimitiveSample.h"
#include "DataFormats/EcalDigi/interface/EcalEBPhase2TrigPrimDigiHostCollection.h"
#include "DataFormats/EcalDigi/interface/alpaka/EcalEBPhase2TrigPrimDigiDeviceCollection.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class EcalPhase2TrigPrimToPortableProducer : public global::EDProducer<> {
  public:
    explicit EcalPhase2TrigPrimToPortableProducer(edm::ParameterSet const &ps);
    ~EcalPhase2TrigPrimToPortableProducer() override = default;
    static void fillDescriptions(edm::ConfigurationDescriptions &descriptions);

    void produce(edm::StreamID sid, device::Event &event, device::EventSetup const &setup) const override;

  private:
    const edm::EDGetTokenT<EcalEBPhase2TrigPrimDigiCollection> inputTPToken_;
    const edm::EDPutTokenT<EcalEBPhase2TrigPrimDigiHostCollection> outputTPHostToken_;
  };

  void EcalPhase2TrigPrimToPortableProducer::fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
    edm::ParameterSetDescription desc;

    desc.add<edm::InputTag>("inputTPs", edm::InputTag("simEcalEBTriggerPrimitivePhase2Digis", ""));
    desc.add<std::string>("outputTPsLabel", "");

    descriptions.addWithDefaultLabel(desc);
  }

  EcalPhase2TrigPrimToPortableProducer::EcalPhase2TrigPrimToPortableProducer(edm::ParameterSet const &ps)
      : EDProducer(ps),
        inputTPToken_{consumes(ps.getParameter<edm::InputTag>("inputTPs"))},
        outputTPHostToken_{produces(ps.getParameter<std::string>("outputTPsLabel"))} {}

  void EcalPhase2TrigPrimToPortableProducer::produce(edm::StreamID sid,
                                                     device::Event &event,
                                                     device::EventSetup const &setup) const {
    // input data from event
    const auto &inputTPs = event.get(inputTPToken_);

    const uint32_t size = inputTPs.size();

    // create host and device Digi collections of required size
    EcalEBPhase2TrigPrimDigiHostCollection tpHostColl{event.queue(), size};
    auto tpHostCollView = tpHostColl.view();

    // iterate over TPs
    uint32_t i = 0;
    for (const auto &inputTP : inputTPs) {
      const unsigned int nTPSamples = inputTP.size();
      // assign id to host collection
      tpHostCollView.id()[i] = inputTP.id();

      // iterate over TP samples in TP digi
      for (unsigned int s = 0; s < nTPSamples; ++s) {
        // get samples from input digi
        EcalEBPhase2TriggerPrimitiveSample thisSample = inputTP[s];
        // assign TP sample to host collection
        tpHostCollView.data()[i][s] = thisSample.raw();
      }
      ++i;
    }
    tpHostCollView.size() = i;

    // emplace device collection in the event
    event.emplace(outputTPHostToken_, std::move(tpHostColl));
  }
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(EcalPhase2TrigPrimToPortableProducer);
