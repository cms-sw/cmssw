// Selects HCAL calibration events by the event type recorded by the uMNio
// board (the one also used by the HCAL DQM), e.g. 1 for pedestal events.
// The HcalCalibTypeFilter relies instead on the header of the legacy VME FEDs.

#include <algorithm>
#include <vector>

#include "DataFormats/HcalDigi/interface/HcalUMNioDigi.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDFilter.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"

class HcalUMNioEventTypeFilter : public edm::global::EDFilter<> {
public:
  explicit HcalUMNioEventTypeFilter(edm::ParameterSet const& iConfig)
      : token_(consumes<HcalUMNioDigi>(iConfig.getParameter<edm::InputTag>("src"))),
        eventTypes_(iConfig.getParameter<std::vector<int>>("eventTypes")) {}

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("src", edm::InputTag("hcalDigis"));
    desc.add<std::vector<int>>("eventTypes", {1})->setComment("accepted uMNio event types (1: pedestal)");
    descriptions.addWithDefaultLabel(desc);
  }

private:
  bool filter(edm::StreamID, edm::Event& iEvent, edm::EventSetup const&) const override {
    // the unpacker does not put the product if the uMNio FED is not in the event
    auto const digi = iEvent.getHandle(token_);
    if (!digi.isValid() || digi->invalid())
      return false;
    int const type = digi->eventType();
    return std::find(eventTypes_.begin(), eventTypes_.end(), type) != eventTypes_.end();
  }

  const edm::EDGetTokenT<HcalUMNioDigi> token_;
  const std::vector<int> eventTypes_;
};

DEFINE_FWK_MODULE(HcalUMNioEventTypeFilter);
