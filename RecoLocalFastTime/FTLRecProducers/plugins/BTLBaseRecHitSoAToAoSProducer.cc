#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"

#include "DataFormats/FTLRecHit/interface/MTDBaseRecHitCollections.h"
#include "DataFormats/FTLRecHitSoA/interface/BTLBaseRecHitHostCollection.h"

class BTLBaseRecHitSoAToAoSProducer : public edm::stream::EDProducer<> {
public:
  explicit BTLBaseRecHitSoAToAoSProducer(edm::ParameterSet const& ps);

  ~BTLBaseRecHitSoAToAoSProducer() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

  void produce(edm::Event& event, edm::EventSetup const&) override;

private:
  const edm::EDGetTokenT<btlrechit::BTLBaseRecHitHostCollection> srcToken_;
  const std::string rechitCollectionAoS_;
};

BTLBaseRecHitSoAToAoSProducer::BTLBaseRecHitSoAToAoSProducer(edm::ParameterSet const& ps)
    : srcToken_(
          consumes<btlrechit::BTLBaseRecHitHostCollection>(ps.getParameter<edm::InputTag>("btlBaseRecHitsSoATag"))),
      rechitCollectionAoS_(ps.getParameter<std::string>("btlBaseRecHitsAoSTag")) {
  produces<BTLBaseRecHitCollection>(rechitCollectionAoS_);
}

void BTLBaseRecHitSoAToAoSProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("btlBaseRecHitsSoATag", edm::InputTag("btlBaseRecHitsSoA"));
  desc.add<std::string>("btlBaseRecHitsAoSTag", "btlBaseRecHits");
  descriptions.add("btlBaseRecHitSoAToAoSProducer", desc);
}

void BTLBaseRecHitSoAToAoSProducer::produce(edm::Event& event, edm::EventSetup const&) {
  // get input SoA collection
  auto const& soa = event.get(srcToken_);
  auto const view = soa.const_view();
  auto const size = view.metadata().size();

  LogTrace("BTLBaseRecHitSoAToAoSProducer") << "Converting BTLBaseRecHitHostCollection of size = " << size;

  // allocate AoS
  auto aos = std::make_unique<BTLBaseRecHitCollection>();
  aos->reserve(size);

  // copy fields
  for (int i = 0; i < size; ++i) {
    auto const hit = view[i];
    aos->emplace_back(DetId(hit.rawDetId()),
                      hit.row(),
                      hit.time1Plus(),
                      hit.time2Plus(),
                      hit.ampPlus(),
                      hit.idleTimePlus(),
                      hit.flagsPlus(),
                      hit.time1Minus(),
                      hit.time2Minus(),
                      hit.ampMinus(),
                      hit.idleTimeMinus(),
                      hit.flagsMinus());
  }

#ifdef EDM_ML_DEBUG
  for (auto const& hit : *aos) {
    LogTrace("BTLBaseRecHitSoAToAoSProducer")
        << "detId " << hit.detId().rawId() << " row " << static_cast<int>(hit.row()) << " time1Plus " << hit.time1Plus()
        << " time2Plus " << hit.time2Plus() << " ampPlus " << hit.ampPlus() << " idleTimePlus " << hit.idleTimePlus()
        << " flagsPlus " << static_cast<int>(hit.flagsPlus()) << " time1Minus " << hit.time1Minus() << " time2Minus "
        << hit.time2Minus() << " ampMinus " << hit.ampMinus() << " idleTimeMinus " << hit.idleTimeMinus()
        << " flagsMinus " << static_cast<int>(hit.flagsMinus());
  }
#endif

  // put into event
  event.put(std::move(aos), rechitCollectionAoS_);
}

// plugin registration
#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(BTLBaseRecHitSoAToAoSProducer);
