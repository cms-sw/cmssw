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

#include "DataFormats/FTLRecHit/interface/MTDRecHitCollections.h"
#include "DataFormats/FTLRecHitSoA/interface/BTLRecHitHostCollection.h"

class BTLRecHitSoAToAoSProducer : public edm::stream::EDProducer<> {
public:
  explicit BTLRecHitSoAToAoSProducer(edm::ParameterSet const& ps);

  ~BTLRecHitSoAToAoSProducer() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

  void produce(edm::Event& event, edm::EventSetup const&) override;

private:
  const edm::EDGetTokenT<btlrechit::BTLRecHitHostCollection> srcToken_;
  const std::string rechitCollectionAoS_;
};

BTLRecHitSoAToAoSProducer::BTLRecHitSoAToAoSProducer(edm::ParameterSet const& ps)
    : srcToken_(consumes<btlrechit::BTLRecHitHostCollection>(ps.getParameter<edm::InputTag>("btlRecHitsSoATag"))),
      rechitCollectionAoS_(ps.getParameter<std::string>("btlRecHitsAoSTag")) {
  produces<BTLRecHitCollection>(rechitCollectionAoS_);
}

void BTLRecHitSoAToAoSProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("btlRecHitsSoATag", edm::InputTag("btlRecHitsSoA"));
  desc.add<std::string>("btlRecHitsAoSTag", "btlRecHits");
  descriptions.add("btlRecHitSoAToAoSProducer", desc);
}

void BTLRecHitSoAToAoSProducer::produce(edm::Event& event, edm::EventSetup const&) {
  // get input SoA collection
  auto const& soa = event.get(srcToken_);
  auto const view = soa.const_view();
  auto const size = view.metadata().size();

  LogTrace("BTLRecHitSoAToAoSProducer") << "Converting BTLRecHitHostCollection of size = " << size;

  // allocate AoS
  auto aos = std::make_unique<BTLRecHitCollection>();
  aos->reserve(size);

  // copy fields
  for (int i = 0; i < size; ++i) {
    auto const hit = view[i];
    aos->emplace_back(DetId(hit.rawDetId()),
                      hit.row(),
                      hit.time1(),
                      hit.time2(),
                      hit.energy(),
                      hit.position(),
                      hit.time1_error(),
                      hit.position_error(),
                      hit.flags());
  }

#ifdef EDM_ML_DEBUG
  for (auto const& hit : *aos) {
    LogTrace("BTLRecHitSoAToAoSProducer")
        << "detId " << hit.detId().rawId() << " row " << static_cast<int>(hit.row()) << " time1 " << hit.time1()
        << " time2 " << hit.time2() << " energy " << hit.energy() << " position " << hit.position() << " time1_error "
        << hit.time1_error() << " position_error " << hit.position_error() << " flags "
        << static_cast<int>(hit.flags());
  }
#endif

  // put into event
  event.put(std::move(aos), rechitCollectionAoS_);
}

// plugin registration
#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(BTLRecHitSoAToAoSProducer);
