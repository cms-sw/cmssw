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
#include "DataFormats/FTLRecHitSoA/interface/ETLBaseRecHitHostCollection.h"

class ETLBaseRecHitSoAToAoSProducer : public edm::stream::EDProducer<> {
public:
  explicit ETLBaseRecHitSoAToAoSProducer(edm::ParameterSet const& ps);

  ~ETLBaseRecHitSoAToAoSProducer() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

  void produce(edm::Event& event, edm::EventSetup const&) override;

private:
  const edm::EDGetTokenT<etlrechit::ETLBaseRecHitHostCollection> srcToken_;
  const std::string rechitCollectionAoS_;
};

ETLBaseRecHitSoAToAoSProducer::ETLBaseRecHitSoAToAoSProducer(edm::ParameterSet const& ps)
    : srcToken_(
          consumes<etlrechit::ETLBaseRecHitHostCollection>(ps.getParameter<edm::InputTag>("etlBaseRecHitsSoATag"))),
      rechitCollectionAoS_(ps.getParameter<std::string>("etlBaseRecHitsAoSTag")) {
  produces<ETLBaseRecHitCollection>(rechitCollectionAoS_);
}

void ETLBaseRecHitSoAToAoSProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("etlBaseRecHitsSoATag", edm::InputTag("etlBaseRecHitsSoA"));
  desc.add<std::string>("etlBaseRecHitsAoSTag", "etlBaseRecHits");
  descriptions.add("etlBaseRecHitSoAToAoSProducer", desc);
}

void ETLBaseRecHitSoAToAoSProducer::produce(edm::Event& event, edm::EventSetup const&) {
  // get input SoA collection
  auto const& soa = event.get(srcToken_);
  auto const view = soa.const_view();
  auto const size = view.metadata().size();

  LogTrace("ETLBaseRecHitSoAToAoSProducer") << "Converting ETLBaseRecHitHostCollection of size = " << size;

  // allocate AoS
  auto aos = std::make_unique<ETLBaseRecHitCollection>();
  aos->reserve(size);

  // copy fields
  for (int i = 0; i < size; ++i) {
    auto const hit = view[i];
    aos->emplace_back(DetId(hit.rawDetId()), hit.row(), hit.column(), hit.toa(), hit.tot(), hit.flags());
  }

#ifdef EDM_ML_DEBUG
  for (auto const& hit : *aos) {
    LogTrace("ETLBaseRecHitSoAToAoSProducer")
        << "detId " << hit.detId().rawId() << " row " << static_cast<int>(hit.row()) << " column "
        << static_cast<int>(hit.column()) << " toa " << hit.toa() << " tot " << hit.tot() << " flags "
        << static_cast<int>(hit.flags());
  }
#endif

  // put into event (the Event sorts the SortedCollection)
  event.put(std::move(aos), rechitCollectionAoS_);
}

// plugin registration
#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(ETLBaseRecHitSoAToAoSProducer);
