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
#include "DataFormats/FTLRecHitSoA/interface/ETLRecHitHostCollection.h"

class ETLRecHitSoAToAoSProducer : public edm::stream::EDProducer<> {
public:
  explicit ETLRecHitSoAToAoSProducer(edm::ParameterSet const& ps);

  ~ETLRecHitSoAToAoSProducer() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

  void produce(edm::Event& event, edm::EventSetup const&) override;

private:
  const edm::EDGetTokenT<etlrechit::ETLRecHitHostCollection> srcToken_;
  const std::string rechitCollectionAoS_;
};

ETLRecHitSoAToAoSProducer::ETLRecHitSoAToAoSProducer(edm::ParameterSet const& ps)
    : srcToken_(consumes<etlrechit::ETLRecHitHostCollection>(ps.getParameter<edm::InputTag>("etlRecHitsSoATag"))),
      rechitCollectionAoS_(ps.getParameter<std::string>("etlRecHitsAoSTag")) {
  produces<ETLRecHitCollection>(rechitCollectionAoS_);
}

void ETLRecHitSoAToAoSProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("etlRecHitsSoATag", edm::InputTag("etlRecHitsSoA"));
  desc.add<std::string>("etlRecHitsAoSTag", "etlRecHits");
  descriptions.add("etlRecHitSoAToAoSProducer", desc);
}

void ETLRecHitSoAToAoSProducer::produce(edm::Event& event, edm::EventSetup const&) {
  // get input SoA collection
  auto const& soa = event.get(srcToken_);
  auto const view = soa.const_view();
  auto const size = view.metadata().size();

  LogTrace("ETLRecHitSoAToAoSProducer") << "Converting ETLRecHitHostCollection of size = " << size;

  // allocate AoS
  auto aos = std::make_unique<ETLRecHitCollection>();
  aos->reserve(size);

  // copy fields
  for (int i = 0; i < size; ++i) {
    auto const hit = view[i];
    aos->emplace_back(
        DetId(hit.rawDetId()), hit.row(), hit.column(), hit.toa(), hit.tot(), hit.toa_error(), hit.flags());
  }

#ifdef EDM_ML_DEBUG
  for (auto const& hit : *aos) {
    LogTrace("ETLRecHitSoAToAoSProducer")
        << "detId " << hit.detId().rawId() << " row " << static_cast<int>(hit.row()) << " column "
        << static_cast<int>(hit.column()) << " toa " << hit.toa() << " tot " << hit.tot() << " toa_error "
        << hit.toa_error() << " flags " << static_cast<int>(hit.flags());
  }
#endif

  // put into event (the Event sorts the SortedCollection)
  event.put(std::move(aos), rechitCollectionAoS_);
}

// plugin registration
#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(ETLRecHitSoAToAoSProducer);
