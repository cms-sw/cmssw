#include <utility>

#include "DataFormats/EcalDigi/interface/EcalConstants.h"
#include "DataFormats/EcalDigi/interface/EcalDigiCollections.h"
#include "DataFormats/EcalDigi/interface/EcalDigiPhase2HostCollection.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"

class EcalDigisPhase2FromPortableProducer : public edm::stream::EDProducer<> {
public:
  explicit EcalDigisPhase2FromPortableProducer(edm::ParameterSet const& ps);
  ~EcalDigisPhase2FromPortableProducer() override = default;
  static void fillDescriptions(edm::ConfigurationDescriptions&);

private:
  void produce(edm::Event&, edm::EventSetup const&) override;

private:
  // input digi collections on host in SoA format
  edm::EDGetTokenT<EcalDigiPhase2HostCollection> digisInToken_;

  // output digi collections in legacy format
  edm::EDPutTokenT<EBDigiCollectionPh2> digisOutToken_;
};

void EcalDigisPhase2FromPortableProducer::fillDescriptions(edm::ConfigurationDescriptions& confDesc) {
  edm::ParameterSetDescription desc;

  desc.add<edm::InputTag>("digisInLabel", edm::InputTag{"ecalPhase2ZeroSuppressionProducer", "ebDigis"});
  desc.add<std::string>("digisOutLabel", "ebDigis");

  confDesc.add("ecalDigisPhase2FromPortableProducer", desc);
}

EcalDigisPhase2FromPortableProducer::EcalDigisPhase2FromPortableProducer(const edm::ParameterSet& ps)
    :  // input digi collections on host in SoA format
      digisInToken_{consumes(ps.getParameter<edm::InputTag>("digisInLabel"))},

      // output digi collections in legacy format
      digisOutToken_{produces<EBDigiCollectionPh2>(ps.getParameter<std::string>("digisOutLabel"))} {}

void EcalDigisPhase2FromPortableProducer::produce(edm::Event& event, edm::EventSetup const& setup) {
  // output collections
  auto digis = std::make_unique<EBDigiCollectionPh2>();

  auto const& digisSoAHostColl = event.get(digisInToken_);
  auto& digisSoAView = digisSoAHostColl.view();

  auto const digisSize = digisSoAView.size();
  auto const digisDataSize = digisSize * ecalPh2::sampleSize;

  // Intermediate containers because the DigiCollection containers are accessible only as const
  EBDigiCollectionPh2::IdContainer digisIds(digisSoAView.id().data(), digisSoAView.id().data() + digisSize);
  // digisSoAView.data() returns a span<EcalDataArray>, where EcalDataArray is an array of uint16_t
  // digisSoAView.data().data() returns a pointer to the first EcalDataArray of the data column
  // digisSoAView.data().data()->data() returns a pointer to the first uint16_t of the first EcalDataArray of the data column
  EBDigiCollectionPh2::DataContainer digisData(digisSoAView.data().data()->data(),
                                               digisSoAView.data().data()->data() + digisDataSize);

  digis->swap(digisIds, digisData);

  digis->sort();

  event.put(digisOutToken_, std::move(digis));
}

DEFINE_FWK_MODULE(EcalDigisPhase2FromPortableProducer);
