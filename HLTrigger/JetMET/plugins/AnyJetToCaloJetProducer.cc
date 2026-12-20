#include "DataFormats/Common/interface/View.h"
#include "DataFormats/JetReco/interface/CaloJetCollection.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include <memory>
#include "DataFormats/Common/interface/Handle.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Framework/interface/MakerMacros.h"

// Author: S. Lowette

namespace edm {
  class ConfigurationDescriptions;
}

class AnyJetToCaloJetProducer : public edm::stream::EDProducer<> {
public:
  explicit AnyJetToCaloJetProducer(const edm::ParameterSet&);
  ~AnyJetToCaloJetProducer() override;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  void produce(edm::Event&, const edm::EventSetup&) override;

private:
  edm::EDGetTokenT<edm::View<reco::Jet>> m_theGenericJetToken;
  edm::InputTag jetSrc_;
};

AnyJetToCaloJetProducer::AnyJetToCaloJetProducer(const edm::ParameterSet& iConfig) {
  jetSrc_ = iConfig.getParameter<edm::InputTag>("Source");
  m_theGenericJetToken = consumes<edm::View<reco::Jet>>(jetSrc_);
  produces<reco::CaloJetCollection>();
}

AnyJetToCaloJetProducer::~AnyJetToCaloJetProducer() = default;

void AnyJetToCaloJetProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("Source", edm::InputTag(""));
  descriptions.add("AnyJetToCaloJetProducer", desc);
}

void AnyJetToCaloJetProducer::produce(edm::Event& iEvent, const edm::EventSetup& iES) {
  std::unique_ptr<reco::CaloJetCollection> newjets = std::make_unique<reco::CaloJetCollection>();

  edm::Handle<edm::View<reco::Jet>> jets;
  if (iEvent.getByToken(m_theGenericJetToken, jets)) {
    for (edm::View<reco::Jet>::const_iterator i = jets->begin(); i != jets->end(); i++) {
      reco::CaloJet jet(i->p4(), i->vertex(), reco::CaloJet::Specific());
      newjets->push_back(jet);
    }
  }

  iEvent.put(std::move(newjets));
}

// declare this class as a framework plugin
DEFINE_FWK_MODULE(AnyJetToCaloJetProducer);
