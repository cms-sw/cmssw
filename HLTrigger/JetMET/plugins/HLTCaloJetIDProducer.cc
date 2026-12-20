#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/ConsumesCollector.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "DataFormats/JetReco/interface/CaloJet.h"
#include "DataFormats/JetReco/interface/CaloJetCollection.h"
#include "RecoJets/JetProducers/interface/JetIDHelper.h"
#include <memory>
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "DataFormats/Common/interface/Handle.h"
#include "FWCore/Framework/interface/MakerMacros.h"

/** \class HLTCaloJetIDProducer
 *
 *  \brief  This applies CaloJet ID and produces a jet collection with jets that pass the ID.
 *  \author a Jet/MET person
 *  \author Michele de Gruttola, Jia Fu Low (Nov 2013)
 *
 *  This receives a CaloJet collection, selects jets that pass CaloJet ID,
 *  and makes an output CaloJet collection with only jets that pass.
 *
 */

namespace edm {
  class ConfigurationDescriptions;
}

namespace reco {
  namespace helper {
    class JetIDHelper;
  }
}  // namespace reco

// Class declaration
class HLTCaloJetIDProducer : public edm::stream::EDProducer<> {
public:
  explicit HLTCaloJetIDProducer(const edm::ParameterSet& iConfig);
  ~HLTCaloJetIDProducer() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  void produce(edm::Event& iEvent, const edm::EventSetup& iSetup) override;

private:
  int min_N90_;                    ///< mininum N90
  int min_N90hits_;                ///< mininum N90hits
  double min_EMF_;                 ///< minimum EMF
  double max_EMF_;                 ///< maximum EMF
  edm::InputTag inputTag_;         ///< input CaloJet collection
  edm::ParameterSet jetIDParams_;  ///< CaloJet ID parameters

  /// A helper to calculates calo jet ID variables.
  reco::helper::JetIDHelper jetIDHelper_;

  edm::EDGetTokenT<reco::CaloJetCollection> m_theCaloJetToken;
};

/** \class HLTCaloJetIDProducer
 *
 * See header file for documentation
 *
 *  \author a Jet/MET person
 *
 */

// Constructor
HLTCaloJetIDProducer::HLTCaloJetIDProducer(const edm::ParameterSet& iConfig)
    : min_N90_(iConfig.getParameter<int>("min_N90")),
      min_N90hits_(iConfig.getParameter<int>("min_N90hits")),
      min_EMF_(iConfig.getParameter<double>("min_EMF")),
      max_EMF_(iConfig.getParameter<double>("max_EMF")),
      inputTag_(iConfig.getParameter<edm::InputTag>("jetsInput")),
      jetIDParams_(iConfig.getParameter<edm::ParameterSet>("JetIDParams")),
      jetIDHelper_(jetIDParams_, consumesCollector()) {
  m_theCaloJetToken = consumes<reco::CaloJetCollection>(inputTag_);

  // Register the products
  produces<reco::CaloJetCollection>();
}

// Destructor
HLTCaloJetIDProducer::~HLTCaloJetIDProducer() = default;

// Fill descriptions
void HLTCaloJetIDProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<int>("min_N90", -2);
  desc.add<int>("min_N90hits", 2);
  desc.add<double>("min_EMF", 1e-6);
  desc.add<double>("max_EMF", 999.);
  desc.add<edm::InputTag>("jetsInput", edm::InputTag("hltAntiKT4CaloJets"));

  edm::ParameterSetDescription descNested;
  descNested.add<bool>("useRecHits", true);
  descNested.add<edm::InputTag>("hbheRecHitsColl", edm::InputTag("hltHbhereco"));
  descNested.add<edm::InputTag>("hoRecHitsColl", edm::InputTag("hltHoreco"));
  descNested.add<edm::InputTag>("hfRecHitsColl", edm::InputTag("hltHfreco"));
  descNested.add<edm::InputTag>("ebRecHitsColl", edm::InputTag("hltEcalRecHit", "EcalRecHitsEB"));
  descNested.add<edm::InputTag>("eeRecHitsColl", edm::InputTag("hltEcalRecHit", "EcalRecHitsEE"));
  desc.add<edm::ParameterSetDescription>("JetIDParams", descNested);

  descriptions.add("hltCaloJetIDProducer", desc);
}

// Produce the products
void HLTCaloJetIDProducer::produce(edm::Event& iEvent, const edm::EventSetup& iSetup) {
  // Create a pointer to the products
  std::unique_ptr<reco::CaloJetCollection> result = std::make_unique<reco::CaloJetCollection>();

  edm::Handle<reco::CaloJetCollection> calojets;
  iEvent.getByToken(m_theCaloJetToken, calojets);

  for (auto const& j : *calojets) {
    bool pass = false;

    if (!(j.energy() > 0.))
      continue;  // skip jets with zero or negative energy

    if (std::abs(j.eta()) >= 2.6) {
      pass = true;

    } else {
      if (min_N90hits_ > 0)
        jetIDHelper_.calculate(iEvent, iSetup, j);
      if ((j.emEnergyFraction() >= min_EMF_) && (j.emEnergyFraction() <= max_EMF_) && (j.n90() >= min_N90_) &&
          ((min_N90hits_ <= 0) || (jetIDHelper_.n90Hits() >= min_N90hits_))) {
        pass = true;
      }
    }

    if (pass)
      result->push_back(j);
  }

  // Put the products into the Event
  iEvent.put(std::move(result));
}

// declare this class as a framework plugin
DEFINE_FWK_MODULE(HLTCaloJetIDProducer);
