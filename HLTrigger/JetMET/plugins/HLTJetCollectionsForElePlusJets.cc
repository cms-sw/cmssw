#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "DataFormats/HLTReco/interface/TriggerFilterObjectWithRefs.h"
#include "DataFormats/JetReco/interface/CaloJetCollection.h"
#include "DataFormats/JetReco/interface/PFJetCollection.h"
#include <string>
#include <vector>
#include "TVector3.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "DataFormats/RecoCandidate/interface/RecoEcalCandidate.h"
#include "DataFormats/EgammaCandidates/interface/Electron.h"
#include "DataFormats/RecoCandidate/interface/RecoCandidate.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/EgammaReco/interface/SuperCluster.h"
#include "HLTrigger/HLTcore/interface/defaultModuleLabel.h"
#include "DataFormats/JetReco/interface/CaloJet.h"
#include "DataFormats/JetReco/interface/PFJet.h"

/** \class HLTJetCollectionsForElePlusJets
 *
 *
 *  This class is an EDProducer implementing an HLT
 *  trigger for electron and jet objects, cutting on
 *  variables relating to the jet 4-momentum representation.
 *  The producer checks for overlaps between electrons and jets and if a
 *  combination of one electron + jets cleaned against this electrons satisfy the cuts.
 *  These jets are then added to a cleaned jet collection which is put into the event.
 *
 *
 *  \author Lukasz Kreczko
 *
 */

// user include files

namespace edm {
  class ConfigurationDescriptions;
}

//
// class declaration
//

template <typename T>
class HLTJetCollectionsForElePlusJets : public edm::stream::EDProducer<> {
public:
  explicit HLTJetCollectionsForElePlusJets(const edm::ParameterSet&);
  ~HLTJetCollectionsForElePlusJets() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void produce(edm::Event&, const edm::EventSetup&) override;

  edm::EDGetTokenT<trigger::TriggerFilterObjectWithRefs> m_theElectronToken;
  edm::EDGetTokenT<std::vector<T>> m_theJetToken;
  edm::InputTag hltElectronTag;
  edm::InputTag sourceJetTag;

  //    double minJetPt_; // jet pt threshold in GeV
  //    double maxAbsJetEta_; // jet |eta| range
  //    unsigned int minNJets_; // number of required jets passing cuts after cleaning

  double minDeltaR_;  //min dR for jets and electrons not to match

  //    double minSoftJetPt_; // jet pt threshold for the soft jet in the VBF pair
  //    double minDeltaEta_; // pseudorapidity separation for the VBF pair

  // ----------member data ---------------------------
};

template <typename T>
HLTJetCollectionsForElePlusJets<T>::HLTJetCollectionsForElePlusJets(const edm::ParameterSet& iConfig)
    : hltElectronTag(iConfig.getParameter<edm::InputTag>("HltElectronTag")),
      sourceJetTag(iConfig.getParameter<edm::InputTag>("SourceJetTag")),
      //minJetPt_(iConfig.getParameter<double> ("MinJetPt")),
      //maxAbsJetEta_(iConfig.getParameter<double> ("MaxAbsJetEta")),
      //minNJets_(iConfig.getParameter<unsigned int> ("MinNJets")),
      minDeltaR_(iConfig.getParameter<double>("minDeltaR"))
//Only for VBF
//minSoftJetPt_(iConfig.getParameter< double > ("MinSoftJetPt")),
//minDeltaEta_(iConfig.getParameter< double > ("MinDeltaEta"))
{
  typedef std::vector<edm::RefVector<std::vector<T>, T, edm::refhelper::FindUsingAdvance<std::vector<T>, T>>>
      TCollectionVector;
  m_theElectronToken = consumes<trigger::TriggerFilterObjectWithRefs>(hltElectronTag);
  m_theJetToken = consumes<std::vector<T>>(sourceJetTag);
  produces<TCollectionVector>();
}

template <typename T>
HLTJetCollectionsForElePlusJets<T>::~HLTJetCollectionsForElePlusJets() {
  // do anything here that needs to be done at desctruction time
  // (e.g. close files, deallocate resources etc.)
}

template <typename T>
void HLTJetCollectionsForElePlusJets<T>::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("HltElectronTag", edm::InputTag("triggerFilterObjectWithRefs"));
  desc.add<edm::InputTag>("SourceJetTag", edm::InputTag("jetCollection"));
  // desc.add<double> ("MinJetPt", 30.);
  // desc.add<double> ("MaxAbsJetEta", 2.6);
  // desc.add<unsigned int> ("MinNJets", 1);
  desc.add<double>("minDeltaR", 0.5);
  //Only for VBF
  // desc.add<double> ("MinSoftJetPt", 25.);
  //desc.add<double> ("MinDeltaEta", -1.);
  descriptions.add(defaultModuleLabel<HLTJetCollectionsForElePlusJets<T>>(), desc);
}

//
// member functions
//

// ------------ method called to produce the data  ------------
template <typename T>
void HLTJetCollectionsForElePlusJets<T>::produce(edm::Event& iEvent, const edm::EventSetup& iSetup) {
  using namespace edm;
  using namespace std;

  typedef vector<T> TCollection;
  typedef Ref<TCollection> TRef;

  typedef edm::RefVector<TCollection> TRefVector;

  typedef std::vector<edm::RefVector<std::vector<T>, T, edm::refhelper::FindUsingAdvance<std::vector<T>, T>>>
      TCollectionVector;

  edm::Handle<trigger::TriggerFilterObjectWithRefs> PrevFilterOutput;
  iEvent.getByToken(m_theElectronToken, PrevFilterOutput);

  //its easier on the if statement flow if I try everything at once, shouldnt add to timing
  // Electrons can be stored as objects of types TriggerCluster, TriggerElectron, or TriggerPhoton
  std::vector<edm::Ref<reco::RecoEcalCandidateCollection>> clusCands;
  PrevFilterOutput->getObjects(trigger::TriggerCluster, clusCands);

  std::vector<edm::Ref<reco::ElectronCollection>> eleCands;
  PrevFilterOutput->getObjects(trigger::TriggerElectron, eleCands);

  trigger::VRphoton photonCands;
  PrevFilterOutput->getObjects(trigger::TriggerPhoton, photonCands);

  //prepare the collection of 3-D vector for electron momenta
  std::vector<TVector3> ElePs;

  if (!clusCands.empty()) {  //try trigger cluster
    for (auto& clusCand : clusCands) {
      TVector3 positionVector(clusCand->superCluster()->position().x(),
                              clusCand->superCluster()->position().y(),
                              clusCand->superCluster()->position().z());
      ElePs.push_back(positionVector);
    }
  } else if (!eleCands.empty()) {  // try trigger electrons
    for (auto& eleCand : eleCands) {
      TVector3 positionVector(eleCand->superCluster()->position().x(),
                              eleCand->superCluster()->position().y(),
                              eleCand->superCluster()->position().z());
      ElePs.push_back(positionVector);
    }
  } else if (!photonCands.empty()) {  // try trigger photons
    for (auto& photonCand : photonCands) {
      TVector3 positionVector(photonCand->superCluster()->position().x(),
                              photonCand->superCluster()->position().y(),
                              photonCand->superCluster()->position().z());
      ElePs.push_back(positionVector);
    }
  }

  edm::Handle<TCollection> theJetCollectionHandle;
  iEvent.getByToken(m_theJetToken, theJetCollectionHandle);

  const TCollection& theJetCollection = *theJetCollectionHandle;

  //std::unique_ptr< TCollection >  theFilteredJetCollection(new TCollection);

  std::unique_ptr<TCollectionVector> allSelections(new TCollectionVector());

  //bool foundSolution(false);

  for (auto& EleP : ElePs) {
    // bool VBFJetPair = false;
    //std::vector<int> store_jet;
    TRefVector refVector;

    for (unsigned int j = 0; j < theJetCollection.size(); j++) {
      TVector3 JetP(theJetCollection[j].px(), theJetCollection[j].py(), theJetCollection[j].pz());
      double DR = EleP.DeltaR(JetP);

      if (DR > minDeltaR_)
        refVector.push_back(TRef(theJetCollectionHandle, j));
    }
    allSelections->push_back(refVector);
  }

  //iEvent.put(std::move(theFilteredJetCollection));
  iEvent.put(std::move(allSelections));

  return;
}

// declare this class as a framework plugin
using HLTCaloJetCollectionsForElePlusJets = HLTJetCollectionsForElePlusJets<reco::CaloJet>;
using HLTPFJetCollectionsForElePlusJets = HLTJetCollectionsForElePlusJets<reco::PFJet>;
DEFINE_FWK_MODULE(HLTCaloJetCollectionsForElePlusJets);
DEFINE_FWK_MODULE(HLTPFJetCollectionsForElePlusJets);
