#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "DataFormats/HLTReco/interface/TriggerFilterObjectWithRefs.h"
#include <cmath>
#include <vector>
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/EgammaCandidates/interface/Electron.h"
#include "DataFormats/EgammaReco/interface/SuperCluster.h"
#include "DataFormats/RecoCandidate/interface/RecoCandidate.h"
#include "DataFormats/RecoCandidate/interface/RecoEcalCandidate.h"
#include "HLTrigger/HLTcore/interface/defaultModuleLabel.h"
#include <TVector3.h>
#include "FWCore/Framework/interface/MakerMacros.h"
#include "DataFormats/JetReco/interface/CaloJet.h"
#include "DataFormats/JetReco/interface/PFJet.h"

/** \class HLTJetCollForElePlusJets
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

template <typename T>
class HLTJetCollForElePlusJets : public edm::stream::EDProducer<> {
public:
  explicit HLTJetCollForElePlusJets(const edm::ParameterSet&);
  ~HLTJetCollForElePlusJets() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void produce(edm::Event&, const edm::EventSetup&) override;

  edm::EDGetTokenT<trigger::TriggerFilterObjectWithRefs> m_theElectronToken;
  edm::EDGetTokenT<std::vector<T>> m_theJetToken;
  edm::InputTag hltElectronTag;
  edm::InputTag sourceJetTag;

  double minJetPt_;        // jet pt threshold in GeV
  double maxAbsJetEta_;    // jet |eta| range
  unsigned int minNJets_;  // number of required jets passing cuts after cleaning
  double minDeltaR2_;      // min dR^2 (with sign) for jets and electrons not to match
  double minSoftJetPt_;    // jet pt threshold for the soft jet in the VBF pair
  double minDeltaEta_;     // pseudorapidity separation for the VBF pair
};

template <typename T>
HLTJetCollForElePlusJets<T>::HLTJetCollForElePlusJets(const edm::ParameterSet& iConfig)
    : hltElectronTag(iConfig.getParameter<edm::InputTag>("HltElectronTag")),
      sourceJetTag(iConfig.getParameter<edm::InputTag>("SourceJetTag")),
      minJetPt_(iConfig.getParameter<double>("MinJetPt")),
      maxAbsJetEta_(iConfig.getParameter<double>("MaxAbsJetEta")),
      minNJets_(iConfig.getParameter<unsigned int>("MinNJets")),
      // minimum delta-R^2 threshold with sign
      minDeltaR2_(iConfig.getParameter<double>("minDeltaR") * std::abs(iConfig.getParameter<double>("minDeltaR"))),
      //Only for VBF
      minSoftJetPt_(iConfig.getParameter<double>("MinSoftJetPt")),
      minDeltaEta_(iConfig.getParameter<double>("MinDeltaEta")) {
  typedef std::vector<T> TCollection;
  m_theElectronToken = consumes<trigger::TriggerFilterObjectWithRefs>(hltElectronTag);
  m_theJetToken = consumes<TCollection>(sourceJetTag);
  produces<TCollection>();
}

template <typename T>
void HLTJetCollForElePlusJets<T>::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("HltElectronTag", edm::InputTag("triggerFilterObjectWithRefs"));
  desc.add<edm::InputTag>("SourceJetTag", edm::InputTag("jetCollection"));
  desc.add<double>("MinJetPt", 30.);
  desc.add<double>("MaxAbsJetEta", 2.6);
  desc.add<unsigned int>("MinNJets", 1);
  desc.add<double>("minDeltaR", 0.5);
  //Only for VBF
  desc.add<double>("MinSoftJetPt", 25.);
  desc.add<double>("MinDeltaEta", -1.);
  descriptions.add(defaultModuleLabel<HLTJetCollForElePlusJets<T>>(), desc);
}

//
// member functions
//

// ------------ method called to produce the data  ------------
template <typename T>
void HLTJetCollForElePlusJets<T>::produce(edm::Event& iEvent, const edm::EventSetup& iSetup) {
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

  std::unique_ptr<TCollection> theFilteredJetCollection(new TCollection);

  std::unique_ptr<TCollectionVector> allSelections(new TCollectionVector());

  bool foundSolution(false);

  for (auto const& EleP : ElePs) {
    bool VBFJetPair = false;
    std::vector<int> store_jet;
    TRefVector refVector;

    for (unsigned int j = 0; j < theJetCollection.size(); j++) {
      TVector3 JetP(theJetCollection[j].px(), theJetCollection[j].py(), theJetCollection[j].pz());

      double const Deta = EleP.Eta() - JetP.Eta();
      double const Dphi = EleP.DeltaPhi(JetP);
      double const DR2 = Deta * Deta + Dphi * Dphi;

      if (JetP.Pt() > minJetPt_ && std::abs(JetP.Eta()) < maxAbsJetEta_ && DR2 > minDeltaR2_) {
        store_jet.push_back(j);
        // The VBF part of the filter
        if (minDeltaEta_ > 0) {
          for (unsigned int k = j + 1; k < theJetCollection.size(); k++) {
            TVector3 SoftJetP(theJetCollection[k].px(), theJetCollection[k].py(), theJetCollection[k].pz());

            if (std::abs(SoftJetP.Eta() - JetP.Eta()) <= minDeltaEta_) {
              continue;
            }

            double const softDeta = EleP.Eta() - SoftJetP.Eta();
            double const softDphi = EleP.DeltaPhi(SoftJetP);
            double const softDR2 = softDeta * softDeta + softDphi * softDphi;

            if (SoftJetP.Pt() > minSoftJetPt_ && std::abs(SoftJetP.Eta()) < maxAbsJetEta_ && softDR2 > minDeltaR2_) {
              store_jet.push_back(k);
              VBFJetPair = true;
            }
          }
        }
      }
    }

    // Now remove duplicates from the jet collection to store
    std::sort(store_jet.begin(), store_jet.end());
    store_jet.erase(unique(store_jet.begin(), store_jet.end()), store_jet.end());

    // Now save the cleaned jets
    for (int& ijet : store_jet) {
      //store all selections
      refVector.push_back(TRef(theJetCollectionHandle, ijet));
      //store first selection which matches the criteria
      if (!foundSolution)
        theFilteredJetCollection->push_back(theJetCollection[ijet]);
    }
    //store all selections
    allSelections->push_back(refVector);

    if (theFilteredJetCollection->size() >= minNJets_ && minDeltaEta_ < 0)
      foundSolution = true;
    else if (VBFJetPair && minDeltaEta_ > 0)
      foundSolution = true;
    else if (!foundSolution)
      theFilteredJetCollection->clear();
  }

  iEvent.put(std::move(theFilteredJetCollection));

  return;
}

// declare this class as a framework plugin
using HLTCaloJetCollForElePlusJets = HLTJetCollForElePlusJets<reco::CaloJet>;
using HLTPFJetCollForElePlusJets = HLTJetCollForElePlusJets<reco::PFJet>;
DEFINE_FWK_MODULE(HLTCaloJetCollForElePlusJets);
DEFINE_FWK_MODULE(HLTPFJetCollForElePlusJets);
