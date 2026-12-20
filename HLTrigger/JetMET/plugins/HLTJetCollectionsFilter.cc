#include "HLTrigger/HLTcore/interface/HLTFilter.h"
#include "DataFormats/HLTReco/interface/TriggerFilterObjectWithRefs.h"
#include "DataFormats/HLTReco/interface/TriggerTypeDefs.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include <string>
#include <vector>
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/Math/interface/deltaPhi.h"
#include "HLTrigger/HLTcore/interface/defaultModuleLabel.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "DataFormats/JetReco/interface/CaloJet.h"
#include "DataFormats/JetReco/interface/PFJet.h"

namespace edm {
  class ConfigurationDescriptions;
}

//
// class declaration
//

template <typename jetType>
class HLTJetCollectionsFilter : public HLTFilter {
public:
  explicit HLTJetCollectionsFilter(const edm::ParameterSet&);
  ~HLTJetCollectionsFilter() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  bool hltFilter(edm::Event&,
                 const edm::EventSetup&,
                 trigger::TriggerFilterObjectWithRefs& filterproduct) const override;

private:
  edm::InputTag inputTag_;     // input tag identifying jet collections
  edm::InputTag originalTag_;  // input tag original jet collection
  double minJetPt_;            // jet pt threshold in GeV
  double maxAbsJetEta_;        // jet |eta| range
  unsigned int minNJets_;      // number of required jets passing cuts after cleaning
  int triggerType_;
  edm::EDGetTokenT<std::vector<
      edm::RefVector<std::vector<jetType>, jetType, edm::refhelper::FindUsingAdvance<std::vector<jetType>, jetType>>>>
      m_theJetToken;
};

/** \class HLTJetCollectionsFilter
 *
 *
 *  \author Leonard Apanasevich
 *
 */

//
// constructors and destructor
//
template <typename jetType>
HLTJetCollectionsFilter<jetType>::HLTJetCollectionsFilter(const edm::ParameterSet& iConfig)
    : HLTFilter(iConfig),
      inputTag_(iConfig.getParameter<edm::InputTag>("inputTag")),
      originalTag_(iConfig.getParameter<edm::InputTag>("originalTag")),
      minJetPt_(iConfig.getParameter<double>("MinJetPt")),
      maxAbsJetEta_(iConfig.getParameter<double>("MaxAbsJetEta")),
      minNJets_(iConfig.getParameter<unsigned int>("MinNJets")),
      triggerType_(iConfig.getParameter<int>("triggerType")) {
  typedef std::vector<
      edm::RefVector<std::vector<jetType>, jetType, edm::refhelper::FindUsingAdvance<std::vector<jetType>, jetType>>>
      JetCollectionVector;
  m_theJetToken = consumes<JetCollectionVector>(inputTag_);
}

template <typename jetType>
HLTJetCollectionsFilter<jetType>::~HLTJetCollectionsFilter() = default;

template <typename jetType>
void HLTJetCollectionsFilter<jetType>::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  makeHLTFilterDescription(desc);
  desc.add<edm::InputTag>("inputTag", edm::InputTag("hltIterativeCone5CaloJets"));
  desc.add<edm::InputTag>("originalTag", edm::InputTag("hltIterativeCone5CaloJets"));
  desc.add<double>("MinJetPt", 30.0);
  desc.add<double>("MaxAbsJetEta", 2.6);
  desc.add<unsigned int>("MinNJets", 1);
  desc.add<int>("triggerType", trigger::TriggerJet);
  descriptions.add(defaultModuleLabel<HLTJetCollectionsFilter<jetType>>(), desc);
}

// ------------ method called to produce the data  ------------
template <typename jetType>
bool HLTJetCollectionsFilter<jetType>::hltFilter(edm::Event& iEvent,
                                                 const edm::EventSetup& iSetup,
                                                 trigger::TriggerFilterObjectWithRefs& filterproduct) const {
  using namespace std;
  using namespace edm;
  using namespace reco;
  using namespace trigger;

  typedef vector<RefVector<vector<jetType>, jetType, refhelper::FindUsingAdvance<vector<jetType>, jetType>>>
      JetCollectionVector;
  typedef vector<jetType> JetCollection;
  typedef edm::RefVector<JetCollection> JetRefVector;
  typedef edm::Ref<JetCollection> JetRef;

  // The filter object
  if (saveTags())
    filterproduct.addCollectionTag(originalTag_);

  Handle<JetCollectionVector> theJetCollectionsHandle;
  iEvent.getByToken(m_theJetToken, theJetCollectionsHandle);
  const JetCollectionVector& theJetCollections = *theJetCollectionsHandle;

  // filter decision
  bool accept(false);
  std::set<JetRef> goodJetRefs;

  for (unsigned int collection = 0; collection < theJetCollections.size(); ++collection) {
    unsigned int numberOfGoodJets(0);
    const JetRefVector& refVector = theJetCollections[collection];

    typename JetRefVector::const_iterator jet(refVector.begin());
    for (; jet != refVector.end(); jet++) {
      JetRef jetRef(*jet);
      if (jetRef->pt() >= minJetPt_ && std::abs(jetRef->eta()) <= maxAbsJetEta_) {
        numberOfGoodJets++;
        goodJetRefs.insert(jetRef);
      }
    }

    if (numberOfGoodJets >= minNJets_) {
      accept = true;
      // keep looping through collections to save all possible jets
    }
  }

  // fill the filter object
  for (typename std::set<JetRef>::const_iterator ref = goodJetRefs.begin(); ref != goodJetRefs.end(); ++ref) {
    filterproduct.addObject(triggerType_, *ref);
  }

  return accept;
}

// declare this class as a framework plugin
using HLTCaloJetCollectionsFilter = HLTJetCollectionsFilter<reco::CaloJet>;
using HLTPFJetCollectionsFilter = HLTJetCollectionsFilter<reco::PFJet>;
DEFINE_FWK_MODULE(HLTCaloJetCollectionsFilter);
DEFINE_FWK_MODULE(HLTPFJetCollectionsFilter);
