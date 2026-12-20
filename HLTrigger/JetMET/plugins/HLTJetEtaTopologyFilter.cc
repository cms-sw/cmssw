#include "DataFormats/HLTReco/interface/TriggerTypeDefs.h"
#include "HLTrigger/HLTcore/interface/HLTFilter.h"
#include "DataFormats/HLTReco/interface/TriggerFilterObjectWithRefs.h"
#include "DataFormats/Common/interface/Ref.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/Math/interface/deltaPhi.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "HLTrigger/HLTcore/interface/defaultModuleLabel.h"
#include <typeinfo>
#include "FWCore/Framework/interface/MakerMacros.h"
#include "DataFormats/JetReco/interface/CaloJet.h"
#include "DataFormats/JetReco/interface/PFJet.h"

/** \class HLTJetEtaTopologyFilter
 *
 *  \author Tomasz Fruboes
 *    based on HLTDiJetAveFilter
 */

namespace edm {
  class ConfigurationDescriptions;
}

//
// class declaration
//

template <typename T>
class HLTJetEtaTopologyFilter : public HLTFilter {
public:
  explicit HLTJetEtaTopologyFilter(const edm::ParameterSet&);
  ~HLTJetEtaTopologyFilter() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  bool hltFilter(edm::Event&,
                 const edm::EventSetup&,
                 trigger::TriggerFilterObjectWithRefs& filterproduct) const override;

private:
  const edm::InputTag inputJetTag_;  // input tag identifying jets
  const edm::EDGetTokenT<std::vector<T>> m_theJetToken;
  const double minPtJet_;
  //double minPtJet3_;
  const double jetEtaMin_;
  const double jetEtaMax_;
  const bool applyAbsToJet_;
  const int triggerType_;
};

/** \class HLTJetEtaTopologyFilter
 *
 *
 *  \author Tomasz Fruboes
 *     based on HLTDiJetAveFilter
 */

//
// constructors and destructor
//
template <typename T>
HLTJetEtaTopologyFilter<T>::HLTJetEtaTopologyFilter(const edm::ParameterSet& iConfig)
    : HLTFilter(iConfig),
      inputJetTag_(iConfig.template getParameter<edm::InputTag>("inputJetTag")),
      m_theJetToken(consumes<std::vector<T>>(inputJetTag_)),
      minPtJet_(iConfig.template getParameter<double>("minPtJet")),
      //minPtJet3_   (iConfig.template getParameter<double> ("minPtJet3")),
      jetEtaMin_(iConfig.template getParameter<double>("minJetEta")),
      jetEtaMax_(iConfig.template getParameter<double>("maxJetEta")),
      applyAbsToJet_(iConfig.template getParameter<bool>("applyAbsToJet")),

      triggerType_(iConfig.template getParameter<int>("triggerType")) {
  LogDebug("") << "HLTJetEtaTopologyFilter: Input/minDphi/triggerType : " << inputJetTag_.encode() << " "
               << triggerType_;
}

template <typename T>
HLTJetEtaTopologyFilter<T>::~HLTJetEtaTopologyFilter() = default;

template <typename T>
void HLTJetEtaTopologyFilter<T>::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  makeHLTFilterDescription(desc);
  desc.add<edm::InputTag>("inputJetTag", edm::InputTag("hltIterativeCone5CaloJets"));
  desc.add<double>("minPtJet", 50.0);
  //desc.add<double>("minPtJet3",99999.0);
  desc.add<double>("minJetEta", -1.);
  desc.add<double>("maxJetEta", 1.4);
  desc.add<bool>("applyAbsToJet", false), desc.add<int>("triggerType", trigger::TriggerJet);
  descriptions.add(defaultModuleLabel<HLTJetEtaTopologyFilter<T>>(), desc);
}

// ------------ method called to produce the data  ------------
template <typename T>
bool HLTJetEtaTopologyFilter<T>::hltFilter(edm::Event& iEvent,
                                           const edm::EventSetup& iSetup,
                                           trigger::TriggerFilterObjectWithRefs& filterproduct) const {
  using namespace std;
  using namespace edm;
  using namespace reco;
  using namespace trigger;

  typedef vector<T> TCollection;
  typedef Ref<TCollection> TRef;

  // The filter object
  if (saveTags())
    filterproduct.addCollectionTag(inputJetTag_);

  // get hold of collection of objects
  Handle<TCollection> objects;
  iEvent.getByToken(m_theJetToken, objects);

  int n(0);

  if (!objects->empty()) {  // events with two or more jets
    typename TCollection::const_iterator iEnd(objects->end());
    typename TCollection::const_iterator iJet(objects->begin());
    for (; iJet != iEnd; ++iJet) {
      if (iJet->pt() < minPtJet_)
        continue;
      float eta = iJet->eta();
      if (applyAbsToJet_) {
        eta = abs(eta);
      }

      if (eta < jetEtaMin_ || eta > jetEtaMax_)
        continue;
      filterproduct.addObject(triggerType_, TRef(objects, distance(objects->begin(), iJet)));

      ++n;
    }
  }  // events with one or more jets
  bool accept(n >= 1);
  return accept;
}

// declare this class as a framework plugin
using HLTCaloJetEtaTopologyFilter = HLTJetEtaTopologyFilter<reco::CaloJet>;
using HLTPFJetEtaTopologyFilter = HLTJetEtaTopologyFilter<reco::PFJet>;
DEFINE_FWK_MODULE(HLTCaloJetEtaTopologyFilter);
DEFINE_FWK_MODULE(HLTPFJetEtaTopologyFilter);
