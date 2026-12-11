#include "HLTrigger/HLTcore/interface/HLTFilter.h"
#include "DataFormats/METReco/interface/CaloMET.h"
#include "DataFormats/METReco/interface/CaloMETFwd.h"
#include "DataFormats/METReco/interface/MET.h"
#include "DataFormats/METReco/interface/METFwd.h"
#include "DataFormats/JetReco/interface/Jet.h"
#include "DataFormats/JetReco/interface/JetCollection.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "DataFormats/Math/interface/deltaPhi.h"
#include "FWCore/Framework/interface/MakerMacros.h"

/** \class  HLTMinDPhiMETFilter
 *
 *  \brief  This rejects events using the minimum delta phi between a jet and MET.
 *  \author Jia Fu Low (Nov 2013)
 *
 *  This code rejects events when a jet is too close to MET. The angle between
 *  the closest jet and MET in the transverse plane is called the min delta phi.
 *
 */

namespace edm {
  class ConfigurationDescriptions;
}

// Class declaration
class HLTMinDPhiMETFilter : public HLTFilter {
public:
  explicit HLTMinDPhiMETFilter(const edm::ParameterSet& iConfig);
  ~HLTMinDPhiMETFilter() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  bool hltFilter(edm::Event& iEvent,
                 const edm::EventSetup& iSetup,
                 trigger::TriggerFilterObjectWithRefs& filterproduct) const override;

private:
  /// Use pt; otherwise, use et.
  bool usePt_;

  //bool excludePFMuons_;  // currently unused

  /// Output trigger type
  int triggerType_;

  /// Consider only n leading-pt (or et) jets, n = maxNJets_
  int maxNJets_;

  /// Minimum pt requirement for jets
  double minPt_;

  /// Maximum (abs) eta requirement for jets
  double maxEta_;

  /// Minium delta phi between a jet and MET
  double minDPhi_;

  /// Input jet, MET collections
  edm::InputTag metLabel_;
  edm::InputTag calometLabel_;  // only used if metLabel_ is empty
  edm::InputTag jetsLabel_;

  edm::EDGetTokenT<reco::METCollection> m_theMETToken;
  edm::EDGetTokenT<reco::CaloMETCollection> m_theCaloMETToken;
  edm::EDGetTokenT<reco::JetView> m_theJetToken;
};

/** \class  HLTMinDPhiMETFilter
 *
 *  See header file for more information.
 *  
 *  \author a Jet/MET person
 *
 */

//#include "DataFormats/HLTReco/interface/TriggerTypeDefs.h"
//#include "DataFormats/HLTReco/interface/TriggerFilterObjectWithRefs.h"

// Constructor
HLTMinDPhiMETFilter::HLTMinDPhiMETFilter(const edm::ParameterSet& iConfig)
    : HLTFilter(iConfig),
      usePt_(iConfig.getParameter<bool>("usePt")),
      //excludePFMuons_ (iConfig.getParameter<bool>("excludePFMuons")),
      triggerType_(iConfig.getParameter<int>("triggerType")),
      maxNJets_(iConfig.getParameter<int>("maxNJets")),
      minPt_(iConfig.getParameter<double>("minPt")),
      maxEta_(iConfig.getParameter<double>("maxEta")),
      minDPhi_(iConfig.getParameter<double>("minDPhi")),
      metLabel_(iConfig.getParameter<edm::InputTag>("metLabel")),
      calometLabel_(iConfig.getParameter<edm::InputTag>("calometLabel")),
      jetsLabel_(iConfig.getParameter<edm::InputTag>("jetsLabel")) {
  m_theMETToken = consumes<reco::METCollection>(metLabel_);
  m_theCaloMETToken = consumes<reco::CaloMETCollection>(calometLabel_);
  m_theJetToken = consumes<reco::JetView>(jetsLabel_);
}

// Destructor
HLTMinDPhiMETFilter::~HLTMinDPhiMETFilter() = default;

// Fill descriptions
void HLTMinDPhiMETFilter::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  makeHLTFilterDescription(desc);
  desc.add<bool>("usePt", true);
  //desc.add<bool>("excludePFMuons", false);
  desc.add<int>("triggerType", trigger::TriggerJet);
  desc.add<int>("maxNJets", 2);
  desc.add<double>("minPt", 30.);
  desc.add<double>("maxEta", 2.5);
  desc.add<double>("minDPhi", 0.5);
  desc.add<edm::InputTag>("metLabel", edm::InputTag("hltPFMETProducer"));
  desc.add<edm::InputTag>("calometLabel", edm::InputTag(""));
  desc.add<edm::InputTag>("jetsLabel", edm::InputTag("hltAK4PFJetL1FastL2L3Corrected"));
  descriptions.add("hltMinDPhiMETFilter", desc);
}

// Make filter decision
bool HLTMinDPhiMETFilter::hltFilter(edm::Event& iEvent,
                                    const edm::EventSetup& iSetup,
                                    trigger::TriggerFilterObjectWithRefs& filterproduct) const {
  // The filter object
  if (saveTags())
    filterproduct.addCollectionTag(jetsLabel_);

  bool usePFMET = (!metLabel_.label().empty()) || (calometLabel_.label().empty());

  edm::Handle<reco::METCollection> mets;
  edm::Handle<reco::CaloMETCollection> calomets;
  if (usePFMET) {
    iEvent.getByToken(m_theMETToken, mets);
  } else {
    iEvent.getByToken(m_theCaloMETToken, calomets);
  }

  edm::Handle<reco::JetView> jets;  // assume to be sorted by pT
  iEvent.getByToken(m_theJetToken, jets);

  double minDPhi = 3.141593;
  int nJets = 0;  // nJets counts all jets in the events, not only those that pass pt, eta requirements

  if (!jets->empty() && ((usePFMET ? mets->size() : calomets->size()) > 0)) {
    double metphi = usePFMET ? mets->front().phi() : calomets->front().phi();
    for (reco::JetView::const_iterator j = jets->begin(); j != jets->end(); ++j) {
      if (nJets >= maxNJets_)
        break;

      double pt = usePt_ ? j->pt() : j->et();
      double eta = j->eta();
      double phi = j->phi();
      if (pt > minPt_ && std::abs(eta) < maxEta_) {
        double dPhi = std::abs(reco::deltaPhi(metphi, phi));
        if (minDPhi > dPhi) {
          minDPhi = dPhi;
        }

        // Not sure what to save, since an event quantity is used
        //reco::JetBaseRef ref(jets, distance(jets->begin(), j));
        //filterproduct.addObject(triggerType_, ref);
      }

      ++nJets;
    }
  }

  bool accept(minDPhi > minDPhi_);

  return accept;
}

// declare this class as a framework plugin
DEFINE_FWK_MODULE(HLTMinDPhiMETFilter);
