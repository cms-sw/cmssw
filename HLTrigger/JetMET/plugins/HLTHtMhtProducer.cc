#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "DataFormats/Common/interface/View.h"
#include "DataFormats/Candidate/interface/CandidateFwd.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include <memory>
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "DataFormats/Common/interface/Handle.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "DataFormats/METReco/interface/MET.h"
#include "DataFormats/METReco/interface/METFwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"

/** \class HLTHtMhtProducer
 *
 *  \author Steven Lowette
 *  \author Michele de Gruttola, Jia Fu Low (Nov 2013)
 *
 *  This produces a reco::MET object that stores HT and MHT
 *
 *  - MHT: magnitude of the negative vector sum of all jets' pT in an event,
 *    subject to kinematic selections.
 *    - It is the vector counterpart of HT, the scalar sum of the same jets' pT.
 *    - MHT measures how unbalanced the hadronic activity is in the transverse plane.
 *    - HT measures how much hadronic activity is present.
 *
 *  MHT can include or exclude the contribution from muons.
 *  HT is stored as `sumet_`, MHT is stored as `p4_` in the output.
 *
 */

namespace edm {
  class ConfigurationDescriptions;
}

// Class declaration
class HLTHtMhtProducer : public edm::stream::EDProducer<> {
public:
  explicit HLTHtMhtProducer(const edm::ParameterSet& iConfig);
  ~HLTHtMhtProducer() override;
  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);
  void produce(edm::Event& iEvent, const edm::EventSetup& iSetup) override;

private:
  /// Use pt; otherwise, use et.
  bool usePt_;

  /// Exclude PF muons in the MHT calculation (but not HT)
  /// Ignored if pfCandidatesLabel_ is empty.
  bool excludePFMuons_;

  /// Minimum number of jets passing pt and eta requirements
  int minNJetHt_;
  int minNJetMht_;

  /// Minimum pt requirement for jets
  double minPtJetHt_;
  double minPtJetMht_;

  /// Maximum (abs) eta requirement for jets
  double maxEtaJetHt_;
  double maxEtaJetMht_;

  /// Input jet (or any other reco::Candidate-based collection, e.g. CaloTowers) and PFCandidate collections
  edm::InputTag jetsLabel_;
  edm::InputTag pfCandidatesLabel_;

  edm::EDGetTokenT<reco::CandidateView> m_theJetToken;
  edm::EDGetTokenT<reco::PFCandidateCollection> m_thePFCandidateToken;
};

/** \class HLTHtMhtProducer
 *
 * See header file for documentation
 *
 *  \author Steven Lowette
 *
 */

// Constructor
HLTHtMhtProducer::HLTHtMhtProducer(const edm::ParameterSet& iConfig)
    : usePt_(iConfig.getParameter<bool>("usePt")),
      excludePFMuons_(iConfig.getParameter<bool>("excludePFMuons")),
      minNJetHt_(iConfig.getParameter<int>("minNJetHt")),
      minNJetMht_(iConfig.getParameter<int>("minNJetMht")),
      minPtJetHt_(iConfig.getParameter<double>("minPtJetHt")),
      minPtJetMht_(iConfig.getParameter<double>("minPtJetMht")),
      maxEtaJetHt_(iConfig.getParameter<double>("maxEtaJetHt")),
      maxEtaJetMht_(iConfig.getParameter<double>("maxEtaJetMht")),
      jetsLabel_(iConfig.getParameter<edm::InputTag>("jetsLabel")),
      pfCandidatesLabel_(iConfig.getParameter<edm::InputTag>("pfCandidatesLabel")) {
  m_theJetToken = consumes<reco::CandidateView>(jetsLabel_);
  if (pfCandidatesLabel_.label().empty())
    excludePFMuons_ = false;
  else if (excludePFMuons_)
    m_thePFCandidateToken = consumes<reco::PFCandidateCollection>(pfCandidatesLabel_);

  if (excludePFMuons_ and pfCandidatesLabel_.label().empty())
    throw cms::Exception("Configuration") << "HLTHtMhtProducer: excludePFMuons requires a non-empty pfCandidatesLabel.";

  // Register the products
  produces<reco::METCollection>();
}

// Destructor
HLTHtMhtProducer::~HLTHtMhtProducer() = default;

// Fill descriptions
void HLTHtMhtProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  // Current default is for hltHtMht
  edm::ParameterSetDescription desc;
  desc.add<bool>("usePt", false);
  desc.add<bool>("excludePFMuons", false);
  desc.add<int>("minNJetHt", 0);
  desc.add<int>("minNJetMht", 0);
  desc.add<double>("minPtJetHt", 40.);
  desc.add<double>("minPtJetMht", 30.);
  desc.add<double>("maxEtaJetHt", 3.);
  desc.add<double>("maxEtaJetMht", 5.);
  desc.add<edm::InputTag>("jetsLabel", edm::InputTag("hltCaloJetL1FastJetCorrected"));
  desc.add<edm::InputTag>("pfCandidatesLabel", edm::InputTag("hltParticleFlow"));
  descriptions.add("hltHtMhtProducer", desc);
}

// Produce the products
void HLTHtMhtProducer::produce(edm::Event& iEvent, const edm::EventSetup& iSetup) {
  // Create a pointer to the products
  std::unique_ptr<reco::METCollection> result = std::make_unique<reco::METCollection>();

  edm::Handle<reco::CandidateView> jets;
  iEvent.getByToken(m_theJetToken, jets);

  edm::Handle<reco::PFCandidateCollection> pfCandidates;
  if (excludePFMuons_)
    iEvent.getByToken(m_thePFCandidateToken, pfCandidates);

  int nj_ht = 0, nj_mht = 0;
  double ht = 0., mhx = 0., mhy = 0.;

  for (auto const& aJet : *jets) {
    double const pt = usePt_ ? aJet.pt() : aJet.et();
    double const eta = aJet.eta();
    double const phi = aJet.phi();
    double const px = usePt_ ? aJet.px() : aJet.et() * cos(phi);
    double const py = usePt_ ? aJet.py() : aJet.et() * sin(phi);

    if (pt > minPtJetHt_ && std::abs(eta) < maxEtaJetHt_) {
      ht += pt;
      ++nj_ht;
    }

    if (pt > minPtJetMht_ && std::abs(eta) < maxEtaJetMht_) {
      mhx -= px;
      mhy -= py;
      ++nj_mht;
    }
  }

  if (excludePFMuons_) {
    for (auto const& aCand : *pfCandidates) {
      if (std::abs(aCand.pdgId()) == 13) {
        mhx += aCand.px();
        mhy += aCand.py();
      }
    }
  }

  if (nj_ht < minNJetHt_) {
    ht = 0;
  }
  if (nj_mht < minNJetMht_) {
    mhx = 0;
    mhy = 0;
  }

  reco::MET::LorentzVector p4(mhx, mhy, 0, sqrt(mhx * mhx + mhy * mhy));
  reco::MET::Point vtx(0, 0, 0);
  reco::MET htmht(ht, p4, vtx);
  result->push_back(htmht);

  // Put the products into the Event
  iEvent.put(std::move(result));
}

// declare this class as a framework plugin
DEFINE_FWK_MODULE(HLTHtMhtProducer);
